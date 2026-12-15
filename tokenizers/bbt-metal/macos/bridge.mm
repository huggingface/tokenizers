// BBT milestone 9 — Metal bridge for the qwen4 pretokenization prototype.
//
// A thin Obj-C++ layer over the MSL kernels in ../metal/qwen4.metal: device +
// library creation (runtime compilation from the embedded source), per-corpus
// buffer setup, and the dispatch sequence (split -> patch -> emit count ->
// prefix -> emit write). Apple unified memory: the Rust side reads the
// starts/spans buffers in place after each dispatch completes.

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

// Compiled once per process: the MSL source is a single constant, so every
// handle (device + pipelines) shares one library. This keeps per-call handle
// creation cheap — the integration path creates a handle per call (each
// pipeline worker thread needs its own buffers).
static id<MTLLibrary> g_library = nil;

// Reuse-capable buffer management: shared-memory buffers are directly
// writable, so updating contents is a memcpy — no allocation churn in steady
// state, and the first-touch page-commit cost (measured: ~50 ms on a 366 MB
// spans buffer at 200 MB) is paid once per worker thread, not once per call.
static id<MTLBuffer> bbt_ensure_buffer(id<MTLDevice> device, id<MTLBuffer> current, size_t bytes) {
    if (current != nil && current.length >= bytes) return current;
    return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

@interface BbtMetalEngine : NSObject {
}
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLComputePipelineState> split_pipe;
@property (nonatomic, strong) id<MTLComputePipelineState> patch_pipe;
@property (nonatomic, strong) id<MTLComputePipelineState> count_pipe;
@property (nonatomic, strong) id<MTLComputePipelineState> prefix_pipe;
@property (nonatomic, strong) id<MTLComputePipelineState> write_pipe;
@property (nonatomic, strong) id<MTLComputePipelineState> selftest_pipe;
// corpus buffers
@property (nonatomic, strong) id<MTLBuffer> text;
@property (nonatomic, strong) id<MTLBuffer> tags;
@property (nonatomic, strong) id<MTLBuffer> lut;
@property (nonatomic, strong) id<MTLBuffer> seg_lo;
@property (nonatomic, strong) id<MTLBuffer> seg_hi;
@property (nonatomic, strong) id<MTLBuffer> starts;
@property (nonatomic, strong) id<MTLBuffer> patchbuf;
@property (nonatomic, strong) id<MTLBuffer> spans;
@property (nonatomic, strong) id<MTLBuffer> chunk_cnt;
@property (nonatomic, strong) id<MTLBuffer> chunk_last;
@property (nonatomic, strong) id<MTLBuffer> chunk_open;
@property (nonatomic, strong) id<MTLBuffer> chunk_base;
@property (nonatomic, strong) id<MTLBuffer> selfout;
@property (nonatomic, strong) id<MTLComputePipelineState> carries_pipe;
@property (nonatomic, strong) id<MTLBuffer> carries_buf;
@property (nonatomic, assign) uint32_t ntext;
@property (nonatomic, assign) uint32_t nblk;
@property (nonatomic, assign) uint32_t nseg;
@property (nonatomic, assign) uint32_t nchunk;
@property (nonatomic, assign) uint32_t chunk_words;
@end

@implementation BbtMetalEngine

- (nullable instancetype)initWithSource:(NSString *)source
                                   error:(NSError * _Nullable __autoreleasing *)outErr {
    self = [super init];
    if (!self) return nil;
    _device = MTLCreateSystemDefaultDevice();
    if (!_device) {
        if (outErr) *outErr = [NSError errorWithDomain:@"bbt-metal" code:1
                                              userInfo:@{NSLocalizedDescriptionKey: @"no Metal device"}];
        return nil;
    }
    _queue = [_device newCommandQueue];
    @synchronized ([BbtMetalEngine class]) {
        if (!g_library) {
            NSError *libErr = nil;
            g_library = [_device newLibraryWithSource:source options:nil error:&libErr];
            if (!g_library) {
                if (outErr) *outErr = libErr;
                return nil;
            }
        }
    }
    id<MTLLibrary> library = g_library;
    id<MTLComputePipelineState> (^mk)(NSString *) = ^id<MTLComputePipelineState>(NSString *name) {
        NSError *e = nil;
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) return nil;
        id<MTLComputePipelineState> ps = [_device newComputePipelineStateWithFunction:fn error:&e];
        if (!ps) return nil;
        return ps;
    };
    _split_pipe    = mk(@"bbt_qwen4_split");
    _patch_pipe    = mk(@"bbt_qwen4_patch");
    _count_pipe    = mk(@"bbt_emit_count");
    _prefix_pipe   = mk(@"bbt_emit_prefix");
    _write_pipe    = mk(@"bbt_emit_write");
    _selftest_pipe = mk(@"bbt_selftest");
    _carries_pipe = mk(@"bbt_debug_carries");
    if (!_split_pipe || !_patch_pipe || !_count_pipe || !_prefix_pipe || !_write_pipe || !_selftest_pipe || !_carries_pipe) {
        if (outErr) *outErr = [NSError errorWithDomain:@"bbt-metal" code:2
                                              userInfo:@{NSLocalizedDescriptionKey: @"pipeline creation failed"}];
        return nil;
    }
    _selfout = [_device newBufferWithLength:16 * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    _carries_buf = [_device newBufferWithLength:(1 << 20) * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    return self;
}

- (int)setupWithText:(const uint8_t *)text
               ntext:(uint32_t)ntext
                tags:(const uint8_t *)tags
                 lut:(const uint32_t *)lut64
              segLo:(const uint32_t *)segLo
              segHi:(const uint32_t *)segHi
               nseg:(uint32_t)nseg
        chunkWords:(uint32_t)chunkWords {
    _ntext = ntext;
    _nblk = (ntext + 63) / 64;
    _nseg = nseg;
    _chunk_words = chunkWords;
    _nchunk = (_nblk + chunkWords - 1) / chunkWords;
    if (_nchunk == 0) _nchunk = 1;
    _text = [_device newBufferWithBytes:text length:ntext options:MTLResourceStorageModeShared];
    _tags = [_device newBufferWithBytes:tags length:ntext options:MTLResourceStorageModeShared];
    _lut  = [_device newBufferWithBytes:lut64 length:64 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    _seg_lo = [_device newBufferWithBytes:segLo length:nseg * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    _seg_hi = [_device newBufferWithBytes:segHi length:nseg * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    _starts = [_device newBufferWithLength:(_nblk + 1) * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    _patchbuf = [_device newBufferWithLength:_nblk * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    _spans = [_device newBufferWithLength:(size_t)(ntext + 1) * 2 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    _chunk_cnt  = [_device newBufferWithLength:_nchunk * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    _chunk_last = [_device newBufferWithLength:_nchunk * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    _chunk_open = [_device newBufferWithLength:_nchunk * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    _chunk_base = [_device newBufferWithLength:_nchunk * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    _selfout = [_device newBufferWithLength:16 * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    return 0;
}

// Zero the starts/patch buffers (fresh dispatches overwrite them, but a stale
// tail word from a previous larger corpus must never leak into emit).
- (void)clearOutputs {
    memset(_starts.contents, 0, (_nblk + 1) * sizeof(uint64_t));
    memset(_patchbuf.contents, 0, _nblk * sizeof(uint64_t));
}

- (int)setupReuseWithText:(const uint8_t *)text
                    ntext:(uint32_t)ntext
                     tags:(const uint8_t *)tags
                      lut:(const uint32_t *)lut64
                   segLo:(const uint32_t *)segLo
                   segHi:(const uint32_t *)segHi
                    nseg:(uint32_t)nseg
             chunkWords:(uint32_t)chunkWords {
    _ntext = ntext;
    _nblk = (ntext + 63) / 64;
    _nseg = nseg;
    _chunk_words = chunkWords;
    _nchunk = (_nblk + chunkWords - 1) / chunkWords;
    if (_nchunk == 0) _nchunk = 1;
    _text = bbt_ensure_buffer(_device, _text, ntext);
    memcpy(_text.contents, text, ntext);
    _tags = bbt_ensure_buffer(_device, _tags, ntext);
    memcpy(_tags.contents, tags, ntext);
    _lut = bbt_ensure_buffer(_device, _lut, 64 * sizeof(uint32_t));
    memcpy(_lut.contents, lut64, 64 * sizeof(uint32_t));
    _seg_lo = bbt_ensure_buffer(_device, _seg_lo, (size_t)nseg * sizeof(uint32_t));
    memcpy(_seg_lo.contents, segLo, (size_t)nseg * sizeof(uint32_t));
    _seg_hi = bbt_ensure_buffer(_device, _seg_hi, (size_t)nseg * sizeof(uint32_t));
    memcpy(_seg_hi.contents, segHi, (size_t)nseg * sizeof(uint32_t));
    _starts = bbt_ensure_buffer(_device, _starts, ((size_t)_nblk + 1) * sizeof(uint64_t));
    _patchbuf = bbt_ensure_buffer(_device, _patchbuf, (size_t)_nblk * sizeof(uint64_t));
    _spans = bbt_ensure_buffer(_device, _spans, (size_t)(ntext + 1) * 2 * sizeof(uint32_t));
    _chunk_cnt = bbt_ensure_buffer(_device, _chunk_cnt, (size_t)_nchunk * sizeof(uint32_t));
    _chunk_last = bbt_ensure_buffer(_device, _chunk_last, (size_t)_nchunk * sizeof(uint32_t));
    _chunk_open = bbt_ensure_buffer(_device, _chunk_open, (size_t)_nchunk * sizeof(uint32_t));
    _chunk_base = bbt_ensure_buffer(_device, _chunk_base, (size_t)_nchunk * sizeof(uint32_t));
    return 0;
}

- (int)dispatchSplit {
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    uint32_t ntext = _ntext, cap = 1;
    [ce setComputePipelineState:_split_pipe];
    [ce setBuffer:_text offset:0 atIndex:0];
    [ce setBuffer:_tags offset:0 atIndex:1];
    [ce setBuffer:_seg_lo offset:0 atIndex:2];
    [ce setBuffer:_seg_hi offset:0 atIndex:3];
    [ce setBuffer:_starts offset:0 atIndex:4];
    [ce setBuffer:_patchbuf offset:0 atIndex:5];
    [ce setBuffer:_lut offset:0 atIndex:6];
    [ce setBytes:&ntext length:sizeof(ntext) atIndex:7];
    [ce setBytes:&cap length:sizeof(cap) atIndex:8];
    [ce dispatchThreads:MTLSizeMake(_nseg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return [cb status] == MTLCommandBufferStatusCompleted ? 0 : (int)[cb status];
}

- (int)dispatchPatch {
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:_patch_pipe];
    [ce setBuffer:_starts offset:0 atIndex:0];
    [ce setBuffer:_patchbuf offset:0 atIndex:1];
    [ce setBytes:&_nblk length:sizeof(_nblk) atIndex:2];
    [ce dispatchThreads:MTLSizeMake(_nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return [cb status] == MTLCommandBufferStatusCompleted ? 0 : (int)[cb status];
}

- (int)dispatchEmit {
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    uint32_t nblk = _nblk, chunk = _chunk_words, nchunk = _nchunk, ntext = _ntext;
    [ce setComputePipelineState:_count_pipe];
    [ce setBuffer:_starts offset:0 atIndex:0];
    [ce setBuffer:_patchbuf offset:0 atIndex:1];
    [ce setBuffer:_chunk_cnt offset:0 atIndex:2];
    [ce setBuffer:_chunk_last offset:0 atIndex:3];
    [ce setBytes:&nblk length:sizeof(nblk) atIndex:4];
    [ce setBytes:&chunk length:sizeof(chunk) atIndex:5];
    [ce dispatchThreads:MTLSizeMake(_nchunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [ce setComputePipelineState:_prefix_pipe];
    [ce setBuffer:_chunk_cnt offset:0 atIndex:0];
    [ce setBuffer:_chunk_last offset:0 atIndex:1];
    [ce setBuffer:_chunk_open offset:0 atIndex:2];
    [ce setBuffer:_chunk_base offset:0 atIndex:3];
    [ce setBytes:&nchunk length:sizeof(nchunk) atIndex:4];
    [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    [ce setComputePipelineState:_write_pipe];
    [ce setBuffer:_starts offset:0 atIndex:0];
    [ce setBuffer:_patchbuf offset:0 atIndex:1];
    [ce setBuffer:_chunk_open offset:0 atIndex:2];
    [ce setBuffer:_chunk_base offset:0 atIndex:3];
    [ce setBuffer:_spans offset:0 atIndex:4];
    [ce setBytes:&ntext length:sizeof(ntext) atIndex:5];
    [ce setBytes:&nblk length:sizeof(nblk) atIndex:6];
    [ce setBytes:&chunk length:sizeof(chunk) atIndex:7];
    [ce setBytes:&nchunk length:sizeof(nchunk) atIndex:8];
    [ce dispatchThreads:MTLSizeMake(_nchunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return [cb status] == MTLCommandBufferStatusCompleted ? 0 : (int)[cb status];
}

- (int)selftest {
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:_selftest_pipe];
    [ce setBuffer:_selfout offset:0 atIndex:0];
    [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return [cb status] == MTLCommandBufferStatusCompleted ? 0 : (int)[cb status];
}

- (const uint64_t *)selfoutPtr { return (const uint64_t *)_selfout.contents; }

- (int)debugCarries {
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:_carries_pipe];
    [ce setBuffer:_text offset:0 atIndex:0];
    [ce setBuffer:_tags offset:0 atIndex:1];
    [ce setBuffer:_lut offset:0 atIndex:2];
    [ce setBuffer:_carries_buf offset:0 atIndex:3];
    [ce setBytes:&_ntext length:sizeof(_ntext) atIndex:4];
    [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return [cb status] == MTLCommandBufferStatusCompleted ? 0 : (int)[cb status];
}
- (const char *)deviceName { return [_device name].UTF8String; }
- (void *)startsPtr { return _starts.contents; }
- (void *)spansPtr { return _spans.contents; }

@end

typedef struct BbtMetal BbtMetal;

extern "C" {

BbtMetal *bbt_metal_new(const char *msl_source, const char **err_out) {
    @autoreleasepool {
        NSString *source = [NSString stringWithUTF8String:msl_source];
        NSError *err = nil;
        BbtMetalEngine *engine = [[BbtMetalEngine alloc] initWithSource:source error:&err];
        if (!engine) {
            if (err_out) {
                *err_out = strdup([err.localizedDescription UTF8String]);
            }
            return nullptr;
        }
        return (BbtMetal *)CFBridgingRetain(engine);
    }
}

void bbt_metal_free(BbtMetal *m) {
    if (m) CFRelease((void *)m);
}

const char *bbt_metal_device_name(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return e.deviceName;
}

// Returns 0 on success.
int bbt_metal_setup(BbtMetal *m, const uint8_t *text, uint32_t ntext, const uint8_t *tags,
                    const uint32_t *lut64, const uint32_t *seg_lo, const uint32_t *seg_hi,
                    uint32_t nseg, uint32_t chunk_words) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return [e setupWithText:text ntext:ntext tags:tags lut:lut64 segLo:seg_lo segHi:seg_hi
                       nseg:nseg chunkWords:chunk_words];
}

int bbt_metal_setup_reuse(BbtMetal *m, const uint8_t *text, uint32_t ntext,
                          const uint8_t *tags, const uint32_t *lut64,
                          const uint32_t *seg_lo, const uint32_t *seg_hi,
                          uint32_t nseg, uint32_t chunk_words) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return [e setupReuseWithText:text ntext:ntext tags:tags lut:lut64
                          segLo:seg_lo segHi:seg_hi nseg:nseg chunkWords:chunk_words];
}

int bbt_metal_run(BbtMetal *m) {
    @autoreleasepool {
        BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
        // No output clearing needed: every starts word and every patch word is
        // written by the split kernel before any kernel reads them, on every run.
        // Separate command buffers per stage: measured FASTER than one command
        // buffer with three encoders on this machine (encoder boundaries cost
        // ~7 ms/dispatch-set at 200 MB — see BBT-M9-REPORT.md).
        BOOL time = getenv("BBT_METAL_TIME") != NULL;
        NSDate *t0 = time ? [NSDate date] : nil;
        int s = [e dispatchSplit];
        if (time) {
            fprintf(stderr, "DBG run: split=%.2fms\n", [[NSDate date] timeIntervalSinceDate:t0] * 1e3);
            t0 = [NSDate date];
        }
        if (s != 0) return s;
        s = [e dispatchEmit];
        if (time) {
            fprintf(stderr, "DBG run: emit=%.2fms\n", [[NSDate date] timeIntervalSinceDate:t0] * 1e3);
        }
        return s;
    }
}

// Kernel-only timing helpers (split+patch; emit only) — no buffer clearing.
int bbt_metal_split_only(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    int s = [e dispatchSplit];
    if (s != 0) return s;
    return [e dispatchPatch];
}

int bbt_metal_emit_only(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return [e dispatchEmit];
}

int bbt_metal_selftest(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return [e selftest];
}

const uint64_t *bbt_metal_selftest_out(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return e.selfoutPtr;
}

void *bbt_metal_starts(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return e.startsPtr;
}

int bbt_metal_debug_carries(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return [e debugCarries];
}

const uint64_t *bbt_metal_carries_out(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return (const uint64_t *)e.carries_buf.contents;
}

void *bbt_metal_patch(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return e.patchbuf.contents;
}

void *bbt_metal_spans(BbtMetal *m) {
    BbtMetalEngine *e = (__bridge BbtMetalEngine *)m;
    return e.spansPtr;
}

} // extern "C"