.PHONY: build build-slim header check-header test test-rust test-c test-cpp test-sanitizers test-slim examples test-data check-symbols style check-style clean

DATA_DIR = data
HF_TEST_REPO = hf-internal-testing/tokenizers-test-data
HF ?= hf
TESTS_RESOURCES = $(DATA_DIR)/gpt2.json $(DATA_DIR)/bert-base-uncased.json

CC ?= cc
CXX ?= c++
CARGO_FLAGS ?=

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    SHARED_EXT = dylib
    RPATH_FLAG = -Wl,-rpath,$(CURDIR)/target/debug
    STATIC_SYS_LIBS = -framework Security -framework CoreFoundation -liconv -lpthread -lm
    NM_EXPORTS = nm -gU
else
    SHARED_EXT = so
    RPATH_FLAG = -Wl,-rpath,$(CURDIR)/target/debug
    STATIC_SYS_LIBS = -lpthread -ldl -lm
    NM_EXPORTS = nm -D --defined-only
endif

C_FLAGS = -std=c99 -Wall -Wextra -Werror -Wpedantic -Wstrict-prototypes -Iinclude
CXX_FLAGS = -std=c++17 -Wall -Wextra -Werror -Iinclude

build:
	cargo build --release $(CARGO_FLAGS)

build-slim:
	cargo build --release --no-default-features --features bpe,normalizers $(CARGO_FLAGS)

header:
	cargo run --example gen_header $(CARGO_FLAGS)

check-header:
	cargo test --test header_sync $(CARGO_FLAGS)

test-data: $(TESTS_RESOURCES)

$(DATA_DIR)/%:
	mkdir -p $(DATA_DIR)
	@if [ -f ../wasm/data/$* ]; then \
		cp ../wasm/data/$* $@; \
	else \
		$(HF) download $(HF_TEST_REPO) $* --repo-type dataset --local-dir $(DATA_DIR); \
	fi

test-rust: test-data
	cargo test $(CARGO_FLAGS)

test-c: test-data
	cargo build $(CARGO_FLAGS)
	$(CC) $(C_FLAGS) tests/test_c_api.c -Ltarget/debug -ltokenizers $(RPATH_FLAG) -lpthread -o test_c_api
	./test_c_api $(DATA_DIR)/gpt2.json $(DATA_DIR)/bert-base-uncased.json
	rm -f test_c_api

test-cpp: test-data
	cargo build $(CARGO_FLAGS)
	$(CXX) $(CXX_FLAGS) tests/test_cpp_api.cpp -Ltarget/debug -ltokenizers $(RPATH_FLAG) -o test_cpp_api
	./test_cpp_api $(DATA_DIR)/gpt2.json
	rm -f test_cpp_api

test-sanitizers: test-data
	cargo build $(CARGO_FLAGS)
	$(CC) $(C_FLAGS) -g -O1 -fsanitize=address,undefined tests/test_c_api.c -Ltarget/debug -ltokenizers $(RPATH_FLAG) -lpthread -o test_c_api_asan
	./test_c_api_asan $(DATA_DIR)/gpt2.json $(DATA_DIR)/bert-base-uncased.json
	rm -rf test_c_api_asan test_c_api_asan.dSYM

test-slim:
	cargo test --no-default-features --features bpe,normalizers --lib $(CARGO_FLAGS)
	cargo build --release --no-default-features --features bpe,normalizers $(CARGO_FLAGS)

examples: test-data
	cargo build $(CARGO_FLAGS)
	mkdir -p target/examples
	$(CC) $(C_FLAGS) examples/c/basic.c -Ltarget/debug -ltokenizers $(RPATH_FLAG) -o target/examples/c_basic
	./target/examples/c_basic $(DATA_DIR)/gpt2.json
	$(CC) $(C_FLAGS) examples/c/batch_and_options.c -Ltarget/debug -ltokenizers $(RPATH_FLAG) -o target/examples/c_batch
	./target/examples/c_batch $(DATA_DIR)/bert-base-uncased.json
	$(CC) $(C_FLAGS) examples/c/streaming_decode.c -Ltarget/debug -ltokenizers $(RPATH_FLAG) -o target/examples/c_stream
	./target/examples/c_stream $(DATA_DIR)/gpt2.json
	$(CC) $(C_FLAGS) examples/c/multithreaded.c -Ltarget/debug -ltokenizers $(RPATH_FLAG) -lpthread -o target/examples/c_mt
	./target/examples/c_mt $(DATA_DIR)/gpt2.json
	$(CXX) $(CXX_FLAGS) examples/cpp/raii.cpp -Ltarget/debug -ltokenizers $(RPATH_FLAG) -o target/examples/cpp_raii
	./target/examples/cpp_raii $(DATA_DIR)/gpt2.json
	@if command -v zig >/dev/null 2>&1; then \
		echo "--- Running Zig example ---"; \
		(cd examples/zig && zig build run -Dlib_dir=../../target/debug -- ../../$(DATA_DIR)/gpt2.json); \
	fi
	@if command -v swiftc >/dev/null 2>&1; then \
		echo "--- Running Swift example ---"; \
		swiftc -module-cache-path target/examples/swift_cache -import-objc-header include/tokenizers.h examples/swift/main.swift -Ltarget/debug -Xlinker -rpath -Xlinker $(CURDIR)/target/debug -ltokenizers -o target/examples/swift_example && \
		./target/examples/swift_example $(DATA_DIR)/gpt2.json; \
	fi
	@if command -v cmake >/dev/null 2>&1; then \
		echo "--- Running CMake example ---"; \
		cmake -S examples/cmake -B target/examples/cmake_build -DTOKENIZERS_LIB_DIR=$(CURDIR)/target/debug && \
		cmake --build target/examples/cmake_build && \
		./target/examples/cmake_build/tokenizers_cmake_example $(DATA_DIR)/gpt2.json; \
	fi

test: check-header test-rust test-c test-cpp test-sanitizers test-slim examples

check-symbols: build
	$(NM_EXPORTS) target/release/libtokenizers.$(SHARED_EXT)

style:
	cargo fmt

check-style:
	cargo fmt --check
	cargo clippy $(CARGO_FLAGS) --all-targets -- -D warnings

clean:
	cargo clean
	rm -f test_c_api test_cpp_api test_c_api_asan
