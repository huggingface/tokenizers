//! RVV byte matching for the literal splitter's 64-byte blocks.
use core::arch::asm;

/// Compare 64 bytes with `b`, returning one bit per byte.
///
/// # Safety
/// RVV must be available and `base + 64 <= text.len()`.
#[inline]
pub(crate) unsafe fn eq64(text: &[u8], base: usize, b: u8) -> u64 {
    let mut mask = 0u64;
    // RVV guarantees VLEN >= 128: e8/m4 holds at least 64 bytes.
    // vsm writes the 64 comparison bits in byte order, including on unaligned input.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli zero, {len}, e8, m4, ta, ma",
            "vle8.v v8, ({src})",
            "vmseq.vx v0, v8, {byte}",
            "vsm.v v0, ({dst})",
            ".option pop",
            len = in(reg) 64usize,
            src = in(reg) text.as_ptr().add(base),
            byte = in(reg) b as usize,
            dst = in(reg) &mut mask,
            out("v0") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack),
        );
    }
    u64::from_le(mask)
}

/// Test whether any of the 64 bytes equals `b`.
///
/// # Safety
/// RVV must be available and `base + 64 <= text.len()`.
#[inline]
pub(crate) unsafe fn any64(text: &[u8], base: usize, b: u8) -> bool {
    let first: isize;
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli zero, {len}, e8, m4, ta, ma",
            "vle8.v v8, ({src})",
            "vmseq.vx v0, v8, {byte}",
            "vfirst.m {first}, v0",
            ".option pop",
            len = in(reg) 64usize,
            src = in(reg) text.as_ptr().add(base),
            byte = in(reg) b as usize,
            first = lateout(reg) first,
            out("v0") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack, readonly),
        );
    }
    first >= 0
}

/// Match a whole needle at 64 consecutive start positions, returning one bit per match.
///
/// # Safety
/// RVV must be available, `needle` must be nonempty, and every start position must
/// have room for the full needle: `base + 63 + needle.len() <= text.len()`.
#[inline]
pub(crate) unsafe fn match64(text: &[u8], base: usize, needle: &[u8]) -> u64 {
    let mut mask = 0u64;
    // Keep the intersection in v1 across the needle, writing the bitmap only once.
    // Stop as soon as no start positions survive, just like the scalar shift-and loop.
    unsafe {
        asm!(
            ".option push",
            ".option arch, +v",
            "vsetvli zero, {lanes}, e8, m4, ta, ma",
            "vmset.m v1",
            "2:",
            "lbu {byte}, 0({pat})",
            "vle8.v v8, ({src})",
            "vmseq.vx v0, v8, {byte}",
            "vmand.mm v1, v1, v0",
            "vfirst.m {first}, v1",
            "bltz {first}, 3f",
            "addi {src}, {src}, 1",
            "addi {pat}, {pat}, 1",
            "addi {remaining}, {remaining}, -1",
            "bnez {remaining}, 2b",
            "3:",
            "vsm.v v1, ({dst})",
            ".option pop",
            lanes = in(reg) 64usize,
            src = inout(reg) text.as_ptr().add(base) => _,
            pat = inout(reg) needle.as_ptr() => _,
            remaining = inout(reg) needle.len() => _,
            byte = out(reg) _,
            first = out(reg) _,
            dst = in(reg) &mut mask,
            out("v0") _, out("v1") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            options(nostack),
        );
    }
    u64::from_le(mask)
}
