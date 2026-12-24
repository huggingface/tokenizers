// Keep the Linux RVV checks in sync with bitcannon::has_rvv.
pub(crate) fn has_rvv() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    unsafe extern "C" {
        fn getauxval(kind: usize) -> usize;
        fn prctl(option: i32, ...) -> i32;
    }
    const AT_HWCAP: usize = 16;
    const PR_RISCV_V_GET_CONTROL: i32 = 70;
    const PR_RISCV_V_VSTATE_CTRL_ON: i32 = 2;
    const PR_RISCV_V_VSTATE_CTRL_CUR_MASK: i32 = 3;
    static CACHED: AtomicU8 = AtomicU8::new(0);
    let supported = match CACHED.load(Ordering::Relaxed) {
        0 => {
            // Linux HWCAP exposes the standard V extension as bit ('V' - 'A').
            let yes = unsafe { getauxval(AT_HWCAP) & (1 << (b'V' - b'A')) != 0 };
            CACHED.store(1 + u8::from(yes), Ordering::Relaxed);
            yes
        }
        n => n == 2,
    };
    if !supported {
        return false;
    }
    // V control is per-thread, so each thread asks the kernel once. A thread that enables V
    // later stays on the scalar path, which is slower but correct.
    thread_local! {
        static ENABLED: bool = {
            let status = unsafe { prctl(PR_RISCV_V_GET_CONTROL, 0usize, 0usize, 0usize, 0usize) };
            // Fall back to HWCAP on kernels or emulators without this interface.
            status < 0 || status & PR_RISCV_V_VSTATE_CTRL_CUR_MASK == PR_RISCV_V_VSTATE_CTRL_ON
        };
    }
    ENABLED.with(|enabled| *enabled)
}
