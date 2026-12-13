//! A boxed slice for the lookup tables that are megabytes large and probed at random.
//!
//! A probe of such a table touches a page nobody can predict, and with 4 KiB pages a table of a
//! few megabytes is hundreds to thousands of them -- more than a first-level data TLB holds, so
//! most probes pay an address translation on top of their cache miss. Backed by 2 MiB pages the
//! same table is one to three TLB entries.
//!
//! On Linux, [`HugeTable`] aligns an allocation of 1 MiB or more to 2 MiB and asks the kernel
//! for transparent huge pages with `madvise(MADV_HUGEPAGE)`. Both are needed: the system
//! allocator maps a large block wherever it likes, and a huge page can only back a 2 MiB-aligned
//! range, so without the alignment a 2 MiB table would get none. The request is a hint -- with
//! transparent huge pages off, or no free 2 MiB range, the table is backed by small pages as
//! before. Smaller tables and other systems get a plain allocation.
use std::alloc::{self, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

#[cfg(target_os = "linux")]
const HUGE_PAGE: usize = 2 << 20;

pub(crate) struct HugeTable<T> {
    start: NonNull<T>,
    len: usize,
}

// SAFETY: a `HugeTable<T>` owns its elements, exactly like a `Box<[T]>`.
unsafe impl<T: Send> Send for HugeTable<T> {}
// SAFETY: as above; shared access only hands out `&[T]`.
unsafe impl<T: Sync> Sync for HugeTable<T> {}

impl<T: Copy> HugeTable<T> {
    /// A table holding a copy of `values`.
    pub(crate) fn new(values: &[T]) -> Self {
        let len = values.len();
        let layout = Self::layout(len);
        if layout.size() == 0 {
            return Self {
                start: NonNull::dangling(),
                len,
            };
        }
        // SAFETY: `layout` has a non-zero size.
        let Some(start) = NonNull::new(unsafe { alloc::alloc(layout) }.cast::<T>()) else {
            alloc::handle_alloc_error(layout)
        };
        // Before the first write: a page is backed when it is first touched, and only a range
        // already advised gets a huge page at that point.
        advise_huge(start.as_ptr().cast(), layout);
        // SAFETY: the allocation holds `len` elements of `T`, which is `Copy`, and cannot overlap
        // `values`: it was just made.
        unsafe {
            start
                .as_ptr()
                .copy_from_nonoverlapping(values.as_ptr(), len)
        };
        Self { start, len }
    }
}

impl<T> HugeTable<T> {
    /// The layout of a table of `len` elements. A function of `len` alone, so that `drop` frees
    /// with the layout `new` allocated with.
    fn layout(len: usize) -> Layout {
        let layout = Layout::array::<T>(len).expect("table size overflows isize");
        #[cfg(target_os = "linux")]
        if huge_bytes(layout.size()) > 0 {
            let size = layout.size().max(huge_bytes(layout.size()));
            return Layout::from_size_align(size, HUGE_PAGE).expect("table size overflows isize");
        }
        layout
    }
}

/// How many bytes of a table of `size` bytes go on huge pages: `size` rounded to the nearest
/// multiple of 2 MiB.
///
/// Rounding down alone would leave a 1.98 MiB table (llama-3's vocabulary) entirely on small
/// pages. Rounding up alone would give a 2.1 MiB table a second huge page for its last 100 KiB.
/// To the nearest, a tail of 1 MiB or more gets a huge page of its own, which costs at most
/// 1 MiB of memory the table does not use, and a shorter tail stays on small pages.
#[cfg(target_os = "linux")]
fn huge_bytes(size: usize) -> usize {
    size.saturating_add(HUGE_PAGE / 2) / HUGE_PAGE * HUGE_PAGE
}

/// Asks for huge pages over the part of the allocation [`huge_bytes`] selects.
#[cfg(target_os = "linux")]
fn advise_huge(start: *mut u8, layout: Layout) {
    if layout.align() < HUGE_PAGE {
        return;
    }
    let advised = layout.size() / HUGE_PAGE * HUGE_PAGE;
    // SAFETY: `start` is 2 MiB-aligned and `advised <= layout.size()` bytes from it are inside
    // the allocation, which is not initialised yet.
    // `MADV_HUGEPAGE` changes how the range is backed, not its contents. A failure (no
    // transparent huge pages in this kernel) leaves the range on small pages, which is what it
    // had: nothing to handle.
    // `MADV_DONTNEED` then drops whatever backs the range now. The allocator may have handed
    // out memory it had in use before, already backed by small pages, and those would stay
    // until the kernel got around to collapsing them; dropped, the first write faults in a huge
    // page. It discards the range's contents, of which there are none yet.
    unsafe {
        libc::madvise(start.cast(), advised, libc::MADV_HUGEPAGE);
        libc::madvise(start.cast(), advised, libc::MADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_huge(_start: *mut u8, _layout: Layout) {}

impl<T> Deref for HugeTable<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `start` points to `len` initialised elements (dangling and aligned when the
        // table is empty), and they live as long as `self`.
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.len) }
    }
}

impl<T> DerefMut for HugeTable<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.start.as_ptr(), self.len) }
    }
}

impl<T: Copy> Clone for HugeTable<T> {
    fn clone(&self) -> Self {
        Self::new(self)
    }
}

impl<T> Drop for HugeTable<T> {
    fn drop(&mut self) {
        // `T: Copy` at construction, so there are no elements to drop, only the block to free.
        let layout = Self::layout(self.len);
        if layout.size() != 0 {
            // SAFETY: allocated in `new` with this same layout.
            unsafe { alloc::dealloc(self.start.as_ptr().cast(), layout) };
        }
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for HugeTable<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::HugeTable;

    #[test]
    fn holds_what_it_was_built_from() {
        // empty, small, rounded up to one huge page, and one huge page plus a small-page tail
        for len in [0usize, 1, 1000, (1 << 20) / 8 + 5, (2 << 20) / 8 + 12345] {
            let values: Vec<u64> = (0..len as u64).map(|i| i * 31 + 7).collect();
            let mut table = HugeTable::new(&values);
            assert_eq!(&*table, &values[..]);
            if len >= (1 << 20) / 8 && cfg!(target_os = "linux") {
                assert_eq!(table.as_ptr() as usize % (2 << 20), 0);
            }
            if let Some(last) = table.last_mut() {
                *last = 1;
            }
            let copy = table.clone();
            assert_eq!(&*copy, &*table);
        }
    }
}
