//! The vector scans that split the input into runs

/// The number of leading bytes that satisfy `pred`
pub(super) fn leading_len(bytes: &[u8], pred: impl Fn(u8) -> bool) -> usize {
    let mut len = 0;
    // A whole chunk is tested without stopping early, so this compiles to vector compares.
    for chunk in bytes.as_chunks::<16>().0 {
        let all_match = chunk.iter().fold(true, |all, &b| all & pred(b));
        if !all_match {
            break;
        }
        len += 16;
    }
    for &b in &bytes[len..] {
        if !pred(b) {
            break;
        }
        len += 1;
    }
    len
}
