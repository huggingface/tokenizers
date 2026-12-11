use std::ops::Range;

/// Writes a space at the start of a piece that does not start with one.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct PrefixSpace;

impl PrefixSpace {
    /// Appends `piece` to `out`, with a space in front unless `piece` is empty or starts with one.
    pub(crate) fn normalize_into(&self, piece: &str, out: &mut String) {
        self.rewrite(piece, |range, prefix| match prefix {
            Some(prefix) => out.push(prefix),
            None => out.push_str(&piece[range]),
        });
    }

    pub(crate) fn rewrite(&self, piece: &str, mut emit: impl FnMut(Range<usize>, Option<char>)) {
        if !piece.is_empty() && !piece.starts_with(' ') {
            emit(0..0, Some(' '));
        }
        emit(0..piece.len(), None);
    }
}
