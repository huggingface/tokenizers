use crate::tokenizer::Result;
use crate::tokenizer::pipeline::{Encoding, Token};

/// The various possible padding directions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PaddingDirection {
    Left,
    Right,
}

impl std::convert::AsRef<str> for PaddingDirection {
    fn as_ref(&self) -> &str {
        match self {
            PaddingDirection::Left => "left",
            PaddingDirection::Right => "right",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct PaddingParams {
    pub strategy: PaddingStrategy,
    pub direction: PaddingDirection,
    pub pad_to_multiple_of: Option<usize>,
    pub pad_id: u32,
    pub pad_type_id: u8,
    pub pad_token: String,
}

impl Default for PaddingParams {
    fn default() -> Self {
        Self {
            strategy: PaddingStrategy::BatchLongest,
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id: 0,
            pad_type_id: 0,
            pad_token: String::from("[PAD]"),
        }
    }
}

impl PaddingParams {
    /// Pad every encoding to `length` tokens (`PaddingStrategy::Fixed(length)`).
    pub fn fixed(length: usize) -> Self {
        Self {
            strategy: PaddingStrategy::Fixed(length),
            ..Self::default()
        }
    }

    /// Pad every encoding in a batch to the length of the longest one (`PaddingStrategy::BatchLongest`).
    pub fn batch_longest() -> Self {
        Self::default()
    }

    pub fn with_strategy(mut self, strategy: PaddingStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    pub fn with_direction(mut self, direction: PaddingDirection) -> Self {
        self.direction = direction;
        self
    }

    pub fn with_pad_to_multiple_of(mut self, multiple: impl Into<Option<usize>>) -> Self {
        self.pad_to_multiple_of = multiple.into();
        self
    }

    pub fn with_pad_id(mut self, pad_id: u32) -> Self {
        self.pad_id = pad_id;
        self
    }

    pub fn with_pad_type_id(mut self, pad_type_id: u8) -> Self {
        self.pad_type_id = pad_type_id;
        self
    }

    pub fn with_pad_token(mut self, pad_token: impl Into<String>) -> Self {
        self.pad_token = pad_token.into();
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PaddingStrategy {
    BatchLongest,
    Fixed(usize),
}

/// Pad `encodings` in place as described by `params`.
///
/// This is what [`EncodeHandle::wait`](crate::pipeline::EncodeHandle::wait) does when padding is
/// on. Call it yourself when the encodings come from separate `encode` calls, for example when
/// single requests are collected into one batch later: with
/// [`PaddingStrategy::BatchLongest`] every encoding is padded to the longest one in `encodings`.
///
/// Encode those requests with
/// [`EncodeOptions::without_padding`](crate::pipeline::EncodeOptions::without_padding). Otherwise a
/// tokenizer that has padding in its settings, such as a fixed length, pads each request on its
/// own, and padding the batch afterwards cannot make the encodings shorter.
pub fn pad_encodings(encodings: &mut [Encoding], params: &PaddingParams) -> Result<()> {
    if encodings.is_empty() {
        return Ok(());
    }

    let mut pad_length = match params.strategy {
        PaddingStrategy::Fixed(size) => size,
        PaddingStrategy::BatchLongest => encodings.iter().map(Encoding::len).max().unwrap(),
    };

    if let Some(multiple) = params.pad_to_multiple_of
        && multiple > 0
        && pad_length % multiple > 0
    {
        pad_length += multiple - pad_length % multiple;
    }

    encodings
        .iter_mut()
        .for_each(|encoding| pad_one(encoding, pad_length, params));

    Ok(())
}

fn pad_one(encoding: &mut Encoding, target_length: usize, params: &PaddingParams) {
    let original_len = encoding.ids.len();
    if original_len >= target_length {
        return;
    }
    let pad_length = target_length - original_len;
    let pad_id = Token::from(params.pad_id);
    let pad_type_id = params.pad_type_id;

    let mut ids = std::mem::take(&mut encoding.ids);
    let mut type_ids =
        std::mem::take(&mut encoding.type_ids).unwrap_or_else(|| vec![0; original_len]);
    let mut attention_mask =
        std::mem::take(&mut encoding.attention_mask).unwrap_or_else(|| vec![1; original_len]);

    match params.direction {
        PaddingDirection::Left => {
            ids = (0..pad_length).map(|_| pad_id).chain(ids).collect();
            type_ids = (0..pad_length)
                .map(|_| pad_type_id)
                .chain(type_ids)
                .collect();
            attention_mask = (0..pad_length).map(|_| 0).chain(attention_mask).collect();
        }
        PaddingDirection::Right => {
            ids.extend((0..pad_length).map(|_| pad_id));
            type_ids.extend((0..pad_length).map(|_| pad_type_id));
            attention_mask.extend((0..pad_length).map(|_| 0));
        }
    }

    *encoding = Encoding {
        ids,
        type_ids: Some(type_ids),
        attention_mask: Some(attention_mask),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tokens(ids: impl IntoIterator<Item = u32>) -> Vec<Token> {
        ids.into_iter().map(Token::from).collect()
    }

    fn make_encoding(ids: impl IntoIterator<Item = u32>) -> Encoding {
        Encoding {
            ids: make_tokens(ids),
            type_ids: None,
            attention_mask: None,
        }
    }

    #[test]
    fn test_multiple_of() {
        fn get_encodings() -> [Encoding; 2] {
            [make_encoding(0..5), make_encoding(0..3)]
        }

        // Test fixed
        let mut encodings = get_encodings();
        let mut params = PaddingParams {
            strategy: PaddingStrategy::Fixed(7),
            direction: PaddingDirection::Right,
            pad_to_multiple_of: Some(8),
            pad_id: 0,
            pad_type_id: 0,
            pad_token: String::from("[PAD]"),
        };
        pad_encodings(&mut encodings, &params).unwrap();
        assert!(encodings.iter().all(|e| e.len() == 8));

        // Test batch
        let mut encodings = get_encodings();
        params.strategy = PaddingStrategy::BatchLongest;
        params.pad_to_multiple_of = Some(6);
        pad_encodings(&mut encodings, &params).unwrap();
        assert!(encodings.iter().all(|e| e.len() == 6));

        // Do not crash with 0
        params.pad_to_multiple_of = Some(0);
        pad_encodings(&mut encodings, &params).unwrap();
    }

    #[test]
    fn test_noop() {
        let mut encodings = [make_encoding(0..5)];
        let params = PaddingParams {
            strategy: PaddingStrategy::Fixed(5),
            ..PaddingParams::default()
        };

        pad_encodings(&mut encodings, &params).unwrap();

        assert_eq!(encodings[0].ids(), [0, 1, 2, 3, 4]);
        assert!(encodings[0].attention_mask().is_none());
    }

    #[test]
    fn test_pad_right() {
        let mut encodings = [make_encoding(0..3)];
        let params = PaddingParams {
            strategy: PaddingStrategy::Fixed(5),
            direction: PaddingDirection::Right,
            pad_id: 99,
            ..PaddingParams::default()
        };

        pad_encodings(&mut encodings, &params).unwrap();

        assert_eq!(encodings[0].ids(), [0, 1, 2, 99, 99]);
        assert_eq!(encodings[0].attention_mask().unwrap(), [1, 1, 1, 0, 0]);
    }

    #[test]
    fn test_pad_left() {
        let mut encodings = [make_encoding(0..3)];
        let params = PaddingParams {
            strategy: PaddingStrategy::Fixed(5),
            direction: PaddingDirection::Left,
            pad_id: 99,
            ..PaddingParams::default()
        };

        pad_encodings(&mut encodings, &params).unwrap();

        assert_eq!(encodings[0].ids(), [99, 99, 0, 1, 2]);
        assert_eq!(encodings[0].attention_mask().unwrap(), [0, 0, 1, 1, 1]);
    }

    #[test]
    fn test_type_ids_right() {
        let mut encodings = [Encoding {
            ids: make_tokens(0..3),
            type_ids: Some(vec![1, 1, 1]),
            attention_mask: None,
        }];
        let params = PaddingParams {
            strategy: PaddingStrategy::Fixed(5),
            direction: PaddingDirection::Right,
            pad_type_id: 7,
            ..PaddingParams::default()
        };

        pad_encodings(&mut encodings, &params).unwrap();

        assert_eq!(encodings[0].type_ids().unwrap(), [1, 1, 1, 7, 7]);
    }

    #[test]
    fn test_type_ids_left() {
        let mut encodings = [Encoding {
            ids: make_tokens(0..3),
            type_ids: Some(vec![1, 1, 1]),
            attention_mask: None,
        }];
        let params = PaddingParams {
            strategy: PaddingStrategy::Fixed(5),
            direction: PaddingDirection::Left,
            pad_type_id: 7,
            ..PaddingParams::default()
        };

        pad_encodings(&mut encodings, &params).unwrap();

        assert_eq!(encodings[0].type_ids().unwrap(), [7, 7, 1, 1, 1]);
    }

    #[test]
    fn test_type_ids_missing() {
        let mut encodings = [make_encoding(0..3)];
        let params = PaddingParams {
            strategy: PaddingStrategy::Fixed(5),
            direction: PaddingDirection::Right,
            pad_type_id: 7,
            ..PaddingParams::default()
        };

        pad_encodings(&mut encodings, &params).unwrap();

        assert_eq!(encodings[0].type_ids().unwrap(), [0, 0, 0, 7, 7]);
    }

    #[test]
    fn fluent_builders_set_all_fields() {
        let params = PaddingParams::fixed(4)
            .with_direction(PaddingDirection::Left)
            .with_pad_to_multiple_of(8)
            .with_pad_id(42)
            .with_pad_type_id(3)
            .with_pad_token("<pad>");

        assert_eq!(params.strategy, PaddingStrategy::Fixed(4));
        assert_eq!(params.direction, PaddingDirection::Left);
        assert_eq!(params.pad_to_multiple_of, Some(8));
        assert_eq!(params.pad_id, 42);
        assert_eq!(params.pad_type_id, 3);
        assert_eq!(params.pad_token, "<pad>");

        let batch = PaddingParams::batch_longest()
            .with_pad_to_multiple_of(Some(16))
            .with_pad_to_multiple_of(None)
            .with_strategy(PaddingStrategy::Fixed(10));
        assert_eq!(batch.strategy, PaddingStrategy::Fixed(10));
        assert_eq!(batch.pad_to_multiple_of, None);
    }
}
