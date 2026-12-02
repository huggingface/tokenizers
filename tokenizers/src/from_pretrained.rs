use std::collections::HashMap;

use hf_hub::{HFClientBuilder, split_id};

use crate::{Result, Tokenizer, from_file};

/// Additional parameters for [`from_pretrained`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FromPretrainedParameters {
    pub revision: String,
    pub user_agent: HashMap<String, String>,
    pub token: Option<String>,
}

impl Default for FromPretrainedParameters {
    fn default() -> Self {
        Self {
            revision: "main".into(),
            user_agent: HashMap::new(),
            token: None,
        }
    }
}

impl FromPretrainedParameters {
    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = revision.into();
        self
    }

    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    pub fn with_user_agent(mut self, user_agent: HashMap<String, String>) -> Self {
        self.user_agent = user_agent;
        self
    }
}

/// Download and cache `tokenizer.json` from the Hugging Face Hub and load it.
///
/// With the default `convert` feature enabled, legacy `1.0` configs are automatically
/// canonicalized to `2.0` before loading. With `convert` disabled, only canonical `2.0` configs
/// are accepted.
pub fn from_pretrained<S: AsRef<str>>(
    identifier: S,
    params: Option<FromPretrainedParameters>,
) -> Result<Tokenizer> {
    let identifier: String = identifier.as_ref().to_string();

    let valid_chars = ['-', '_', '.', '/'];
    let is_valid_char = |x: char| x.is_alphanumeric() || valid_chars.contains(&x);

    let valid = identifier.chars().all(is_valid_char);
    let valid_chars_stringified = valid_chars
        .iter()
        .fold(vec![], |mut buf, x| {
            buf.push(format!("'{x}'"));
            buf
        })
        .join(", "); // "'/', '-', '_', '.'"
    if !valid {
        return Err(format!(
            "Model \"{identifier}\" contains invalid characters, expected only alphanumeric or {valid_chars_stringified}"
        )
        .into());
    }
    let params = params.unwrap_or_default();

    let revision = &params.revision;
    let valid_revision = revision.chars().all(is_valid_char);
    if !valid_revision {
        return Err(format!(
            "Revision \"{revision}\" contains invalid characters, expected only alphanumeric or {valid_chars_stringified}"
        )
        .into());
    }

    // `HFClientBuilder::new()` is the `ApiBuilder::from_env()` of hf-hub 1.x: endpoint, cache dir
    // and token all fall back to the environment (`HF_ENDPOINT`, `HF_HOME`, `HF_TOKEN`) and to the
    // token file `huggingface-cli login` writes, and only at `build` time.
    let mut builder = HFClientBuilder::new();
    if let Some(token) = params.token {
        builder = builder.token(token);
    }
    let client = builder.build_sync()?;

    // hf-hub 1.x addresses a repo as owner + name rather than one string. `split_id` yields an
    // empty owner for a short-form id like `gpt2`, which the repo handle accepts as-is.
    let (owner, name) = split_id(&identifier);
    let path = client
        .model(owner, name)
        .download_file()
        .filename("tokenizer.json")
        .revision(params.revision)
        .send()?;

    from_file(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Neither case reaches the network: both are refused by the character checks above, before a
    /// client is ever built.
    #[test]
    fn invalid_characters_are_refused_before_any_request() {
        assert!(from_pretrained("docs?", None).is_err());
        assert!(
            from_pretrained(
                "bert-base-cased",
                Some(FromPretrainedParameters::default().with_revision("gpt?")),
            )
            .is_err()
        );
    }

    #[test]
    fn fluent_builders_set_all_fields() {
        let mut ua = HashMap::new();
        ua.insert("app".to_string(), "test".to_string());
        let params = FromPretrainedParameters::default()
            .with_revision("v1.0")
            .with_token("hf_secret")
            .with_user_agent(ua.clone());

        assert_eq!(params.revision, "v1.0");
        assert_eq!(params.token.as_deref(), Some("hf_secret"));
        assert_eq!(params.user_agent, ua);
    }
}
