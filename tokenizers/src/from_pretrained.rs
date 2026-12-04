use std::borrow::Cow;
use std::collections::HashMap;

use hf_hub::{HFClient, split_id};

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

/// Download, cache, and load `tokenizer.json` from the Hugging Face Hub.
///
/// Upgrades legacy `1.0` configs automatically when the `convert` feature is enabled (default);
/// otherwise only canonical `2.0` configs are accepted.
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

    // `HFClient::builder()` is the `ApiBuilder::from_env()` of hf-hub 1.x: endpoint, cache dir
    // and token all fall back to the environment (`HF_ENDPOINT`, `HF_HOME`, `HF_TOKEN`) and to the
    // token file `huggingface-cli login` writes, and only at `build` time.
    let mut builder = HFClient::builder().user_agent(format_user_agent(&params.user_agent));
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

fn sanitize_user_agent(item: &str) -> Cow<'_, str> {
    if item.contains(['/', ';']) {
        Cow::Owned(item.replace(['/', ';'], "-"))
    } else {
        Cow::Borrowed(item)
    }
}

fn format_user_agent(entries: &HashMap<String, String>) -> String {
    let mut parts = vec![format!("tokenizers/{}", env!("CARGO_PKG_VERSION"))];
    if let Ok(origin) = std::env::var("HF_HUB_USER_AGENT_ORIGIN")
        && !origin.is_empty()
    {
        parts.push(origin);
    }
    let mut extra: Vec<String> = entries
        .iter()
        .map(|(k, v)| format!("{}/{}", sanitize_user_agent(k), sanitize_user_agent(v)))
        .collect();
    extra.sort();
    parts.extend(extra);
    parts.join("; ")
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

    #[test]
    fn format_user_agent_includes_crate_version_and_sanitized_entries() {
        let mut ua = HashMap::new();
        ua.insert("app/name".to_string(), "1.0;beta".to_string());
        ua.insert("framework".to_string(), "candle".to_string());

        let formatted = format_user_agent(&ua);
        assert!(formatted.starts_with(&format!("tokenizers/{}", env!("CARGO_PKG_VERSION"))));
        assert!(formatted.contains("app-name/1.0-beta; framework/candle"));
    }
}
