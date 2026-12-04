//! Download `tokenizer.json` from the Hugging Face Hub using the runtime's `fetch`.

use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::pipeline::Tokenizer;

const HUB_URL: &str = "https://huggingface.co";

type FetchFn<'env> = Function<'env, FnArgs<(String, Object<'env>)>, PromiseRaw<'env, Object<'env>>>;

/// Options for `Tokenizer.fromPretrained`.
#[napi(object)]
#[derive(Default)]
pub struct PretrainedOptions<'env> {
  /// The git revision to download the file from: commit ID, branch name or tag name.
  /// Defaults to `"main"` when omitted.
  pub revision: Option<String>,
  /// An optional HF access token (looks like `hf_xxxx`) to authenticate the download call.
  /// Required to download files from private or gated repositories.
  /// Defaults to `process.env.HF_TOKEN` when omitted and `hubUrl` is not overridden.
  pub token: Option<String>,
  /// The folder of the repo that holds `tokenizer.json`.
  /// Defaults to the repo root when omitted.
  pub subfolder: Option<String>,
  /// The URL to download from.
  /// Defaults to `process.env.HF_ENDPOINT` or `"https://huggingface.co"` when omitted.
  pub hub_url: Option<String>,
  /// An optional override of the `fetch` function.
  /// Defaults to the global `fetch` when omitted.
  #[napi(ts_type = "typeof globalThis.fetch")]
  pub fetch: Option<FetchFn<'env>>,
}

fn non_empty_env(name: &str) -> Option<String> {
  std::env::var(name).ok().filter(|value| !value.is_empty())
}

fn encode_uri_component(env: &Env, value: &str) -> Result<String> {
  let encode: Function<String, String> =
    env.get_global()?.get_named_property("encodeURIComponent")?;
  encode.call(value.to_owned())
}

fn make_url(env: &Env, identifier: &str, options: &PretrainedOptions<'_>) -> Result<String> {
  let hub_url = options
    .hub_url
    .clone()
    .or_else(|| non_empty_env("HF_ENDPOINT"))
    .unwrap_or_else(|| HUB_URL.to_owned());
  let hub_url = hub_url.trim_end_matches('/');

  // Escape slashes (`/`) so the Hub resolves refs such as `refs/pr/1`.
  let revision = encode_uri_component(env, options.revision.as_deref().unwrap_or("main"))?;

  let file = match options
    .subfolder
    .as_deref()
    .map(|s| s.trim_matches('/'))
    .filter(|s| !s.is_empty())
  {
    Some(subfolder) => format!("{subfolder}/tokenizer.json"),
    None => "tokenizer.json".to_owned(),
  };

  Ok(format!("{hub_url}/{identifier}/resolve/{revision}/{file}"))
}

fn resolve_token(options: &PretrainedOptions<'_>) -> Option<String> {
  match &options.token {
    Some(token) => (!token.is_empty()).then(|| token.clone()),
    // Only fall back to HF_TOKEN when targeting the default/HF_ENDPOINT host,
    // so an explicit custom hubUrl never receives the ambient HF_TOKEN by accident.
    None if options.hub_url.is_none() => non_empty_env("HF_TOKEN"),
    None => None,
  }
}

fn format_user_agent() -> String {
  let mut parts = vec![
    format!("tokenizers/{}", env!("CARGO_PKG_VERSION")),
    "bindings/node".to_owned(),
  ];
  if let Some(origin) = non_empty_env("HF_HUB_USER_AGENT_ORIGIN") {
    parts.push(origin);
  }
  parts.join("; ")
}

fn make_request_init<'env>(env: &'env Env, token: Option<&str>) -> Result<Object<'env>> {
  let global = env.get_global()?;
  let headers_ctor: Function<'env, (), Object<'env>> = global.get_named_property("Headers")?;
  let headers = headers_ctor.new_instance(())?.coerce_to_object()?;
  let set: Function<'env, FnArgs<(String, String)>, ()> = headers.get_named_property("set")?;
  set.apply(
    headers,
    ("User-Agent".to_owned(), format_user_agent()).into(),
  )?;
  if let Some(token) = token {
    set.apply(
      headers,
      ("Authorization".to_owned(), format!("Bearer {token}")).into(),
    )?;
  }
  let mut init = Object::new(env)?;
  init.set("headers", headers)?;
  Ok(init)
}

fn reject_promise<'env, T>(env: &'env Env, error: Error) -> Result<PromiseRaw<'env, T>> {
  let promise_ctor = env
    .get_global()?
    .get_named_property::<Unknown<'env>>("Promise")?
    .coerce_to_object()?;
  let reject: Function<'env, JsError, PromiseRaw<'env, T>> =
    promise_ctor.get_named_property("reject")?;
  reject.apply(promise_ctor, JsError::from(error))
}

/// Downloads `tokenizer.json` from the Hub via `fetch` and parses it into a [`Tokenizer`].
pub(crate) fn from_pretrained<'env>(
  env: &'env Env,
  identifier: &str,
  options: Option<PretrainedOptions<'env>>,
) -> Result<PromiseRaw<'env, Tokenizer>> {
  match start_fetch(env, identifier, options) {
    Ok(promise) => Ok(promise),
    Err(error) => reject_promise(env, error),
  }
}

fn start_fetch<'env>(
  env: &'env Env,
  identifier: &str,
  options: Option<PretrainedOptions<'env>>,
) -> Result<PromiseRaw<'env, Tokenizer>> {
  let options = options.unwrap_or_default();
  let url = make_url(env, identifier, &options)?;
  let token = resolve_token(&options);
  let init = make_request_init(env, token.as_deref())?;

  let fetch = match options.fetch {
    Some(fetch) => fetch,
    None => env.get_global()?.get_named_property("fetch")?,
  };

  let response_promise = fetch.call((url.clone(), init).into())?;
  // `response.text()` returns a JS Promise; returning it as `Unknown` lets JS `Promise.then`
  // flatten it so the next `.then` receives the resolved JSON string directly.
  let text_promise = response_promise.then(move |ctx| {
    let response = ctx.value;
    let ok: bool = response.get_named_property("ok")?;
    if !ok {
      let status: u32 = response.get_named_property("status")?;
      return Err(Error::from_reason(format!("{status} fetching {url}")));
    }
    let text: Function<(), Unknown> = response.get_named_property("text")?;
    text.apply(response, ())
  })?;

  text_promise.then(|ctx| {
    let json = ctx.value.coerce_to_string()?.into_utf8()?.into_owned()?;
    Tokenizer::from_json(json)
  })
}
