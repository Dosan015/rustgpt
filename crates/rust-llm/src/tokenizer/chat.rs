//! The Qwen3 chat format (ChatML) and farabi's variant of it ([`ChatTemplate`]), as rendered by the `chat_template` in Qwen3's
//! `tokenizer_config.json` for conversations without tool definitions.
//!
//! ```text
//! <|im_start|>system
//! You are helpful.<|im_end|>
//! <|im_start|>user
//! Hi<|im_end|>
//! <|im_start|>assistant
//! <think>
//!
//! </think>
//!
//! ```
//!
//! The last two lines are added only with `enable_thinking = false`, which tells the
//! model to answer without reasoning first.

use rust_gpt::dataset::json::{self, Json};

use super::{AddedTokens, Tokenizer};
use crate::hash::fnv;
use crate::{Error, Result};

/// Who wrote a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Instructions for the model.
    System,
    /// The person.
    User,
    /// The model.
    Assistant,
    /// The result of a tool call.
    Tool,
}

impl Role {
    /// The role's name in the template.
    pub const fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Author.
    pub role: Role,
    /// Text. An assistant message may contain `<think>…</think>` reasoning.
    pub content: String,
}

impl Message {
    /// A message from `role`.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into() }
    }
}

fn is_tool_response(content: &str) -> bool {
    content.starts_with("<tool_response>") && content.ends_with("</tool_response>")
}

/// Python's `s.strip('\n')`, `lstrip`, `rstrip` for newlines only.
fn strip_nl(s: &str) -> &str {
    s.trim_matches('\n')
}

/// Which chat template a model was trained with. Both are ChatML; they differ in how the
/// reasoning of earlier assistant messages is rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplate {
    /// Qwen3: reasoning is kept only after the last user message.
    #[default]
    Qwen3,
    /// nur-dev/farabi-1.7b: reasoning is always kept, and never invented when absent.
    Farabi,
}

/// FNV-1a of the known Jinja templates, trailing white space removed.
const KNOWN_TEMPLATES: [(u64, ChatTemplate); 2] =
    [(0x959a_4551_391a_6549, ChatTemplate::Qwen3), (0x0f41_84e5_f9ef_ec32, ChatTemplate::Farabi)];

impl ChatTemplate {
    /// Parses a template name (`qwen3` or `farabi`).
    ///
    /// # Errors
    /// [`Error::Config`] for any other name.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "qwen3" => Ok(Self::Qwen3),
            "farabi" => Ok(Self::Farabi),
            other => Err(Error::Config(format!("the chat template must be qwen3 or farabi, not {other:?}"))),
        }
    }

    /// Recognises a model's Jinja source. Only the exact known templates are accepted:
    /// Jinja is not interpreted, and a similar template could render differently.
    ///
    /// # Errors
    /// [`Error::Config`] for an unknown template.
    pub fn from_jinja(source: &str) -> Result<Self> {
        let hash = fnv(source.trim_end().as_bytes());
        KNOWN_TEMPLATES
            .iter()
            .find(|(h, _)| *h == hash)
            .map(|(_, t)| *t)
            .ok_or_else(|| Error::Config("unknown chat template; choose one with --template qwen3|farabi".into()))
    }

    /// The template of a model, from its `chat_template.jinja` (which wins, as in
    /// transformers) or the `chat_template` of its `tokenizer_config.json`; `lookup` returns
    /// the contents of these files. Without either, [`ChatTemplate::Qwen3`].
    ///
    /// # Errors
    /// [`Error::Format`] if `tokenizer_config.json` is not valid JSON; otherwise as
    /// [`ChatTemplate::from_jinja`].
    pub fn detect<'a>(lookup: impl Fn(&str) -> Option<&'a str>) -> Result<Self> {
        if let Some(source) = lookup("chat_template.jinja") {
            return Self::from_jinja(source);
        }
        let Some(text) = lookup("tokenizer_config.json") else {
            return Ok(Self::default());
        };
        let root = json::parse(text).map_err(|e| Error::Format(format!("tokenizer_config.json: not valid JSON: {e}")))?;
        match root.get("chat_template") {
            None | Some(Json::Null) => Ok(Self::default()),
            Some(Json::String(source)) => Self::from_jinja(source),
            Some(_) => Err(Error::Config("unsupported chat_template (not a string); choose one with --template qwen3|farabi".into())),
        }
    }

    /// Renders `messages` as text. With `add_generation_prompt` it ends with the start of
    /// an assistant turn; `enable_thinking = false` then adds an empty reasoning block so
    /// the model answers directly. A system message that is not first is rendered like a
    /// user turn with role `system`, as the templates do.
    pub fn render(self, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> String {
        let mut p = Parts::default();
        self.write(messages, add_generation_prompt, enable_thinking, &mut p);
        p.0.into_iter().map(|part| part.text).collect()
    }

    /// Renders and encodes `messages`. The template's own control tokens become token ids;
    /// everything else, message contents included, is encoded as plain text, so a message
    /// that contains `<|im_end|>` cannot end its turn.
    pub fn encode(self, tok: &Tokenizer, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> Vec<u32> {
        let mut p = Parts::default();
        self.write(messages, add_generation_prompt, enable_thinking, &mut p);
        let (mut ids, mut pending) = (Vec::new(), String::new());
        for part in p.0 {
            match part.control.then(|| tok.added_token_id(&part.text)).flatten() {
                Some(id) => {
                    ids.extend(tok.encode(&pending, AddedTokens::AsText));
                    pending.clear();
                    ids.push(id);
                }
                // neighbouring text is encoded together: merges may cross the boundary
                None => pending.push_str(&part.text),
            }
        }
        ids.extend(tok.encode(&pending, AddedTokens::AsText));
        ids
    }

    fn write(self, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool, out: &mut Parts) {
        // The last user message that is not a tool response.
        let last_query = messages
            .iter()
            .rposition(|m| m.role == Role::User && !is_tool_response(&m.content))
            .unwrap_or(messages.len().saturating_sub(1));
        for (i, m) in messages.iter().enumerate() {
            match m.role {
                Role::System | Role::User => {
                    out.control("<|im_start|>");
                    out.text(&format!("{}\n{}", m.role.name(), m.content));
                    out.control("<|im_end|>");
                    out.text("\n");
                }
                Role::Assistant => {
                    let (mut reasoning, mut content) = (String::new(), m.content.as_str());
                    if let Some(end) = content.find("</think>") {
                        let before = content[..end].trim_end_matches('\n');
                        let after_open = before.rsplit("<think>").next().unwrap_or(before);
                        reasoning = after_open.trim_start_matches('\n').to_string();
                        let last_close = content.rfind("</think>").expect("found above");
                        content = content[last_close + "</think>".len()..].trim_start_matches('\n');
                    }
                    let last = i + 1 == messages.len();
                    let keep = match self {
                        Self::Qwen3 => i > last_query && (last || !reasoning.is_empty()),
                        Self::Farabi => !reasoning.is_empty(),
                    };
                    out.control("<|im_start|>");
                    out.text("assistant\n");
                    if keep {
                        out.control("<think>");
                        out.text(&format!("\n{}\n", strip_nl(&reasoning)));
                        out.control("</think>");
                        out.text(&format!("\n\n{}", content.trim_start_matches('\n')));
                    } else {
                        out.text(content);
                    }
                    out.control("<|im_end|>");
                    out.text("\n");
                }
                Role::Tool => {
                    if i == 0 || messages[i - 1].role != Role::Tool {
                        out.control("<|im_start|>");
                        out.text("user");
                    }
                    out.text("\n");
                    out.control("<tool_response>");
                    out.text(&format!("\n{}\n", m.content));
                    out.control("</tool_response>");
                    if i + 1 == messages.len() || messages[i + 1].role != Role::Tool {
                        out.control("<|im_end|>");
                        out.text("\n");
                    }
                }
            }
        }
        if add_generation_prompt {
            out.control("<|im_start|>");
            out.text("assistant\n");
            if !enable_thinking {
                out.control("<think>");
                out.text("\n\n");
                out.control("</think>");
                out.text("\n\n");
            }
        }
    }
}

/// A piece of a rendered prompt: a control token of the template, or text.
struct Part {
    text: String,
    control: bool,
}

#[derive(Default)]
struct Parts(Vec<Part>);

impl Parts {
    fn control(&mut self, token: &str) {
        self.0.push(Part { text: token.into(), control: true });
    }

    fn text(&mut self, text: &str) {
        self.0.push(Part { text: text.into(), control: false });
    }
}

/// [`ChatTemplate::Qwen3`]'s [`render`](ChatTemplate::render).
pub fn qwen3_prompt(messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> String {
    ChatTemplate::Qwen3.render(messages, add_generation_prompt, enable_thinking)
}
