//! The Qwen3 chat format (ChatML), farabi's and Qwen3.5's variants of it, and Llama 3.2's
//! format ([`ChatTemplate`]), as rendered by the models' `chat_template`s. Tool definitions
//! and tool calls ([`crate::tools`]) are rendered for Qwen3 and farabi only.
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
//! model to answer without reasoning first. Qwen3.5 opens the reasoning block itself when
//! thinking is on (`<think>` and a newline) and trims every message.
//!
//! Llama 3.2 always starts with a system turn that holds the date:
//!
//! ```text
//! <|begin_of_text|><|start_header_id|>system<|end_header_id|>
//!
//! Cutting Knowledge Date: December 2023
//! Today Date: 05 Dec 2026
//!
//! You are helpful.<|eot_id|><|start_header_id|>user<|end_header_id|>
//!
//! Hi<|eot_id|><|start_header_id|>assistant<|end_header_id|>
//!
//! ```
//!
//! Mistral v0.3 Instruct has no system turn: the system message goes in front of the last
//! user message, and there is no generation prompt (the model answers after `[/INST]`):
//!
//! ```text
//! <s>[INST] Hi[/INST] Hello!</s>[INST] You are helpful.
//!
//! And now?[/INST]
//! ```
//!
//! Gemma 3 has no system turn either: the system message and a blank line go in front of the
//! first message; the assistant's role is `model`:
//!
//! ```text
//! <bos><start_of_turn>user
//! You are helpful.
//!
//! Hi<end_of_turn>
//! <start_of_turn>model
//! ```

use rust_gpt::dataset::json::{self, Json};

use super::{AddedTokens, Tokenizer};
use crate::hash::fnv;
use crate::tools::ToolCall;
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
    /// Tools an assistant message called (after its text), in order.
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    /// A message from `role`.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), tool_calls: Vec::new() }
    }

    /// An assistant message that calls tools after `content` (which may be empty).
    pub fn tool_calls(content: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self { role: Role::Assistant, content: content.into(), tool_calls: calls }
    }
}

fn is_tool_response(content: &str) -> bool {
    content.starts_with("<tool_response>") && content.ends_with("</tool_response>")
}

/// Python's `s.strip('\n')`, `lstrip`, `rstrip` for newlines only.
fn strip_nl(s: &str) -> &str {
    s.trim_matches('\n')
}

/// Which chat template a model was trained with. Qwen3 and farabi are ChatML and differ in
/// how the reasoning of earlier assistant messages is rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTemplate {
    /// Qwen3: reasoning is kept only after the last user message.
    #[default]
    Qwen3,
    /// nur-dev/farabi-1.7b: reasoning is always kept, and never invented when absent.
    Farabi,
    /// Llama 3.2 Instruct: header tokens, `<|eot_id|>`, a dated system turn; no reasoning.
    Llama3,
    /// Qwen3.5 (issai/Qwen3.5-4B-Kazakh): messages trimmed, reasoning kept only after the
    /// last user message (an empty block there too), `<think>` opened by the prompt.
    Qwen35,
    /// Mistral v0.3 Instruct: `[INST] … [/INST]`, the system message in the last user turn.
    Mistral,
    /// Gemma 3 (instruction-tuned): `<start_of_turn>user|model`, the system message in front of
    /// the first turn, messages trimmed.
    Gemma3,
    /// Phi-3 Instruct: `<|user|>\n … <|end|>\n`, system and assistant turns alike, no reasoning.
    Phi3,
}

/// FNV-1a of the known Jinja templates, trailing white space removed.
const KNOWN_TEMPLATES: [(u64, ChatTemplate); 7] = [
    (0x959a_4551_391a_6549, ChatTemplate::Qwen3),
    (0x0f41_84e5_f9ef_ec32, ChatTemplate::Farabi),
    (0x368f_4c34_b855_4414, ChatTemplate::Llama3),
    (0xf07c_510f_47fb_aca0, ChatTemplate::Qwen35),
    (MISTRAL_HASH, ChatTemplate::Mistral),
    // Gemma 3 1B/4B instruct (google/gemma-3-*-it and the unsloth mirrors); under the Gemma Terms
    // of Use, so not in the repository
    (0xd19b_6ff3_a49d_eea5, ChatTemplate::Gemma3),
    // microsoft/Phi-3-mini-4k-instruct (`tests/fixtures/phi3.jinja`, MIT)
    (0xeceb_db26_677c_663d, ChatTemplate::Phi3),
];

/// FNV-1a of Mistral-7B-Instruct-v0.3's template (`tests/fixtures/mistral.jinja`).
const MISTRAL_HASH: u64 = 0x2487_e6e7_9d63_45cf;

/// The names [`ChatTemplate::from_name`] accepts, for messages.
const NAMES: &str = "qwen3|farabi|llama3|qwen3.5|mistral|gemma3|phi3";

impl ChatTemplate {
    /// Parses a template name (`qwen3`, `farabi`, `llama3`, `qwen3.5`, `mistral`, `gemma3` or
    /// `phi3`).
    ///
    /// # Errors
    /// [`Error::Config`] for any other name.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "qwen3" => Ok(Self::Qwen3),
            "farabi" => Ok(Self::Farabi),
            "llama3" => Ok(Self::Llama3),
            "qwen3.5" => Ok(Self::Qwen35),
            "mistral" => Ok(Self::Mistral),
            "gemma3" => Ok(Self::Gemma3),
            "phi3" => Ok(Self::Phi3),
            other => Err(Error::Config(format!("the chat template must be one of {NAMES}, not {other:?}"))),
        }
    }

    /// The token that ends a turn: `<|im_end|>`, `<|eot_id|>` for Llama 3, `</s>` for Mistral,
    /// `<end_of_turn>` for Gemma 3, `<|end|>` for Phi-3.
    pub const fn end_of_turn(self) -> &'static str {
        match self {
            Self::Qwen3 | Self::Farabi | Self::Qwen35 => "<|im_end|>",
            Self::Llama3 => "<|eot_id|>",
            Self::Mistral => "</s>",
            Self::Gemma3 => "<end_of_turn>",
            Self::Phi3 => "<|end|>",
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
            .ok_or_else(|| Error::Config(format!("unknown chat template; choose one with --template {NAMES}")))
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
            Some(_) => Err(Error::Config(format!("unsupported chat_template (not a string); choose one with --template {NAMES}"))),
        }
    }

    /// Renders `messages` as text. With `add_generation_prompt` it ends with the start of
    /// an assistant turn; for Qwen3 and farabi `enable_thinking = false` then adds an
    /// empty reasoning block so the model answers directly. A system message that is not
    /// first is rendered like a user turn with role `system`, as the templates do. Llama 3
    /// writes today's date (UTC) into its system turn, as transformers'
    /// `strftime_now("%d %b %Y")` does.
    ///
    /// Qwen3.5's Jinja template refuses a conversation without a user question (a message
    /// that is not a tool response) or with a system message that is not first; here the
    /// last message then counts as the question, and a late system message is a turn of
    /// its own.
    pub fn render(self, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> String {
        self.render_on(&today(), messages, add_generation_prompt, enable_thinking)
    }

    /// [`render`](Self::render) with a given date for Llama 3 (e.g. `"05 Dec 2026"`).
    pub fn render_on(self, date: &str, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> String {
        let mut p = Parts::default();
        self.write(date, messages, &[], add_generation_prompt, enable_thinking, &mut p);
        p.0.into_iter().map(|part| part.text).collect()
    }

    /// Whether this template can render tool definitions and tool calls here.
    pub const fn supports_tools(self) -> bool {
        matches!(self, Self::Qwen3 | Self::Farabi)
    }

    fn check_tools(self, messages: &[Message], tools: &[&str]) -> Result<()> {
        let calls = messages.iter().any(|m| !m.tool_calls.is_empty());
        if (calls || !tools.is_empty()) && !self.supports_tools() {
            return Err(Error::Config(format!("tools are supported only with the qwen3 and farabi templates, not {self:?}")));
        }
        Ok(())
    }

    /// [`render`](Self::render) with tool definitions (`tools`: each one's JSON, as
    /// [`Tool::definition`](crate::tools::Tool::definition) gives it) in the system turn and
    /// the messages' tool calls, as the Qwen3 and farabi templates write them.
    ///
    /// # Errors
    /// [`Error::Config`] for another template, if there are tools or tool calls.
    pub fn render_with_tools(self, messages: &[Message], tools: &[&str], add_generation_prompt: bool, enable_thinking: bool) -> Result<String> {
        self.check_tools(messages, tools)?;
        let mut p = Parts::default();
        self.write(&today(), messages, tools, add_generation_prompt, enable_thinking, &mut p);
        Ok(p.0.into_iter().map(|part| part.text).collect())
    }

    /// [`encode`](Self::encode) with tools, as [`render_with_tools`](Self::render_with_tools).
    /// `<tool_call>` and `</tool_call>` of the template become token ids.
    ///
    /// # Errors
    /// As [`render_with_tools`](Self::render_with_tools).
    pub fn encode_with_tools(self, tok: &Tokenizer, messages: &[Message], tools: &[&str], add_generation_prompt: bool, enable_thinking: bool) -> Result<Vec<u32>> {
        self.check_tools(messages, tools)?;
        Ok(self.encode_parts(&today(), tok, messages, tools, add_generation_prompt, enable_thinking))
    }

    /// Renders and encodes `messages`. The template's own control tokens become token ids;
    /// everything else, message contents included, is encoded as plain text, so a message
    /// that contains `<|im_end|>` cannot end its turn.
    pub fn encode(self, tok: &Tokenizer, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> Vec<u32> {
        self.encode_on(&today(), tok, messages, add_generation_prompt, enable_thinking)
    }

    /// [`encode`](Self::encode) with a given date for Llama 3.
    pub fn encode_on(self, date: &str, tok: &Tokenizer, messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> Vec<u32> {
        self.encode_parts(date, tok, messages, &[], add_generation_prompt, enable_thinking)
    }

    fn encode_parts(self, date: &str, tok: &Tokenizer, messages: &[Message], tools: &[&str], add_generation_prompt: bool, enable_thinking: bool) -> Vec<u32> {
        let mut p = Parts::default();
        self.write(date, messages, tools, add_generation_prompt, enable_thinking, &mut p);
        let (mut ids, mut pending) = (Vec::new(), String::new());
        // as Hugging Face tokenizes the rendered text: only text at its very start counts as
        // the start of the input (Mistral's tokenizer puts a `▁` there only)
        let encode = |ids: &mut Vec<u32>, text: &str| {
            let more = if ids.is_empty() { tok.encode(text, AddedTokens::AsText) } else { tok.encode_continued(text, AddedTokens::AsText) };
            ids.extend(more);
        };
        // a control token with rstrip (Phi-3's `<|user|>`, `<|end|>`, …) takes the white space after
        // it along, one with lstrip that in front of it, as Hugging Face tokenizes the rendered text
        let mut strip_next = false;
        for part in p.0 {
            match part.control.then(|| tok.added_token(&part.text)).flatten() {
                Some(token) => {
                    let text = if token.lstrip { pending.trim_end_matches(char::is_whitespace) } else { &pending };
                    encode(&mut ids, text);
                    pending.clear();
                    ids.push(token.id);
                    strip_next = token.rstrip;
                }
                // neighbouring text is encoded together: merges may cross the boundary
                None if strip_next => {
                    let text = part.text.trim_start_matches(char::is_whitespace);
                    strip_next = text.is_empty();
                    pending.push_str(text);
                }
                None => pending.push_str(&part.text),
            }
        }
        encode(&mut ids, &pending);
        ids
    }

    /// Renders into parts. `tools` is empty for templates without tool support
    /// ([`check_tools`](Self::check_tools) refuses them earlier).
    fn write(self, date: &str, messages: &[Message], tools: &[&str], add_generation_prompt: bool, enable_thinking: bool, out: &mut Parts) {
        match self {
            Self::Llama3 => return write_llama3(date, messages, add_generation_prompt, out),
            Self::Qwen35 => return write_qwen35(messages, add_generation_prompt, enable_thinking, out),
            Self::Mistral => return write_mistral(messages, out),
            Self::Gemma3 => return write_gemma3(messages, add_generation_prompt, out),
            Self::Phi3 => return write_phi3(messages, add_generation_prompt, out),
            Self::Qwen3 | Self::Farabi => {}
        }
        // With tools the first system message goes into the tools turn.
        let skip_first = !tools.is_empty() && messages.first().is_some_and(|m| m.role == Role::System);
        if !tools.is_empty() {
            out.control("<|im_start|>");
            out.text("system\n");
            if skip_first {
                out.text(&format!("{}\n\n", messages[0].content));
            }
            out.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            for tool in tools {
                out.text(&format!("\n{tool}"));
            }
            out.text("\n</tools>\n\nFor each function call, return a json object with function name and arguments within ");
            out.control("<tool_call>");
            out.control("</tool_call>");
            out.text(" XML tags:\n");
            out.control("<tool_call>");
            out.text("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n");
            out.control("</tool_call>");
            out.control("<|im_end|>");
            out.text("\n");
        }
        // The last user message that is not a tool response.
        let last_query = messages
            .iter()
            .rposition(|m| m.role == Role::User && !is_tool_response(&m.content))
            .unwrap_or(messages.len().saturating_sub(1));
        for (i, m) in messages.iter().enumerate() {
            if i == 0 && skip_first {
                continue;
            }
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
                        Self::Farabi | Self::Llama3 | Self::Qwen35 | Self::Mistral | Self::Gemma3 | Self::Phi3 => !reasoning.is_empty(),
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
                    for (n, call) in m.tool_calls.iter().enumerate() {
                        if n > 0 || !content.is_empty() {
                            out.text("\n");
                        }
                        out.control("<tool_call>");
                        out.text(&format!("\n{{\"name\": \"{}\", \"arguments\": {}}}\n", call.name, call.arguments));
                        out.control("</tool_call>");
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

/// The reasoning and the answer of an assistant message, as the Qwen templates split them:
/// the reasoning is between the last `<think>` before the first `</think>` and that
/// `</think>`, the answer follows the last `</think>`.
fn split_reasoning(content: &str) -> (&str, &str) {
    let Some(end) = content.find("</think>") else { return ("", content) };
    let before = content[..end].trim_end_matches('\n');
    let reasoning = before.rsplit("<think>").next().unwrap_or(before).trim_start_matches('\n');
    let last_close = content.rfind("</think>").expect("found above");
    (reasoning, content[last_close + "</think>".len()..].trim_start_matches('\n'))
}

/// Qwen3.5's template without tool definitions.
fn write_qwen35(messages: &[Message], add_generation_prompt: bool, enable_thinking: bool, out: &mut Parts) {
    let start = |out: &mut Parts, role: &str| {
        out.control("<|im_start|>");
        out.text(role);
    };
    let end = |out: &mut Parts| {
        out.control("<|im_end|>");
        out.text("\n");
    };
    // The last user message that is not a tool response (contents trimmed first).
    let last_query = messages
        .iter()
        .rposition(|m| m.role == Role::User && !is_tool_response(py_strip(&m.content)))
        .unwrap_or(messages.len().saturating_sub(1));
    for (i, m) in messages.iter().enumerate() {
        let content = py_strip(&m.content);
        match m.role {
            Role::System | Role::User => {
                start(out, &format!("{}\n{content}", m.role.name()));
                end(out);
            }
            Role::Assistant => {
                let (reasoning, answer) = split_reasoning(content);
                start(out, "assistant\n");
                if i > last_query {
                    out.control("<think>");
                    out.text(&format!("\n{}\n", py_strip(reasoning)));
                    out.control("</think>");
                    out.text(&format!("\n\n{answer}"));
                } else {
                    out.text(answer);
                }
                end(out);
            }
            Role::Tool => {
                if i > 0 && messages[i - 1].role != Role::Tool {
                    start(out, "user");
                }
                out.text("\n");
                out.control("<tool_response>");
                out.text(&format!("\n{content}\n"));
                out.control("</tool_response>");
                if i + 1 == messages.len() || messages[i + 1].role != Role::Tool {
                    end(out);
                }
            }
        }
    }
    if add_generation_prompt {
        start(out, "assistant\n");
        out.control("<think>");
        out.text("\n");
        if !enable_thinking {
            out.text("\n");
            out.control("</think>");
            out.text("\n\n");
        }
    }
}

/// Llama 3.2's template without tools: the first system message (trimmed) goes into the
/// dated system turn; tool results become `ipython` turns holding their JSON string.
fn write_llama3(date: &str, messages: &[Message], add_generation_prompt: bool, out: &mut Parts) {
    let header = |out: &mut Parts, role: &str| {
        out.control("<|start_header_id|>");
        out.text(role);
        out.control("<|end_header_id|>");
        out.text("\n\n");
    };
    let (system, rest) = match messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (py_strip(&first.content), rest),
        _ => ("", messages),
    };
    out.control("<|begin_of_text|>");
    header(out, "system");
    out.text(&format!("Cutting Knowledge Date: December 2023\nToday Date: {date}\n\n{system}"));
    out.control("<|eot_id|>");
    for m in rest {
        if m.role == Role::Tool {
            header(out, "ipython");
            out.text(&json_string(&m.content));
        } else {
            header(out, m.role.name());
            out.text(py_strip(&m.content));
        }
        out.control("<|eot_id|>");
    }
    if add_generation_prompt {
        header(out, "assistant");
    }
}

/// Mistral v0.3 Instruct's template without tools. A first system message goes in front of the
/// last user message (`system + "\n\n" + content`); assistant messages are trimmed and end with
/// `</s>`. The Jinja template refuses roles that do not alternate user/assistant and system
/// messages that are not first; here a late system message and a tool result are written as
/// user turns. The template ignores `add_generation_prompt`: the reply follows `[/INST]`.
fn write_mistral(messages: &[Message], out: &mut Parts) {
    let (system, rest) = match messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (Some(first.content.as_str()), rest),
        _ => (None, messages),
    };
    let last_user = rest.iter().rposition(|m| m.role == Role::User);
    out.control("<s>");
    for (i, m) in rest.iter().enumerate() {
        match m.role {
            Role::Assistant => {
                out.text(&format!(" {}", py_strip(&m.content)));
                out.control("</s>");
            }
            Role::User | Role::System | Role::Tool => {
                out.control("[INST]");
                match system {
                    Some(sys) if Some(i) == last_user => out.text(&format!(" {sys}\n\n{}", m.content)),
                    _ => out.text(&format!(" {}", m.content)),
                }
                out.control("[/INST]");
            }
        }
    }
}

/// Gemma 3's template. A first system message and `"\n\n"` go in front of the first other
/// message (untrimmed, before the trimmed content); every message is trimmed and written as
/// `<start_of_turn>ROLE\n…<end_of_turn>\n` with `model` for the assistant. The Jinja template
/// refuses roles that do not alternate user/assistant; here a late system message and a tool
/// result keep their role names (`system`, `tool`), as the template writes them where it accepts
/// them.
fn write_gemma3(messages: &[Message], add_generation_prompt: bool, out: &mut Parts) {
    let (system, rest) = match messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (Some(first.content.as_str()), rest),
        _ => (None, messages),
    };
    out.control("<bos>");
    for (i, m) in rest.iter().enumerate() {
        let role = match m.role {
            Role::User => "user",
            Role::Assistant => "model",
            Role::System => "system",
            Role::Tool => "tool",
        };
        out.control("<start_of_turn>");
        match system.filter(|_| i == 0) {
            Some(sys) => out.text(&format!("{role}\n{sys}\n\n{}", py_strip(&m.content))),
            None => out.text(&format!("{role}\n{}", py_strip(&m.content))),
        }
        out.control("<end_of_turn>");
        out.text("\n");
    }
    if add_generation_prompt {
        out.control("<start_of_turn>");
        out.text("model\n");
    }
}

/// Phi-3 Instruct's template: each system, user and assistant message as `<|role|>\n{content}<|end|>\n`
/// (others are left out, as the template does), then `<|assistant|>\n` or the end-of-text token.
fn write_phi3(messages: &[Message], add_generation_prompt: bool, out: &mut Parts) {
    for m in messages {
        let role = match m.role {
            Role::System => "<|system|>",
            Role::User => "<|user|>",
            Role::Assistant => "<|assistant|>",
            Role::Tool => continue,
        };
        out.control(role);
        out.text(&format!("\n{}", m.content));
        out.control("<|end|>");
        out.text("\n");
    }
    if add_generation_prompt {
        out.control("<|assistant|>");
        out.text("\n");
    } else {
        out.control("<|endoftext|>");
    }
}

/// Python's `str.strip()` (Jinja's `trim`): Unicode white space plus U+001C…U+001F.
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// `json.dumps(s, ensure_ascii=False)`, transformers' `tojson` for a string.
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Today's date (UTC) as `strftime("%d %b %Y")` writes it, e.g. `05 Dec 2026`.
pub fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    format_date(secs / 86_400)
}

/// `%d %b %Y` of the day `days` after 1970-01-01 (proleptic Gregorian calendar).
pub fn format_date(days: u64) -> String {
    // Howard Hinnant's civil_from_days
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!("{day:02} {} {year}", MONTHS[month as usize - 1])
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
