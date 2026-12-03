//! The Qwen3 chat format (ChatML), as rendered by the `chat_template` in Qwen3's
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

/// Renders `messages` in the Qwen3 chat format. With `add_generation_prompt` the text ends
/// with the start of an assistant turn; `enable_thinking = false` then adds an empty
/// reasoning block so the model answers directly. A system message that is not first is
/// rendered like a user turn with role `system`, as the template does.
pub fn qwen3_prompt(messages: &[Message], add_generation_prompt: bool, enable_thinking: bool) -> String {
    let mut out = String::new();
    if let Some(first) = messages.first().filter(|m| m.role == Role::System) {
        out.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", first.content));
    }
    // The last user message that is not a tool response: reasoning is kept only after it.
    let last_query = messages
        .iter()
        .rposition(|m| m.role == Role::User && !is_tool_response(&m.content))
        .unwrap_or(messages.len().saturating_sub(1));
    for (i, m) in messages.iter().enumerate() {
        match m.role {
            Role::System if i == 0 => {}
            Role::System | Role::User => out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.name(), m.content)),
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
                if i > last_query && (last || !reasoning.is_empty()) {
                    out.push_str(&format!(
                        "<|im_start|>assistant\n<think>\n{}\n</think>\n\n{}",
                        strip_nl(&reasoning),
                        content.trim_start_matches('\n')
                    ));
                } else {
                    out.push_str(&format!("<|im_start|>assistant\n{content}"));
                }
                out.push_str("<|im_end|>\n");
            }
            Role::Tool => {
                if i == 0 || messages[i - 1].role != Role::Tool {
                    out.push_str("<|im_start|>user");
                }
                out.push_str(&format!("\n<tool_response>\n{}\n</tool_response>", m.content));
                if i + 1 == messages.len() || messages[i + 1].role != Role::Tool {
                    out.push_str("<|im_end|>\n");
                }
            }
        }
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        if !enable_thinking {
            out.push_str("<think>\n\n</think>\n\n");
        }
    }
    out
}
