//! Tools a chat model can call (SPEC §5h P2-8). Qwen3 and farabi are trained on the
//! "Hermes" format: the tool definitions go into the system turn as JSON, the model answers
//! with
//!
//! ```text
//! <tool_call>
//! {"name": "calculator", "arguments": {"expression": "123 * 456"}}
//! </tool_call>
//! ```
//!
//! and the program sends the result back in a `tool` message. [`parse_tool_calls`] reads
//! such a reply as vLLM's Hermes parser does, [`Tool::run`] runs a call.
//!
//! The only tool so far is the [calculator](calculate): exact rational arithmetic on `i128`
//! (so `0.1 + 0.2` is `0.3` and `1/3` stays a fraction), falling back to `f64` only for
//! irrational results (`sqrt(2)`) or numbers beyond `i128`, which it marks with `≈`.

use rust_gpt::dataset::json::{self, Json};

use crate::{Error, Result};

/// A call the model made: the tool's name and its arguments as a JSON object, written as
/// Python's `json.dumps(arguments, ensure_ascii=False)` does (what vLLM passes on, and what
/// the chat template writes back into the history).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// The function name.
    pub name: String,
    /// The arguments, a JSON object.
    pub arguments: String,
}

/// A tool the model may call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    /// [`calculate`]: one arithmetic expression.
    Calculator,
}

/// The calculator's definition, as `json.dumps` writes the OpenAI-style dictionary
/// (`tests/fixtures/gen_qwen3_tool_fixtures.py` checks it against Python).
const CALCULATOR: &str = r#"{"type": "function", "function": {"name": "calculator", "description": "Evaluates an arithmetic expression exactly and returns the result. Use it for every calculation instead of computing in your head.", "parameters": {"type": "object", "properties": {"expression": {"type": "string", "description": "The expression, for example 12.5 * (3 + 4) / 2, 2^10, 15% * 80 or sqrt(144). Operators: + - * / ^ %, parentheses, sqrt()."}}, "required": ["expression"]}}}"#;

/// The system message `rustllm chat` and `eval` use with tools when none is given. Measured
/// on Qwen3-1.7B (phone, 2026-12-25, `kk_calc_eval.jsonl`, greedy, no thinking): with this
/// instruction the model called the calculator for 31 of 32 questions (26 right); with a
/// Kazakh instruction to the same effect for 7 (17 right); without tools 13 were right.
pub const SYSTEM: &str = "You are a helpful assistant. For every calculation, call the calculator tool; never compute numbers in your head. Answer briefly in Kazakh.";

/// Names [`Tool::from_name`] accepts, for messages.
const NAMES: &str = "calc";

impl Tool {
    /// Parses a tool name for `--tools` (`calc` or `calculator`).
    ///
    /// # Errors
    /// [`Error::Config`] for any other name.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "calc" | "calculator" => Ok(Self::Calculator),
            other => Err(Error::Config(format!("unknown tool {other:?}; tools: {NAMES}"))),
        }
    }

    /// The function name the model calls.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Calculator => "calculator",
        }
    }

    /// The JSON definition that goes into the system turn.
    pub const fn definition(self) -> &'static str {
        match self {
            Self::Calculator => CALCULATOR,
        }
    }

    /// Runs a call to this tool and returns the text for the `tool` message: the result,
    /// or `error: …`, which the model can read and react to.
    pub fn run(self, arguments: &str) -> String {
        match self {
            Self::Calculator => {
                let expression = match json::parse(arguments) {
                    Ok(Json::Object(fields)) => fields.into_iter().find(|(k, _)| k == "expression").map(|(_, v)| v),
                    _ => None,
                };
                match expression {
                    Some(Json::String(e)) => calculate(&e).unwrap_or_else(|e| format!("error: {e}")),
                    Some(Json::Number(x)) => calculate(&format_f64(x)).unwrap_or_else(|e| format!("error: {e}")),
                    _ => "error: the arguments need an \"expression\" string".into(),
                }
            }
        }
    }
}

/// Finds the tool a call names.
pub fn find_tool(tools: &[Tool], name: &str) -> Option<Tool> {
    tools.iter().copied().find(|t| t.name() == name)
}

/// Reads the tool calls in a reply, as vLLM's Hermes parser does: every
/// `<tool_call>…</tool_call>` block (the last one may lack its end tag) holds a JSON object
/// with a string `name` and an object `arguments`. Returns the text before the first block
/// (trailing white space removed, so the template renders the reply as the model wrote it)
/// and the calls, or `None` if the reply has no block or any block is not such an object
/// (then the whole reply is an ordinary answer).
pub fn parse_tool_calls(reply: &str) -> Option<(String, Vec<ToolCall>)> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let first = reply.find(OPEN)?;
    let mut calls = Vec::new();
    let mut rest = &reply[first..];
    while let Some(start) = rest.find(OPEN) {
        let body = &rest[start + OPEN.len()..];
        let (inner, next) = match body.find(CLOSE) {
            Some(end) => (&body[..end], &body[end + CLOSE.len()..]),
            None => (body, ""),
        };
        let Ok(Json::Object(fields)) = json::parse(inner.trim()) else { return None };
        let field = |key: &str| fields.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        let Some(Json::String(name)) = field("name") else { return None };
        let arguments = match field("arguments") {
            Some(object @ Json::Object(_)) => py_json(object),
            None => "{}".into(),
            Some(_) => return None,
        };
        calls.push(ToolCall { name: name.clone(), arguments });
        rest = next;
    }
    Some((reply[..first].trim_end().to_string(), calls))
}

/// `json.dumps(value, ensure_ascii=False)`: separators `", "` and `": "`, keys in their
/// order. Whole numbers below 2⁵³ are written as integers (the parsed value no longer says
/// whether the source had `1` or `1.0`).
pub fn py_json(value: &Json) -> String {
    let mut out = String::new();
    write_py_json(value, &mut out);
    out
}

fn write_py_json(value: &Json, out: &mut String) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Number(x) => out.push_str(&format_f64(*x)),
        Json::String(s) => write_py_string(s, out),
        Json::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Json::Object(fields) => {
            out.push('{');
            for (i, (key, item)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_string(key, out);
                out.push_str(": ");
                write_py_json(item, out);
            }
            out.push('}');
        }
    }
}

fn write_py_string(s: &str, out: &mut String) {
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
}

fn format_f64(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 9_007_199_254_740_992.0 { format!("{}", x as i64) } else { format!("{x:?}") }
}

// --- the calculator ----------------------------------------------------------------------

/// Longest expression accepted, in characters.
const MAX_CHARS: usize = 1000;
/// Deepest nesting of parentheses and unary signs.
const MAX_DEPTH: usize = 64;
/// Largest exact integer exponent.
const MAX_EXPONENT: i128 = 10_000;
/// Significant digits of an approximate result.
const DIGITS: usize = 12;

/// Evaluates an arithmetic expression and formats the result.
///
/// Numbers: `12`, `3.5` or `3,5`, `.5`, `1e6`. Operators by precedence: `^` (also `**`,
/// right-associative, binds tighter than a leading minus: `-2^2` is `-4`), postfix `%`
/// (divides by 100), `* / :` (also `×`, `·`, `÷`), `+ -` (also `−`). Parentheses `( )` or
/// `[ ]`, `sqrt(x)` or `√x`.
///
/// Results are exact while they are rational and fit `i128`: an integer (`56088`), a finite
/// decimal (`0.125`), or a fraction with its value (`1/3 ≈ 0.333333333333`). Irrational
/// results and overflow give `≈` and 12 significant digits.
///
/// # Errors
/// A message for the model: a syntax error with its position, division by zero, the root of
/// a negative number, a non-finite result.
pub fn calculate(expression: &str) -> std::result::Result<String, String> {
    let chars: Vec<char> = expression.chars().collect();
    if chars.len() > MAX_CHARS {
        return Err(format!("the expression is longer than {MAX_CHARS} characters"));
    }
    let mut p = Parser { chars, pos: 0, depth: 0 };
    p.skip_space();
    if p.pos == p.chars.len() {
        return Err("empty expression".into());
    }
    let value = p.sum()?;
    p.skip_space();
    if p.pos < p.chars.len() {
        return Err(format!("unexpected {:?} at position {}", p.chars[p.pos], p.pos + 1));
    }
    format_num(value)
}

/// A number: an exact fraction `n/d` (`d > 0`, lowest terms) or an approximation.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Num {
    Exact(i128, i128),
    Approx(f64),
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl Num {
    /// `n/d` in lowest terms, or `None` if a value overflows.
    fn ratio(n: i128, d: i128) -> Option<Self> {
        let g = gcd(n.unsigned_abs(), d.unsigned_abs());
        let g = i128::try_from(g).ok()?;
        let (mut n, mut d) = (n / g, d / g);
        if d < 0 {
            (n, d) = (n.checked_neg()?, d.checked_neg()?);
        }
        Some(Self::Exact(n, d))
    }

    fn value(self) -> f64 {
        match self {
            Self::Exact(n, d) => n as f64 / d as f64,
            Self::Approx(x) => x,
        }
    }

    fn is_zero(self) -> bool {
        self.value() == 0.0
    }

    fn add(self, o: Self) -> Self {
        if let (Self::Exact(a, b), Self::Exact(c, d)) = (self, o) {
            let exact = a.checked_mul(d).and_then(|x| c.checked_mul(b).and_then(|y| x.checked_add(y))).zip(b.checked_mul(d));
            if let Some(r) = exact.and_then(|(n, d)| Self::ratio(n, d)) {
                return r;
            }
        }
        Self::Approx(self.value() + o.value())
    }

    fn neg(self) -> Self {
        match self {
            Self::Exact(n, d) => n.checked_neg().map_or(Self::Approx(-(n as f64) / d as f64), |n| Self::Exact(n, d)),
            Self::Approx(x) => Self::Approx(-x),
        }
    }

    fn mul(self, o: Self) -> Self {
        if let (Self::Exact(a, b), Self::Exact(c, d)) = (self, o) {
            if let Some(r) = a.checked_mul(c).zip(b.checked_mul(d)).and_then(|(n, d)| Self::ratio(n, d)) {
                return r;
            }
        }
        Self::Approx(self.value() * o.value())
    }

    fn recip(self) -> std::result::Result<Self, String> {
        if self.is_zero() {
            return Err("division by zero".into());
        }
        Ok(match self {
            Self::Exact(n, d) => Self::ratio(d, n).unwrap_or(Self::Approx(d as f64 / n as f64)),
            Self::Approx(x) => Self::Approx(1.0 / x),
        })
    }

    fn pow(self, e: Self) -> std::result::Result<Self, String> {
        if let Self::Exact(k, 1) = e {
            if k.abs() <= MAX_EXPONENT {
                if k < 0 && self.is_zero() {
                    return Err("division by zero (0 to a negative power)".into());
                }
                let mut result = Self::Exact(1, 1);
                let mut base = self;
                let mut k_abs = k.unsigned_abs();
                while k_abs > 0 {
                    if k_abs & 1 == 1 {
                        result = result.mul(base);
                    }
                    k_abs >>= 1;
                    if k_abs > 0 {
                        base = base.mul(base);
                    }
                }
                return if k < 0 { result.recip() } else { Ok(result) };
            }
        }
        let (b, x) = (self.value(), e.value());
        if b < 0.0 && x.fract() != 0.0 {
            return Err("a negative number to a fractional power is not a real number".into());
        }
        Ok(Self::Approx(b.powf(x)))
    }

    fn sqrt(self) -> std::result::Result<Self, String> {
        if self.value() < 0.0 {
            return Err("the square root of a negative number is not a real number".into());
        }
        if let Self::Exact(n, d) = self {
            if let (Some(a), Some(b)) = (isqrt(n), isqrt(d)) {
                return Ok(Self::Exact(a, b));
            }
        }
        Ok(Self::Approx(self.value().sqrt()))
    }
}

/// The exact square root of `n ≥ 0`, if `n` is a perfect square.
fn isqrt(n: i128) -> Option<i128> {
    let mut r = (n as f64).sqrt() as i128;
    while r > 0 && r.checked_mul(r).is_none_or(|s| s > n) {
        r -= 1;
    }
    while (r + 1).checked_mul(r + 1).is_some_and(|s| s <= n) {
        r += 1;
    }
    (r * r == n).then_some(r)
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn skip_space(&mut self) {
        while self.chars.get(self.pos).is_some_and(|c| c.is_whitespace()) {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<char> {
        self.skip_space();
        self.chars.get(self.pos).copied()
    }

    fn error(&self, what: &str) -> String {
        match self.chars.get(self.pos) {
            Some(c) => format!("{what}, found {c:?} at position {}", self.pos + 1),
            None => format!("{what} at the end"),
        }
    }

    fn enter(&mut self) -> std::result::Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH { Err(format!("the expression is nested deeper than {MAX_DEPTH}")) } else { Ok(()) }
    }

    /// sum := product (('+' | '-') product)*
    fn sum(&mut self) -> std::result::Result<Num, String> {
        let mut value = self.product()?;
        loop {
            match self.peek() {
                Some('+') => {
                    self.pos += 1;
                    value = value.add(self.product()?);
                }
                Some('-' | '−') => {
                    self.pos += 1;
                    value = value.add(self.product()?.neg());
                }
                _ => return Ok(value),
            }
        }
    }

    /// product := unary (('*' | '/' | ':') unary)*
    fn product(&mut self) -> std::result::Result<Num, String> {
        let mut value = self.unary()?;
        loop {
            match self.peek() {
                Some('*' | '×' | '·' | '⋅') if self.chars.get(self.pos + 1) != Some(&'*') => {
                    self.pos += 1;
                    value = value.mul(self.unary()?);
                }
                Some('/' | ':' | '÷') => {
                    self.pos += 1;
                    value = value.mul(self.unary()?.recip()?);
                }
                _ => return Ok(value),
            }
        }
    }

    /// unary := ('-' | '+') unary | power
    fn unary(&mut self) -> std::result::Result<Num, String> {
        match self.peek() {
            Some(c @ ('-' | '−' | '+')) => {
                self.pos += 1;
                self.enter()?;
                let v = self.unary()?;
                self.depth -= 1;
                Ok(if c == '+' { v } else { v.neg() })
            }
            _ => self.power(),
        }
    }

    /// power := postfix ('^' unary)?
    fn power(&mut self) -> std::result::Result<Num, String> {
        let base = self.postfix()?;
        let caret = match self.peek() {
            Some('^') => 1,
            Some('*') if self.chars.get(self.pos + 1) == Some(&'*') => 2,
            _ => return Ok(base),
        };
        self.pos += caret;
        self.enter()?;
        let exponent = self.unary()?;
        self.depth -= 1;
        base.pow(exponent)
    }

    /// postfix := atom '%'*
    fn postfix(&mut self) -> std::result::Result<Num, String> {
        let mut value = self.atom()?;
        while self.peek() == Some('%') {
            self.pos += 1;
            value = value.mul(Num::Exact(1, 100));
        }
        Ok(value)
    }

    /// atom := number | '(' sum ')' | 'sqrt' '(' sum ')' | '√' atom
    fn atom(&mut self) -> std::result::Result<Num, String> {
        match self.peek() {
            Some(open @ ('(' | '[')) => {
                self.pos += 1;
                self.enter()?;
                let v = self.sum()?;
                self.depth -= 1;
                let close = if open == '(' { ')' } else { ']' };
                if self.peek() != Some(close) {
                    return Err(self.error(&format!("expected {close:?}")));
                }
                self.pos += 1;
                Ok(v)
            }
            Some('√') => {
                self.pos += 1;
                self.enter()?;
                let v = self.postfix()?;
                self.depth -= 1;
                v.sqrt()
            }
            Some(c) if c.is_ascii_digit() || c == '.' => self.number(),
            Some(c) if c.is_alphabetic() => {
                let start = self.pos;
                while self.chars.get(self.pos).is_some_and(|c| c.is_alphanumeric()) {
                    self.pos += 1;
                }
                let name: String = self.chars[start..self.pos].iter().collect::<String>().to_lowercase();
                if name != "sqrt" {
                    self.pos = start;
                    return Err(self.error("unknown name (only sqrt is known)"));
                }
                if self.peek() != Some('(') {
                    return Err(self.error("expected '(' after sqrt"));
                }
                self.atom()?.sqrt()
            }
            _ => Err(self.error("expected a number")),
        }
    }

    /// number := digits [('.' | ',') digits] [('e' | 'E') ['+' | '-'] digits]
    fn number(&mut self) -> std::result::Result<Num, String> {
        let digits = |p: &mut Self| {
            let start = p.pos;
            while p.chars.get(p.pos).is_some_and(char::is_ascii_digit) {
                p.pos += 1;
            }
            p.chars[start..p.pos].iter().collect::<String>()
        };
        let start = self.pos;
        let whole = digits(self);
        let mut fraction = String::new();
        if matches!(self.chars.get(self.pos), Some('.' | ',')) && self.chars.get(self.pos + 1).is_some_and(char::is_ascii_digit) {
            self.pos += 1;
            fraction = digits(self);
        }
        if whole.is_empty() && fraction.is_empty() {
            return Err(self.error("expected a number"));
        }
        let mut exponent: i128 = 0;
        if matches!(self.chars.get(self.pos), Some('e' | 'E')) {
            let save = self.pos;
            self.pos += 1;
            let negative = match self.chars.get(self.pos) {
                Some('-') => {
                    self.pos += 1;
                    true
                }
                Some('+') => {
                    self.pos += 1;
                    false
                }
                _ => false,
            };
            let e = digits(self);
            if e.is_empty() {
                self.pos = save;
            } else {
                let e: i128 = e.parse().map_err(|_| format!("exponent too large at position {}", save + 1))?;
                exponent = if negative { -e } else { e };
            }
        }
        let text: String = self.chars[start..self.pos].iter().map(|&c| if c == ',' { '.' } else { c }).collect();
        // mantissa digits as an integer, scaled by 10^(exponent − fraction digits)
        let exact = format!("{whole}{fraction}")
            .parse::<i128>()
            .ok()
            .and_then(|m| exponent.checked_sub(fraction.len() as i128).map(|s| (m, s)))
            .and_then(|(m, s)| {
                let ten = Num::Exact(10, 1);
                let scale = if s.abs() <= 40 { ten.pow(Num::Exact(s, 1)).ok()? } else { return None };
                match Num::Exact(m, 1).mul(scale) {
                    r @ Num::Exact(..) => Some(r),
                    Num::Approx(_) => None,
                }
            });
        Ok(exact.unwrap_or_else(|| Num::Approx(text.parse().unwrap_or(f64::INFINITY))))
    }
}

/// Formats a result (see [`calculate`]).
fn format_num(v: Num) -> std::result::Result<String, String> {
    match v {
        Num::Exact(n, 1) => Ok(n.to_string()),
        Num::Exact(n, d) => Ok(finite_decimal(n, d).unwrap_or_else(|| format!("{n}/{d} ≈ {}", approximate(n as f64 / d as f64)))),
        Num::Approx(x) if x.is_finite() => Ok(format!("≈ {}", approximate(x))),
        Num::Approx(_) => Err("the result is too large".into()),
    }
}

/// `n/d` as an exact decimal, if `d` has no prime factors but 2 and 5 and it fits.
fn finite_decimal(n: i128, d: i128) -> Option<String> {
    let (mut rest, mut twos, mut fives) = (d, 0u32, 0u32);
    while rest % 2 == 0 {
        rest /= 2;
        twos += 1;
    }
    while rest % 5 == 0 {
        rest /= 5;
        fives += 1;
    }
    if rest != 1 {
        return None;
    }
    let places = twos.max(fives);
    let scaled = n.checked_mul(10i128.checked_pow(places)?)? / d;
    let digits = scaled.unsigned_abs().to_string();
    let digits = format!("{digits:0>width$}", width = places as usize + 1);
    let (int, frac) = digits.split_at(digits.len() - places as usize);
    Some(format!("{}{int}.{frac}", if n < 0 { "-" } else { "" }))
}

/// `x` with [`DIGITS`] significant digits, trailing zeros removed; scientific notation
/// outside 1e-6…1e15.
fn approximate(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let trim = |s: String| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
    };
    let a = x.abs();
    if (1e-6..1e15).contains(&a) {
        let magnitude = a.log10().floor() as i64;
        let places = (DIGITS as i64 - 1 - magnitude).clamp(0, 20) as usize;
        trim(format!("{x:.places$}"))
    } else {
        let s = format!("{x:.prec$e}", prec = DIGITS - 1);
        let (mantissa, exponent) = s.split_once('e').unwrap_or((&s, "0"));
        format!("{}e{exponent}", trim(mantissa.to_string()))
    }
}
