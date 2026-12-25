"""Independent reference for tool definitions and tool calls in the Qwen3 and farabi chat
templates (tests/tools_test.rs): qwen3_tools_chat.jsonl, rendered by jinja2 from
qwen3.jinja and farabi.jinja with transformers' `tojson` (json.dumps, ensure_ascii=False,
keys unsorted). Tool calls are passed as vLLM's Hermes parser passes them: arguments as the
string json.dumps(arguments, ensure_ascii=False).

Needs jinja2 (pip install jinja2):
    python3 gen_qwen3_tool_fixtures.py
"""
import json
import os

import jinja2

HERE = os.path.dirname(os.path.abspath(__file__))


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)  # as transformers does
env.filters["tojson"] = tojson

CALCULATOR = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluates an arithmetic expression exactly and returns the result. Use it for every calculation instead of computing in your head.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The expression, for example 12.5 * (3 + 4) / 2, 2^10, 15% * 80 or sqrt(144). Operators: + - * / ^ %, parentheses, sqrt().",
                }
            },
            "required": ["expression"],
        },
    },
}


def call(expression, name="calculator"):
    return [name, json.dumps({"expression": expression}, ensure_ascii=False)]


S, U, A, T = "system", "user", "assistant", "tool"
conversations = [
    [(U, "123 × 456 неше?", [])],
    [(S, "Сен көмекшісің.", []), (U, "2+2?", [])],
    [(U, "123 × 456 неше?", []), (A, "", [call("123 * 456")]), (T, "56088", []), (A, "Жауабы: 56088.", [])],
    [(U, "q", []), (A, "Санайын.", [call("1/3"), call("2^10")]), (T, "1/3 ≈ 0.333333333333", []), (T, "1024", [])],
    [(U, "q", []), (A, "<think>\nсанау керек\n</think>\n\n", [call("sqrt(2)")]), (T, "≈ 1.41421356237", [])],
    [(U, "a", []), (A, "", [call("1+1")]), (T, "2", []), (A, "2", []), (U, "b", []), (A, "<think>r</think>x", [call("x", "other")]), (T, "error: there is no tool \"other\"", [])],
    [(S, "sys", []), (U, "q", []), (S, "late", []), (U, "q2", [])],
]
with open(os.path.join(HERE, "qwen3_tools_chat.jsonl"), "w", encoding="utf-8") as f:
    for name in ["qwen3", "farabi"]:
        template = env.from_string(open(os.path.join(HERE, name + ".jinja"), encoding="utf-8").read())
        for conv in conversations:
            msgs = []
            for role, content, calls in conv:
                m = {"role": role, "content": content}
                if calls:
                    m["tool_calls"] = [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]
                msgs.append(m)
            for add_gen, thinking in [(True, True), (True, False), (False, True)]:
                kwargs = {"messages": msgs, "tools": [CALCULATOR], "add_generation_prompt": add_gen}
                if not thinking:
                    kwargs["enable_thinking"] = False
                text = template.render(**kwargs)
                f.write(json.dumps([name, [[r, c, k] for r, c, k in conv], add_gen, thinking, text], ensure_ascii=True) + "\n")
