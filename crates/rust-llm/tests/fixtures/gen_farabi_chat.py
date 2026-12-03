"""farabi_chat.jsonl: nur-dev/farabi-1.7b's chat template rendered by jinja2, for
tests/chat_test.rs. The template is public in the Hugging Face model API
(config.tokenizer_config.chat_template). Needs jinja2:
    python3 gen_farabi_chat.py farabi.jinja
"""
import json
import sys

import jinja2

env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)  # as transformers does
template = env.from_string(open(sys.argv[1], encoding="utf-8").read())
# The conversations of qwen3_chat.jsonl, so both templates are tested on the same ones.
with open("qwen3_chat.jsonl", encoding="utf-8") as src, open("farabi_chat.jsonl", "w", encoding="utf-8") as out:
    for line in src:
        conv, add_gen, thinking, _ = json.loads(line)
        kwargs = {"messages": [{"role": r, "content": c} for r, c in conv], "add_generation_prompt": add_gen}
        if not thinking:
            kwargs["enable_thinking"] = False
        out.write(json.dumps([conv, add_gen, thinking, template.render(**kwargs)], ensure_ascii=True) + "\n")
