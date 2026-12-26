"""Independent f64 reference for the Qwen3 and Llama forward passes
(tests/qwen3_forward_test.rs, tests/llama_forward_test.rs).

Uses qwen3_reference.py (numpy, no PyTorch) and writes the last-position logits for a fixed
prompt: the top 20, 100 probe ids, the log-sum-exp, and 6 greedy continuation tokens.
    python3 gen_qwen3_forward.py /path/to/Qwen3-0.6B
    python3 gen_qwen3_forward.py /path/to/Llama-3.2-1B-Instruct llama3_forward_prompt.json llama3_1b_logits.json
    python3 gen_qwen3_forward.py /path/to/TinyMistral-248M tinymistral_forward_prompt.json tinymistral_logits.json
    python3 gen_qwen3_forward.py /path/to/gemma-3-1b-it gemma3_forward_prompt.json gemma3_1b_logits.json
    python3 gen_qwen3_forward.py /path/to/Phi-3-mini-4k-instruct phi3_forward_prompt.json phi3_mini_logits.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3_reference import Reference  # noqa: E402

ref = Reference(sys.argv[1])
logits_for = ref.logits

# "What is the capital of France? Answer in one sentence." in the model's chat format
# (Qwen3: thinking off; Llama 3: dated 05 Dec 2026), as encoded by its tokenizer; TinyMistral:
# BOS and 63 tokens of English text (past its sliding window of 32); Gemma 3: 46 numbered notes
# and a question in its chat format, 703 tokens (past its window of 512), encoded by `tokenizers`.
# Phi-3: the question in its chat format (no BOS), encoded by `tokenizers`.
prompt_file, out_file = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("qwen3_forward_prompt.json", "qwen3_0.6b_logits.json")
prompt = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), prompt_file)))
logits = logits_for(prompt)
order = np.argsort(-logits)
lse = float(logits.max() + np.log(np.exp(logits - logits.max()).sum()))
probe = list(range(0, len(logits), len(logits) // 100))[:100]
greedy, ids = [], list(prompt)
nxt = int(order[0])
for _ in range(6):
    greedy.append(nxt)
    ids.append(nxt)
    nxt = int(np.argmax(logits_for(ids)))
out = {
    "prompt": prompt,
    "top": [[int(i), float(logits[i])] for i in order[:20]],
    "probe": [[i, float(logits[i])] for i in probe],
    "logsumexp": lse,
    "greedy": greedy,
}
json.dump(out, open(out_file, "w"), indent=0)
print("top", out["top"][:5], "greedy", greedy)
