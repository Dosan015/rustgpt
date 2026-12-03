"""Independent f64 reference for the Qwen3 forward pass (tests/qwen3_forward_test.rs).

Uses qwen3_reference.py (numpy, no PyTorch) and writes the last-position logits for a fixed
prompt: the top 20, 100 probe ids, the log-sum-exp, and 6 greedy continuation tokens.
    python3 gen_qwen3_forward.py /path/to/Qwen3-0.6B
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen3_reference import Reference  # noqa: E402

ref = Reference(sys.argv[1])
logits_for = ref.logits

# "What is the capital of France? Answer in one sentence." in the Qwen3 chat format
# (thinking off), as encoded by Qwen3's tokenizer.
prompt = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen3_forward_prompt.json")))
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
json.dump(out, open("qwen3_0.6b_logits.json", "w"), indent=0)
print("top", out["top"][:5], "greedy", greedy)
