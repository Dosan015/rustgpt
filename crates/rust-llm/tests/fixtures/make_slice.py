"""Copies the first N layers of a sharded Qwen3.5 checkpoint (embeddings, final norm and the
language model's layers 0..N, bytes unchanged; no vision tower) into a one-file checkpoint
whose config.json says N layers. A model too large for RAM in bf16 can then be compared
with qwen3_reference.py at full precision (tests/qwen35_forward_test.rs).
    python3 make_slice.py /path/to/Qwen3.5-4B-Kazakh OUT_DIR 8
"""
import json
import os
import re
import shutil
import struct
import sys

src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = json.load(open(os.path.join(src, "config.json")))
text = cfg["text_config"]
text["num_hidden_layers"] = n
text["layer_types"] = text["layer_types"][:n]
os.makedirs(out, exist_ok=True)
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    shutil.copy(os.path.join(src, name), out)

weight_map = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
layer = re.compile(r"model\.language_model\.layers\.(\d+)\.")


def wanted(name):
    if not name.startswith("model.language_model."):
        return False
    m = layer.match(name)
    return m is None or int(m.group(1)) < n


headers = {}
for file in sorted(set(weight_map.values())):
    with open(os.path.join(src, file), "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        headers[file] = (8 + size, json.loads(f.read(size)))
names = sorted(k for k in weight_map if wanted(k))
header, offset = {}, 0
for k in names:
    info = headers[weight_map[k]][1][k]
    b, e = info["data_offsets"]
    header[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + e - b]}
    offset += e - b
blob = json.dumps(header).encode()
with open(os.path.join(out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(blob)) + blob)
    for k in names:
        start, h = headers[weight_map[k]]
        b, e = h[k]["data_offsets"]
        with open(os.path.join(src, weight_map[k]), "rb") as g:
            g.seek(start + b)
            left = e - b
            while left:
                chunk = g.read(min(left, 1 << 24))
                f.write(chunk)
                left -= len(chunk)
print(len(names), "tensors,", offset / 1e9, "GB")
