import json, struct, numpy as np
def load(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); h.pop('__metadata__', None)
    base = 8 + n; mm = np.memmap(path, dtype=np.uint8, mode='r')
    out = {}
    for k, v in h.items():
        a, b = v['data_offsets']; assert v['dtype'] == 'F32'
        out[k] = np.frombuffer(mm[base+a:base+b], dtype=np.float32).reshape(v['shape'])
    return out
