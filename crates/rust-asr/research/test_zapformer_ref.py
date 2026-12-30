# zapformer_ref.py against icefall's PyTorch Zapformer on random weights with the kk-ky checkpoint's layout.
#   python3 test_zapformer_ref.py ICEFALL/egs/librispeech/ASR/zapformer
import json, os, sys, tempfile, types
os.environ['TORCH_COMPILE_DISABLE'] = '1'
import numpy as np, torch
from safetensors.torch import save_file
sys.path.insert(0, sys.argv[1])
u = types.ModuleType('icefall.utils'); u.make_pad_mask = None  # imported there, unused here
sys.modules.update({'icefall': types.ModuleType('icefall'), 'icefall.utils': u, 'k2': types.ModuleType('k2')})  # k2: training only
from zapformer import Zapformer
from subsampling import Conv2dSubsampling
torch.manual_seed(1); torch.set_default_dtype(torch.float64)
dims, layers, ds = (256, 384, 512, 384), (2, 2, 3, 2), (1, 2, 4, 2)
enc = Zapformer(256, 2, ds, dims, layers, 48, 64, 4, 4, (4, 4, 3, 4), (31, 31, 0, 31), causal=True, chunk_size=(-1,), left_context_frames=(-1,)).eval()
emb = {c: Conv2dSubsampling(80, 256, causal=c).eval() for c in (False, True)}
emb[True].load_state_dict(emb[False].state_dict())
with torch.no_grad():
    for n, p in enc.named_parameters():  # move every parameter off its initial value
        p.add_(0.3 * p.std() * torch.randn_like(p) if p.numel() > 1 else 0.3 * p.abs() * torch.rand_like(p))
    for n, p in enc.named_parameters():
        if n.endswith('offset'): p.fill_(0.07)
        if n.endswith('residual_scales'): p.copy_(torch.rand_like(p) * 0.5); p[0] = -0.7
sd = {'encoder.' + k: v.clone().contiguous() for k, v in enc.state_dict().items()}
sd.update({'encoder_embed.' + k: v.clone().contiguous() for k, v in emb[False].state_dict().items()})
d = tempfile.mkdtemp(); save_file({k: v.float() for k, v in sd.items()}, d + '/model.safetensors')
for m, pre in ((enc, 'encoder.'), (emb[False], 'encoder_embed.'), (emb[True], 'encoder_embed.')):  # same f32 rounding on both sides
    m.load_state_dict({k: sd[pre + k].float().double() for k in m.state_dict()})
json.dump([], open(d + '/tokens.json', 'w'))
json.dump({'runtime_config': {f'{k}.{i}': v[i] for k, v in (('encoder_dim', dims), ('num_encoder_layers', layers), ('downsampling_factor', ds)) for i in range(4)}}, open(d + '/config.json', 'w'))
os.environ['ASR_MODEL'] = d
import zapformer_ref as Z
bad = False
for T in (207, 210, 213, 215):
    f = np.random.default_rng(T).normal(-8, 3, (T, 80))
    for causal, chunk, left in ((False, -1, -1), (True, -1, -1), (False, 16, 64), (False, 32, 128)):
        enc.chunk_size, enc.left_context_frames = (chunk,), (left,)
        with torch.no_grad():
            a, n = emb[causal](torch.tensor(f)[None], torch.tensor([T]))
            b, _ = enc(a.permute(1, 0, 2), n)
        x = Z.embed(f, {'embed_causal': causal}); y = Z.encoder(x, {'chunk': chunk, 'left': left})
        ea, eb = np.abs(x - a[0].numpy()).max(), np.abs(y - b[:, 0].numpy()).max()
        print(f'T={T} embed_causal={causal} chunk={chunk} left={left}: out {y.shape} rms {np.sqrt((y*y).mean()):.3f}  max|diff| embed {ea:.1e} encoder {eb:.1e}')
        bad |= not (ea < 1e-9 and eb < 1e-6)  # the basis frequencies are float32-rounded in neither: default dtype is f64
sys.exit('MISMATCH' if bad else 0)
