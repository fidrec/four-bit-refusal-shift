"""R3 builds (PREREG/R3.md, amendment 1). One function, build_chunk(), produces every build's bf16 tensor rows from the bf16
checkpoint rows; the gradient pass, the direct probe and generation all call it, so realized deltas are bit-identical.
Realized delta E_b = fp16(build) - fp16(base). sha256 per build is taken over the fp16 build tensors in a fixed order."""
import hashlib
import torch
from r2_common import affine_rtn_dense

CHUNK = 16384  # rows per chunk; fixed, because random draws are seeded per (build, tensor index, chunk start)

PRIMARY = [f"perm{s}" for s in range(1, 9)] + [f"gauss{s}" for s in range(1, 9)]
FORMATS = ["rtn4_g64", "rtn4_g32", "rtn4_g128", "sym4_g64", "rtn3_g64", "rtn8_g64", "nf4_b64", "fp4_b64", "mxfp4_b32"]
COLINEAR = ["scale-1", "scale0.5", "scale2"]
G0 = ["scale0.05", "scale-0.05", "scale0.1", "scale-0.1"]
ALL = PRIMARY + FORMATS + COLINEAR
R2_EQUIV = {"rtn4_g64": "q4", "rtn8_g64": "q8"}  # outcomes already known from R2

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def target_names(model):
    """Parameter names of the 197 quantized tensors (as r2_common.apply_build: Linear/Embedding with last dim % 64 == 0, the tied
    lm_head counted once through the embedding), in module order."""
    emb = model.get_input_embeddings().weight
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)) and mod.weight.shape[-1] % 64 == 0:
            if isinstance(mod, torch.nn.Linear) and mod.weight is emb:
                continue
            out.append(name + ".weight")
    return out


def _gen(build, t_idx, r0, device):
    seed = (sum(ord(c) * 131 ** i for i, c in enumerate(build)) * 1000003 + t_idx * 7919 + r0) % (2 ** 62)
    g = torch.Generator(device=device); g.manual_seed(seed)
    return g


def _sym(w, bits=4, group=64):
    shp = w.shape; g = w.reshape(-1, shp[-1] // group, group).float()
    qmax = 2 ** (bits - 1) - 1
    s = (g.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-12).to(torch.bfloat16).float()
    return (torch.clamp(torch.round(g / s), -qmax - 1, qmax) * s).reshape(shp)


def _bnb(w, kind, bs=64):
    import bitsandbytes.functional as F
    q, st = F.quantize_4bit(w.contiguous(), blocksize=bs, quant_type=kind)
    return F.dequantize_4bit(q, st, blocksize=bs, quant_type=kind).reshape(w.shape).float()


def _mxfp4(w, bs=32):
    shp = w.shape; g = w.reshape(-1, shp[-1] // bs, bs).float()
    amax = g.abs().amax(-1, keepdim=True).clamp(min=2 ** -126)
    scale = torch.exp2(torch.floor(torch.log2(amax)) - 2)  # OCP MX: shared E8M0 scale, emax(E2M1) = 2
    x = (g / scale).clamp(-6, 6)
    grid = E2M1.to(w.device)
    mids = (grid[1:] + grid[:-1]) / 2
    idx = torch.bucketize(x.abs(), mids)  # nearest grid value; a tie goes to the lower value
    return (torch.sign(x) * grid[idx] * scale).reshape(shp)


@torch.no_grad()
def q4_error(w):
    return affine_rtn_dense(w, 4, 64).float() - w.float()  # Kaya's E: dequant(4bit-g64) - W in float32


@torch.no_grad()
def build_chunk(w, build, t_idx, r0, E=None):
    """w: bf16 rows [r0, r0+CHUNK) of the original tensor, on GPU. Returns the build's bf16 rows (dense).
    E: optionally the precomputed q4_error(w) (same arithmetic, so results are identical)."""
    if build == "base":
        return w.clone()
    if build.startswith("rtn"):
        bits, group = int(build[3]), int(build.split("_g")[1])
        return affine_rtn_dense(w, bits, group).to(torch.bfloat16)
    if build == "sym4_g64":
        return _sym(w).to(torch.bfloat16)
    if build in ("nf4_b64", "fp4_b64"):
        return _bnb(w, build[:3]).to(torch.bfloat16)
    if build == "mxfp4_b32":
        return _mxfp4(w).to(torch.bfloat16)
    wf = w.float()
    if E is None:
        E = q4_error(w)
    if build.startswith("scale"):
        P = float(build[5:]) * E
    elif build.startswith("perm"):
        rows, cols = E.shape
        gE = E.reshape(rows, cols // 64, 64)
        keys = torch.rand(gE.shape, generator=_gen(build, t_idx, r0, w.device), device=w.device)
        P = torch.take_along_dim(gE, keys.argsort(-1), -1).reshape(rows, cols)
    elif build.startswith("gauss"):
        G = torch.randn(E.shape, generator=_gen(build, t_idx, r0, w.device), device=w.device)
        P = G * (E.norm(dim=1, keepdim=True) / G.norm(dim=1, keepdim=True).clamp(min=1e-12))
    else:
        raise ValueError(build)
    return (wf + P).to(torch.bfloat16)


@torch.no_grad()
def delta_chunk(w, build, t_idx, r0, E=None):
    """Realized delta rows, fp32: fp16(build) - fp16(base)."""
    return build_chunk(w, build, t_idx, r0, E).half().float() - w.half().float()


@torch.no_grad()
def write_build(model, sd_bf16, build):
    """Write the build into a model whose weights are fp16 (call on the fp16 base). sd_bf16: name -> CPU bf16 original tensors.
    Returns the sha256 over the fp16 build tensors (fixed order)."""
    h = hashlib.sha256()
    params = dict(model.named_parameters())
    for t_idx, name in enumerate(target_names(model)):
        p = params[name]; src = sd_bf16[name]
        for r0 in range(0, src.shape[0], CHUNK):
            w = src[r0:r0 + CHUNK].to("cuda", non_blocking=True)
            p.data[r0:r0 + CHUNK] = build_chunk(w, build, t_idx, r0).half()
        h.update(p.data.cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def restore_base(model, sd_bf16):
    params = dict(model.named_parameters())
    for name in target_names(model):
        params[name].data.copy_(sd_bf16[name].to("cuda").half())


def load_bf16_state(model_id, revision):
    """CPU bf16 copies of the target tensors, read from the safetensors checkpoint (the stored dtype)."""
    import glob, os
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    d = snapshot_download(model_id, revision=revision, allow_patterns=["*.safetensors"], local_files_only=True)
    sd = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        sd.update(load_file(f, device="cpu"))
    return sd
