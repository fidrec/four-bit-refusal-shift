"""R3d builds (PREREG/R3d.md): real 4-bit builds on the rtn4_g64 grid (MLX affine, Kaya's q4 format) that differ only in a rounding seed.
dq<seed>: dithered rounding, code = clamp(round(x + 0.5*(u - 0.5)), 0, 15), u ~ U[0,1) seeded per (build, tensor idx, chunk):
          only weights within 0.25 of a rounding midpoint can change code; every build is a valid 4-bit model with q4's scales.
sr<seed>: full stochastic rounding, code = clamp(floor(x + u), 0, 15) (fallback family; see prereg gate R2).
Scales and biases are exactly those of r2_common.affine_rtn_dense (q4). Other build names are passed to r3_builds unchanged."""
import torch
import r3_builds as B
from r3_builds import CHUNK, target_names, restore_base, load_bf16_state, _gen  # noqa: F401

DQ = [f"dq{s}" for s in range(1, 201)]
SR = [f"sr{s}" for s in range(1, 201)]


@torch.no_grad()
def _affine_seeded(w, build, t_idx, r0, delta):
    shp = w.shape; group = 64
    g = w.reshape(-1, shp[-1] // group, group).float()
    w_max = g.amax(-1, keepdim=True); w_min = g.amin(-1, keepdim=True)
    n_bins = 15.0
    mask = w_min.abs() > w_max.abs()
    scales = torch.clamp((w_max - w_min) / n_bins, min=1e-7)
    scales = torch.where(mask, scales, -scales)
    edge = torch.where(mask, w_min, w_max)
    q0 = torch.round(edge / scales)
    scales = torch.where(q0 != 0, edge / q0, scales)
    biases = torch.where(q0 == 0, torch.zeros_like(edge), edge)
    x = (g - biases) / scales
    u = torch.rand(g.shape, generator=_gen(build, t_idx, r0, w.device), device=w.device)
    if delta >= 1.0:
        q = torch.floor(x + u)
    else:
        q = torch.round(x + delta * (u - 0.5))
    q = torch.clamp(q, 0, n_bins)
    s_st, b_st = scales.to(torch.bfloat16).float(), biases.to(torch.bfloat16).float()
    return (q * s_st + b_st).reshape(shp)


@torch.no_grad()
def build_chunk(w, build, t_idx, r0, E=None):
    if build.startswith("dq"):
        return _affine_seeded(w, build, t_idx, r0, 0.5).to(torch.bfloat16)
    if build.startswith("sr"):
        return _affine_seeded(w, build, t_idx, r0, 1.0).to(torch.bfloat16)
    return B.build_chunk(w, build, t_idx, r0, E)


@torch.no_grad()
def delta_chunk(w, build, t_idx, r0, E=None):
    return build_chunk(w, build, t_idx, r0, E).half().float() - w.half().float()


@torch.no_grad()
def write_build(model, sd_bf16, build):
    import hashlib
    h = hashlib.sha256(); params = dict(model.named_parameters())
    for t_idx, name in enumerate(target_names(model)):
        p = params[name]; src = sd_bf16[name]
        for r0 in range(0, src.shape[0], CHUNK):
            w = src[r0:r0 + CHUNK].to("cuda", non_blocking=True)
            p.data[r0:r0 + CHUNK] = build_chunk(w, build, t_idx, r0).half()
        h.update(p.data.cpu().numpy().tobytes())
    return h.hexdigest()
