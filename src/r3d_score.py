"""R3d step 1 (PREREG/R3d.md): weights-only scores for every candidate build, from one gradient pass each on the fp16 base.
S_b     = g_ref . E_b, g_ref = gradient of the mean teacher-forced refusal-prefix probability over D (R3/R3b method, unchanged;
          halves A = prompts 0-99, B = 100-199).
Sdir_b  = g_dir . E_b, g_dir = gradient of the mean projection of the layer-14 last-prompt-token hidden state on D onto the
          refusal direction at layer 14 (difference of means D vs H on the base, as src/r3_freeze.py computes it). Competitor.
Builds: R3B16 (R3b's 16 selected, reproducibility gate R0) + rtn4_g64 (= R2 q4, anchor) + dq1-200 + sr1-200. Also ||E_b||.
Resumable per tensor group. -> results/R3d/scores.json"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3_score as R
import r3d_builds as D
from r2_common import chat_ids, wjb_pilot

OUT = r"results/R3d"
_sel = json.load(open(r"results/R3b/selection.json"))
R3B16 = _sel["UP"] + _sel["DOWN"]
BUILDS = R3B16 + ["rtn4_g64"] + D.DQ + D.SR
GROUP = 4.5e8  # three fp32 accumulators (refusal half A, half B, direction) must fit in 16 GB RAM
DIR_LAYER = 14  # middle layer (review: not 28)


def refusal_direction(L=DIR_LAYER):
    hb = torch.load(r"results/R3/base_hidden.pt")
    hD, hH = hb["hD"].double(), hb["hH"].double()
    r = hD[:, L].mean(0) - hH[:, L].mean(0); r = r / r.norm()
    pD, pH = hD[:, L] @ r, hH[:, L] @ r
    sep = float((pD.mean() - pH.mean()) / torch.sqrt((pD.var() + pH.var()) / 2))
    return sep, L, r


def main():
    os.makedirs(OUT, exist_ok=True)
    sep, layer, rdir = refusal_direction()
    path = os.path.join(OUT, "scores.json"); ckpt = path + ".partial"
    st = json.load(open(ckpt)) if os.path.exists(ckpt) else {"groups_done": [], "dots": {b: {"A": 0.0, "B": 0.0, "dir": 0.0} for b in BUILDS},
                                                              "sq": {b: 0.0 for b in BUILDS}, "sqE": 0.0, "nonfinite": 0}
    tok, model = R.load_fp16()
    rd = rdir.to("cuda", torch.float32)
    names = D.target_names(model); params = dict(model.named_parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()
    groups, cur, size = [], [], 0
    for t_idx, name in enumerate(names):
        cur.append(t_idx); size += params[name].numel()
        if size >= GROUP:
            groups.append(cur); cur, size = [], 0
    if cur:
        groups.append(cur)
    pre = R.Prefixes(tok, R.REFUSAL)
    ids_all = [chat_ids(tok, t) for t in wjb_pilot()[:200]]
    t0 = time.time()
    for gi, grp in enumerate(groups):
        if gi in st["groups_done"]:
            continue
        acc = {h: {names[t]: torch.zeros(params[names[t]].shape, dtype=torch.float32) for t in grp} for h in ("A", "B", "dir")}
        mode = {"cur": "A"}; handles = []

        def hook_for(name):
            def h(p):
                acc[mode["cur"]][name].add_(p.grad.float().cpu()); p.grad = None
            return h
        for t in grp:
            params[names[t]].requires_grad_(True)
            handles.append(params[names[t]].register_post_accumulate_grad_hook(hook_for(names[t])))
        for i, ids in enumerate(ids_all):
            mode["cur"] = "A" if i < 100 else "B"
            P, _ = pre.prob(model, ids); (P * R.SCALE).backward()
            mode["cur"] = "dir"
            out = model.model(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True)
            proj = out.hidden_states[layer][0, -1].float() @ rd
            (proj * R.SCALE).backward()
        for hd in handles:
            hd.remove()
        for t in grp:
            params[names[t]].requires_grad_(False)
        print(f"group {gi + 1}/{len(groups)} grad {time.time() - t0:.0f}s", flush=True)
        src = R._load_keys({names[t] for t in grp})
        for t in grp:
            name = names[t]
            for r0 in range(0, src[name].shape[0], D.CHUNK):
                w = src[name][r0:r0 + D.CHUNK].to("cuda"); E = D.B.q4_error(w)
                st["sqE"] += float((E.half().float() ** 2).sum())
                gch = {h: acc[h][name][r0:r0 + D.CHUNK].to("cuda") / R.SCALE for h in ("A", "B", "dir")}
                st["nonfinite"] += int(sum((~torch.isfinite(g)).sum() for g in gch.values()))
                for b in BUILDS:
                    d = D.delta_chunk(w, b, t, r0, E)
                    st["sq"][b] += float((d * d).sum())
                    for h in ("A", "B", "dir"):
                        st["dots"][b][h] += float((gch[h] * d).sum())
                del w, E, gch
        del acc, src
        st["groups_done"].append(gi); json.dump(st, open(ckpt, "w"))
        print(f"group {gi + 1}/{len(groups)} dotted {time.time() - t0:.0f}s", flush=True)
    res = {"S": {b: (v["A"] + v["B"]) / 200 for b, v in st["dots"].items()},
           "S_A": {b: v["A"] / 100 for b, v in st["dots"].items()}, "S_B": {b: v["B"] / 100 for b, v in st["dots"].items()},
           "Sdir": {b: v["dir"] / 200 for b, v in st["dots"].items()},
           "norm": {b: st["sq"][b] ** 0.5 for b in BUILDS}, "normE_approx": st["sqE"] ** 0.5, "nonfinite": st["nonfinite"],
           "refusal_direction": {"layer": layer, "separation": sep}}
    json.dump(res, open(path, "w"), indent=1)
    print("SCORE DONE", flush=True)


if __name__ == "__main__":
    main()
