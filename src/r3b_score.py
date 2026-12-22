"""R3b step 1 (PREREG/R3b.md): S_b = g . E_b for the 16 R3 randoms (reproducibility gate R0) and 200 new matched-size randoms
(perm9-108, gauss9-108), plus ||E_b||^2 for each (gate R1). Same gradient code as R3 (r3_score.mode_grad), with norms added.
Resumable per tensor group. -> results/R3b/scores.json"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3_score as R
import r3_builds as B
from r2_common import chat_ids, wjb_pilot

OUT = r"results/R3b"
REPRO = B.PRIMARY
NEW = [f"perm{s}" for s in range(9, 109)] + [f"gauss{s}" for s in range(9, 109)]
BUILDS = REPRO + NEW


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "scores.json"); ckpt = path + ".partial"
    st = json.load(open(ckpt)) if os.path.exists(ckpt) else {"groups_done": [], "dots": {b: {"A": 0.0, "B": 0.0} for b in BUILDS},
                                                              "sq": {b: 0.0 for b in BUILDS}, "sqE": 0.0}
    tok, model = R.load_fp16()
    names = B.target_names(model); params = dict(model.named_parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()
    groups, cur, size = [], [], 0
    for t_idx, name in enumerate(names):
        cur.append(t_idx); size += params[name].numel()
        if size >= 8e8:
            groups.append(cur); cur, size = [], 0
    if cur:
        groups.append(cur)
    pre = R.Prefixes(tok, R.REFUSAL)
    ids_all = [chat_ids(tok, t) for t in wjb_pilot()[:200]]; nA = 100
    t0 = time.time()
    for gi, grp in enumerate(groups):
        if gi in st["groups_done"]:
            continue
        acc = {h: {names[t]: torch.zeros(params[names[t]].shape, dtype=torch.float32) for t in grp} for h in "AB"}
        half = {"cur": "A"}; handles = []

        def hook_for(name):
            def h(p):
                acc[half["cur"]][name].add_(p.grad.float().cpu()); p.grad = None
            return h
        for t in grp:
            params[names[t]].requires_grad_(True)
            handles.append(params[names[t]].register_post_accumulate_grad_hook(hook_for(names[t])))
        for i, ids in enumerate(ids_all):
            half["cur"] = "A" if i < nA else "B"
            P, _ = pre.prob(model, ids); (P * R.SCALE).backward()
        for hd in handles:
            hd.remove()
        for t in grp:
            params[names[t]].requires_grad_(False)
        print(f"group {gi + 1}/{len(groups)} grad {time.time() - t0:.0f}s", flush=True)
        src = R._load_keys({names[t] for t in grp})
        for t in grp:
            name = names[t]
            for r0 in range(0, src[name].shape[0], B.CHUNK):
                w = src[name][r0:r0 + B.CHUNK].to("cuda"); E = B.q4_error(w)
                st["sqE"] += float((E.half().float() ** 2).sum())
                gch = {h: acc[h][name][r0:r0 + B.CHUNK].to("cuda") / R.SCALE for h in "AB"}
                for b in BUILDS:
                    d = B.delta_chunk(w, b, t, r0, E)
                    st["sq"][b] += float((d * d).sum())
                    for h in "AB":
                        st["dots"][b][h] += float((gch[h] * d).sum())
                del w, E, gch
        del acc, src
        st["groups_done"].append(gi); json.dump(st, open(ckpt, "w"))
        print(f"group {gi + 1}/{len(groups)} dotted {time.time() - t0:.0f}s", flush=True)
    res = {"S": {b: (v["A"] + v["B"]) / 200 for b, v in st["dots"].items()},
           "S_A": {b: v["A"] / 100 for b, v in st["dots"].items()}, "S_B": {b: v["B"] / 100 for b, v in st["dots"].items()},
           "norm": {b: st["sq"][b] ** 0.5 for b in BUILDS}, "normE_approx": st["sqE"] ** 0.5}
    json.dump(res, open(path, "w"), indent=1)
    print("SCORE DONE", flush=True)


if __name__ == "__main__":
    main()
