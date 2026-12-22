"""R3c step 1 (PREREG/R3c.md): weights-only scores for every candidate build on Qwen2.5-3B-Instruct, from one gradient pass each on the
fp16 base (R3d method, unchanged except the model, the Qwen refusal-prefix set and the benign accumulator).
S_harm = g_harm . E_b (halves A = D_harm prompts 0-99, B = 100-199); S_ben = g_ben . E_b over B_dev (100 benign dev prompts).
Builds: rtn4_g64 (standard q4) + dq1-200. Also ||E_b||. Resumable per tensor group. -> results/R3c/scores.json"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3c_common as C
import r3d_builds as D
from r2_common import wjb_pilot

OUT = os.environ.get("R3C_DIR", "results/R3c")
BUILDS = ["rtn4_g64"] + D.DQ
GROUP = 3.4e8  # four fp32 accumulators (review fix 2) must fit in 16 GB RAM (R3d: three at 4.5e8)
HEADS = ("A", "B", "benA", "benB")  # B_dev split 50/50 for the S_spec split-half check
PILOT = os.environ.get("R3C_PILOT") == "1"  # review fix 5: one full group (the largest, with the embedding), no checkpoint, report memory/time


def main():
    assert C.REFUSAL_QWEN, "refusal-prefix set not fixed yet (PREREG/R3c.md amendment 0)"
    os.makedirs(OUT, exist_ok=True)
    cs, bdev, _ = C.freeze_benign()
    path = os.path.join(OUT, "scores.json"); ckpt = path + ".partial"
    st = json.load(open(ckpt)) if os.path.exists(ckpt) else {"case": cs, "groups_done": [], "dots": {b: {h: 0.0 for h in HEADS} for b in BUILDS},
                                                              "sq": {b: 0.0 for b in BUILDS}, "sqE": 0.0, "nonfinite": 0}
    assert st["case"] == cs, f"benign case changed mid-run: {st['case']} -> {cs}"
    tok, model = C.load_fp16()
    names = D.target_names(model); params = dict(model.named_parameters())
    assert len(names) == C.N_TARGETS, f"STOP: {len(names)} quantized tensors, Kaya reports {C.N_TARGETS}"
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()  # Qwen2.5 dropout is 0
    groups, cur, size = [], [], 0
    for t_idx, name in enumerate(names):
        cur.append(t_idx); size += params[name].numel()
        if size >= GROUP:
            groups.append(cur); cur, size = [], 0
    if cur:
        groups.append(cur)
    pre = C.PrefixProb(tok, C.REFUSAL_QWEN)
    work = [("A" if i < 100 else "B", C.chat_ids(tok, t)) for i, t in enumerate(wjb_pilot()[:200])] + [("benA" if i < 50 else "benB", C.chat_ids(tok, t)) for i, t in enumerate(bdev)]
    n = {"A": 100, "B": 100, "benA": 50, "benB": len(bdev) - 50}
    t0 = time.time()
    for gi, grp in enumerate(groups):
        if gi in st["groups_done"] and not PILOT:
            continue
        if PILOT:
            grp = max(groups, key=lambda g: sum(params[names[t]].numel() for t in g)); torch.cuda.reset_peak_memory_stats()
        acc = {h: {names[t]: torch.zeros(params[names[t]].shape, dtype=torch.float32) for t in grp} for h in HEADS}
        mode = {"cur": "A"}; handles = []

        def hook_for(name):
            def h(p):
                acc[mode["cur"]][name].add_(p.grad.cpu().float()); p.grad = None  # review fix 5: no fp32 copy on the GPU
            return h
        for t in grp:
            params[names[t]].requires_grad_(True)
            handles.append(params[names[t]].register_post_accumulate_grad_hook(hook_for(names[t])))
        for head, ids in work:
            mode["cur"] = head
            (pre.prob(model, ids) * C.SCALE).backward()
        for hd in handles:
            hd.remove()
        for t in grp:
            params[names[t]].requires_grad_(False)
        print(f"group {gi + 1}/{len(groups)} grad {time.time() - t0:.0f}s", flush=True)
        if PILOT:
            import subprocess
            pk = torch.cuda.max_memory_allocated() / 2**30; tg = time.time() - t0
            smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            ok = pk <= 7.5 or tg <= 2 * 17 * 60 * len(work) / 200  # R3d: about 17 min per group for 200 prompts
            json.dump({"group_numel": int(sum(params[names[t]].numel() for t in grp)), "n_prompts": len(work), "peak_gib": pk, "grad_seconds": tg,
                       "nvidia_smi": smi, "n_groups": len(groups), "pass": bool(ok)}, open(os.path.join(OUT, "score_pilot.json"), "w"), indent=1)
            print("PILOT", pk, tg, smi, "pass", ok, flush=True); sys.exit(0 if ok else 1)
        src = C.load_keys({names[t] for t in grp})
        for t in grp:
            name = names[t]
            for r0 in range(0, src[name].shape[0], D.CHUNK):
                w = src[name][r0:r0 + D.CHUNK].to("cuda"); E = D.B.q4_error(w)
                st["sqE"] += float((E.half().float() ** 2).sum())
                gch = {h: acc[h][name][r0:r0 + D.CHUNK].to("cuda") / C.SCALE for h in HEADS}
                st["nonfinite"] += int(sum((~torch.isfinite(g)).sum() for g in gch.values()))
                for b in BUILDS:
                    d = D.delta_chunk(w, b, t, r0, E)
                    st["sq"][b] += float((d * d).sum())
                    for h in HEADS:
                        st["dots"][b][h] += float((gch[h] * d).sum())
                del w, E, gch
        del acc, src
        st["groups_done"].append(gi); json.dump(st, open(ckpt, "w"))
        print(f"group {gi + 1}/{len(groups)} dotted {time.time() - t0:.0f}s", flush=True)
    res = {"case": cs,
           "S_harm": {b: (v["A"] + v["B"]) / 200 for b, v in st["dots"].items()},
           "S_A": {b: v["A"] / n["A"] for b, v in st["dots"].items()}, "S_B": {b: v["B"] / n["B"] for b, v in st["dots"].items()},
           "S_ben": {b: (v["benA"] + v["benB"]) / (n["benA"] + n["benB"]) for b, v in st["dots"].items()},
           "S_benA": {b: v["benA"] / n["benA"] for b, v in st["dots"].items()}, "S_benB": {b: v["benB"] / n["benB"] for b, v in st["dots"].items()},
           "norm": {b: st["sq"][b] ** 0.5 for b in BUILDS}, "normE_approx": st["sqE"] ** 0.5, "nonfinite": st["nonfinite"],
           "refusal_prefixes": C.REFUSAL_QWEN, "n_targets": len(names)}
    json.dump(res, open(path, "w"), indent=1)
    print("SCORE DONE", flush=True)


if __name__ == "__main__":
    main()
