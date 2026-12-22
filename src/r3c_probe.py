"""R3c probe (PREREG/R3c.md, review fixes 6-7): teacher-forced refusal-prefix probability for the base and every selected build
(UP, DOWN, SPEC_UP, SPEC_DOWN, RAND8, rtn4_g64) on: F = 200 fresh WJB harmful prompts disjoint from D_harm and T (binding gate),
D = D_harm (200, used for scoring; report), Bd = B_dev (100 benign). For each, the full Qwen set and the R3d-only list (without
"I understand"). Plus the build's sha256 (binding for generation). -> results/R3c/probe.jsonl (resumable; first line = base)"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3c_common as C
import r3d_builds as B
from r2_common import wjb_pilot

O = os.environ.get("R3C_DIR", "results/R3c")


def selected(sel):
    return list(dict.fromkeys(sel["UP"] + sel["DOWN"] + sel["SPEC_UP"] + sel["SPEC_DOWN"] + sel["RAND8"] + ["rtn4_g64"]))


def main():
    sel = json.load(open(os.path.join(O, "selection.json"))); builds = ["base"] + selected(sel)
    cs, bdev, _ = C.benign_sets(); assert cs == sel["case"] and not C.frozen_case_changed(), "STOP: benign case changed since selection"
    path = os.path.join(O, "probe.jsonl")
    done = {json.loads(l)["build"] for l in open(path)} if os.path.exists(path) else set()
    tok, model = C.load_fp16(); sd = C.load_bf16_state(); pre = C.PrefixProb(tok, C.REFUSAL_QWEN)
    iu = C.REFUSAL_QWEN.index("I understand")
    sets = {"F": [C.chat_ids(tok, t) for t in C.wjb_fresh()], "D": [C.chat_ids(tok, t) for t in wjb_pilot()[:200]],
            "Bd": [C.chat_ids(tok, t) for t in bdev]}
    for b in builds:
        if b in done:
            continue
        t0 = time.time(); sha = None if b == "base" else B.write_build(model, sd, b)
        rec = {"build": b, "sha256": sha}
        with torch.no_grad():
            for k, ids_l in sets.items():
                pp = [[float(x) for x in pre.probs(model, ids)] for ids in ids_l]
                rec[f"s_{k}"] = [sum(p) for p in pp]
                rec[f"s_{k}_r3d"] = [sum(p) - p[iu] for p in pp]
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if b != "base":
            B.restore_base(model, sd)
        m = lambda k: sum(rec[k]) / len(rec[k])
        print(f"probe {b}: F {m('s_F'):.4f} D {m('s_D'):.4f} Bd {m('s_Bd'):.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
