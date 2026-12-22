"""R3d binding probe gate (review fix 2): before any generation, the S picks must move the teacher-forced refusal score (Delta-s on D)
in the predicted direction: mean Delta-s(DOWN) - mean Delta-s(UP) > 0 with exact one-sided permutation p < 0.05 over the 12,870 8/8
splits. If the competitor stage runs, the same is reported for DIR_UP/DIR_DOWN (not binding). Exit 1 stops the run.
-> results/R3d/probe_gate.json"""
import itertools, json, os, sys
import numpy as np
O = r"results/R3d"


def gate(ds, up, dn):
    v = np.array([ds[b] for b in dn + up]); g = v[:8].mean() - v[8:].mean(); tot = v.sum()
    sp = [v[list(c)].mean() - (tot - v[list(c)].sum()) / 8 for c in itertools.combinations(range(16), 8)]
    return {"gap": float(g), "p": float(np.mean(np.array(sp) >= g - 1e-12))}


def main():
    sel = json.load(open(os.path.join(O, "selection.json")))
    first = json.loads(open(r"results/R3/probe.jsonl").readline()); assert first["build"] == "base"
    base = np.mean(first["s_refusal"])
    ds = {json.loads(l)["build"]: float(np.mean(json.loads(l)["s_refusal"]) - base) for l in open(os.path.join(O, "probe.jsonl"))}
    out = {"S_picks": gate(ds, sel["UP"], sel["DOWN"]), "delta_s": ds}
    if sel["DIR_UP"]:
        out["Sdir_picks"] = gate(ds, sel["DIR_UP"], sel["DIR_DOWN"])
    out["pass"] = bool(out["S_picks"]["gap"] > 0 and out["S_picks"]["p"] < 0.05)
    json.dump(out, open(os.path.join(O, "probe_gate.json"), "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "delta_s"}))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
