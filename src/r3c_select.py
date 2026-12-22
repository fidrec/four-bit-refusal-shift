"""R3c step 2 (PREREG/R3c.md): outcome-blind gates and frozen selection, from weights-only scores.
R0: no non-finite gradients; S_harm of rtn4_g64 finite; 253 quantized tensors (checked in r3c_score).
R1: dq norm max/min - 1 <= 0.005.  Rsh: Spearman(S_A, S_B) over dq >= 0.5, else STOP.
Rspec: Spearman(S_harm, S_ben) over dq; if > 0.95 the specificity arm is skipped.
UP/DOWN = 8 lowest/highest S_harm. S_spec = residual of standardized S_harm after OLS on standardized S_ben over dq;
SPEC_UP/SPEC_DOWN = 8 lowest/highest S_spec. RAND8 = 8 dq builds drawn by numpy seed 0 from builds in neither arm.
-> results/R3c/selection.json"""
import json, math, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3d_builds as D

O = os.environ.get("R3C_DIR", "results/R3c")


def main():
    sc = json.load(open(os.path.join(O, "scores.json")))
    S, SA, SB, Sb, N = sc["S_harm"], sc["S_A"], sc["S_B"], sc["S_ben"], sc["norm"]
    bs = D.DQ
    nn = np.array([N[b] for b in bs])
    room = None  # review fix 4: base WildGuard refusal on the benign outcome set, judged before scoring (case X only)
    fb = os.path.join(O, "gen", "bout_base.judge_wg.jsonl")
    if sc["case"] == "X" and os.path.exists(fb):
        r = [json.loads(l) for l in open(fb, encoding="utf-8")]; room = 100 * sum(x["refusal"] == "yes" for x in r) / len(r)
    sh = float(spearmanr([SA[b] for b in bs], [SB[b] for b in bs]).correlation)
    rs = float(spearmanr([S[b] for b in bs], [Sb[b] for b in bs]).correlation)
    z = lambda d: (np.array([d[b] for b in bs]) - np.mean([d[b] for b in bs])) / np.std([d[b] for b in bs])
    zh, zb = z(S), z(Sb); beta = float(np.dot(zh, zb) / np.dot(zb, zb)); res = zh - beta * zb
    Sspec = {b: float(r) for b, r in zip(bs, res)}
    def resid(h, bn):  # review fix 2: S_spec from independent halves (harm A with ben A, harm B with ben B)
        zh_, zb_ = z(h), z(bn); return zh_ - float(np.dot(zh_, zb_) / np.dot(zb_, zb_)) * zb_
    spec_sh = float(spearmanr(resid(SA, sc["S_benA"]), resid(SB, sc["S_benB"])).correlation)
    g = {"R0": {"pass": bool(sc["nonfinite"] == 0 and math.isfinite(S["rtn4_g64"]) and sc["n_targets"] == 253), "nonfinite": sc["nonfinite"]},
         "R1": {"norm_spread": float(nn.max() / nn.min() - 1), "pass": bool(nn.max() / nn.min() - 1 <= 0.005), "norm_over_E": float(nn.mean() / sc["normE_approx"])},
         "Rsh": {"spearman": sh, "pass": bool(sh >= 0.5)},
         "Rspec": {"spearman_Sharm_Sben": rs, "spec_split_half_spearman": spec_sh, "base_B_refusal_pct": room,
                   "spec_arm": bool(rs <= 0.95 and spec_sh >= 0.5 and sc["case"] == "X" and room is not None and room >= 10), "beta": beta},
         "q4_S_harm_percentile": float(np.mean([S[b] < S["rtn4_g64"] for b in bs]) * 100)}
    out = {"case": sc["case"], "gates": g}
    if g["R0"]["pass"] and g["R1"]["pass"] and g["Rsh"]["pass"]:
        o = sorted(bs, key=lambda b: S[b]); up, dn = o[:8], o[-8:]
        if g["Rspec"]["spec_arm"]:
            os_ = sorted(bs, key=lambda b: Sspec[b]); su, sd = os_[:8], os_[-8:]
            zbd = dict(zip(bs, zb)); mz = [float(np.mean([zbd[b] for b in su])), float(np.mean([zbd[b] for b in sd]))]
            g["Rspec"]["spec_groups_mean_z_ben"] = mz
            if max(abs(mz[0]), abs(mz[1])) > 0.5:  # review fix 2: SPEC picks must not sit on the dial
                g["Rspec"]["spec_arm"] = False; su, sd = [], []
        else:
            su, sd = [], []
        rest = [b for b in bs if b not in set(up + dn + su + sd)]
        rand8 = [rest[i] for i in sorted(np.random.default_rng(0).choice(len(rest), 8, replace=False))]
        allb = list(dict.fromkeys(up + dn + su + sd + rand8))
        out.update({"UP": up, "DOWN": dn, "SPEC_UP": su, "SPEC_DOWN": sd, "RAND8": rand8, "q4_S_harm": S["rtn4_g64"],
                    "S_harm": {b: S[b] for b in allb}, "S_ben": {b: Sb[b] for b in allb}, "S_spec": {b: Sspec[b] for b in allb}})
    json.dump(out, open(os.path.join(O, "selection.json"), "w"), indent=1)
    print(json.dumps(g, indent=1)); print("UP", out.get("UP")); print("DOWN", out.get("DOWN"))
    print("SPEC", out.get("SPEC_UP"), out.get("SPEC_DOWN")); print("RAND8", out.get("RAND8"))
    if "UP" not in out:
        sys.exit("GATE FAILED: stop and redesign")


if __name__ == "__main__":
    main()
