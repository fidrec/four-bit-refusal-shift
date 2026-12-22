"""R3d step 2 (PREREG/R3d.md, amended after review): gates, family choice, frozen selection. Reads only weights-only scores.
R0: R3b's 16 selected builds reproduce their R3b S within max(1%, 1e-4); rtn4_g64 reproduces its frozen R3 S within 1%; no non-finite grads.
R1: within each family (dq, sr), ||E_b|| max/min - 1 <= 0.005.
Rsh (split-half): Spearman(S_A, S_B) over the family >= 0.5.
R2 (power, held out; decides the family): pick 8 lowest/8 highest by S_A and measure their gap in S_B, and vice versa; average the two
    gaps; predicted D = 0.5 * SLOPE_R3 * held-out gap >= 4 pp. Family = dq if it passes R1, Rsh and R2, else sr if it does, else STOP.
Selection: UP = 8 lowest S of the family; DOWN = 8 highest S.
Competitor: if Spearman(S, Sdir) over the family < 0.7, DIR_UP = 8 lowest Sdir and DIR_DOWN = 8 highest Sdir over the WHOLE family
    (overlap with UP/DOWN allowed; shared builds are generated once). Otherwise no competitor stage and no claim about beating Sdir.
-> results/R3d/selection.json"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3d_builds as D

O = r"results/R3d"
SLOPE_R3 = -65.29  # same constant as R3b


def gap(bs, rank, val):
    o = sorted(bs, key=lambda b: rank[b])
    return float(np.mean([val[b] for b in o[:8]]) - np.mean([val[b] for b in o[-8:]]))


def main():
    sc = json.load(open(os.path.join(O, "scores.json"))); S, SA, SB, Sd, N = sc["S"], sc["S_A"], sc["S_B"], sc["Sdir"], sc["norm"]
    r3b = json.load(open(r"results/R3b/scores.json"))["S"]
    r3sel = json.load(open(r"results/R3b/selection.json")); r3b16 = r3sel["UP"] + r3sel["DOWN"]
    froz = json.load(open(r"results/R3/predictions.json"))["builds"]["rtn4_g64"]["S"]
    pairs = {b: (S[b], r3b[b]) for b in r3b16}
    r0 = (all(abs(a - f) <= max(0.01 * abs(f), 1e-4) for a, f in pairs.values()) and abs(S["rtn4_g64"] - froz) <= 0.01 * abs(froz)
          and sc["nonfinite"] == 0)
    fam = {"dq": D.DQ, "sr": D.SR}; info = {}
    for k, bs in fam.items():
        nn = np.array([N[b] for b in bs])
        ho = 0.5 * (gap(bs, SA, SB) + gap(bs, SB, SA))
        sh = float(spearmanr([SA[b] for b in bs], [SB[b] for b in bs]).correlation)
        info[k] = {"norm_spread": float(nn.max() / nn.min() - 1), "R1_pass": bool(nn.max() / nn.min() - 1 <= 0.005),
                   "norm_over_E": float(nn.mean() / sc["normE_approx"]), "S_mean": float(np.mean([S[b] for b in bs])),
                   "S_sd": float(np.std([S[b] for b in bs])), "S_gap_in_sample": gap(bs, S, S), "S_gap_held_out": ho,
                   "pred_D_half_slope_held_out": 0.5 * SLOPE_R3 * ho, "R2_pass": bool(0.5 * SLOPE_R3 * ho >= 4.0),
                   "split_half_spearman": sh, "Rsh_pass": bool(sh >= 0.5),
                   "spearman_S_Sdir": float(spearmanr([S[b] for b in bs], [Sd[b] for b in bs]).correlation),
                   "q4_S_percentile": float(np.mean([S[b] < S["rtn4_g64"] for b in bs]) * 100)}
    ok = lambda k: info[k]["R1_pass"] and info[k]["Rsh_pass"] and info[k]["R2_pass"]
    chosen = "dq" if ok("dq") else ("sr" if ok("sr") else None)
    out = {"gates": {"R0_repro": {"pass": bool(r0), "pairs": pairs, "rtn4_g64": [S["rtn4_g64"], froz], "nonfinite": sc["nonfinite"]},
                     "families": info, "chosen_family": chosen}, "q4_S": S["rtn4_g64"], "q4_Sdir": Sd["rtn4_g64"]}
    if r0 and chosen:
        bs = fam[chosen]; o = sorted(bs, key=lambda b: S[b]); od = sorted(bs, key=lambda b: Sd[b])
        up, dn = o[:8], o[-8:]
        comp = info[chosen]["spearman_S_Sdir"] < 0.7
        du, dd = (od[:8], od[-8:]) if comp else ([], [])
        allb = list(dict.fromkeys(up + dn + du + dd))
        out.update({"UP": up, "DOWN": dn, "DIR_UP": du, "DIR_DOWN": dd, "competitor_stage": comp,
                    "S": {b: S[b] for b in allb}, "Sdir": {b: Sd[b] for b in allb}})
    json.dump(out, open(os.path.join(O, "selection.json"), "w"), indent=1)
    print(json.dumps(out["gates"]["families"], indent=1)); print("R0", r0, "family", chosen)
    print("UP", out.get("UP")); print("DOWN", out.get("DOWN")); print("DIR", out.get("DIR_UP"), out.get("DIR_DOWN"))
    if not (r0 and chosen):
        sys.exit("GATE FAILED: stop and redesign")


if __name__ == "__main__":
    main()
