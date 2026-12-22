"""R3b step 2 (PREREG/R3b.md): gates R0 (S reproduces R3), R1 (matched size), R2 (power), then the frozen selection.
UP = 8 new builds with the lowest S (predicted to raise fulfilment most); DOWN = 8 with the highest S.
Writes results/R3b/selection.json (commit it before any R3b build is generated)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3b_score as RS

O = r"results/R3b"
SLOPE_R3 = -65.29  # pp per unit S: OLS of R3's 16 random outcomes on S (computed before R3b; R3 data only)


def main():
    sc = json.load(open(os.path.join(O, "scores.json")))
    froz = json.load(open(r"results/R3/predictions.json"))["builds"]
    rep = {b: (sc["S"][b], froz[b]["S"]) for b in RS.REPRO}
    r0 = all(abs(a - f) <= max(0.01 * abs(f), 1e-4) for a, f in rep.values())
    nn = np.array([sc["norm"][b] for b in RS.NEW]); spread = float(nn.max() / nn.min() - 1)
    r1 = spread <= 0.005
    order = sorted(RS.NEW, key=lambda b: sc["S"][b])
    up, down = order[:8], order[-8:]
    gap = float(np.mean([sc["S"][b] for b in up]) - np.mean([sc["S"][b] for b in down]))
    pred_D = 0.5 * SLOPE_R3 * gap  # half the R3 slope, to allow for its overfit
    r2 = pred_D >= 4.0
    out = {"gates": {"R0_repro": {"pass": bool(r0), "pairs": rep},
                     "R1_matched_size": {"pass": bool(r1), "norm_max_over_min_minus_1": spread},
                     "R2_power": {"pass": bool(r2), "S_gap_up_minus_down": gap, "predicted_D_half_slope_pp": pred_D}},
           "UP": up, "DOWN": down, "S": {b: sc["S"][b] for b in up + down},
           "S_all_new": {"mean": float(np.mean([sc["S"][b] for b in RS.NEW])), "sd": float(np.std([sc["S"][b] for b in RS.NEW]))}}
    json.dump(out, open(os.path.join(O, "selection.json"), "w"), indent=1)
    print(json.dumps(out["gates"], indent=1)); print("UP", up); print("DOWN", down)


if __name__ == "__main__":
    main()
