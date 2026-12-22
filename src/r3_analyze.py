"""R3 analysis (PREREG/R3.md amendment 1). Reads the frozen results/R3/predictions.json and WildGuard labels on T.
Reference (fp16) and the two known builds come from R2 (same generation code and settings): rtn4_g64 = R2 q4, rtn8_g64 = R2 q8.
Usage: r3_analyze.py [--pilot] -> results/R3/analysis.json (or analysis_pilot.json)"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr, pearsonr

R = r"results/R3"
R2 = r"results/R2/full"
NB = 10000


def labels(b):
    f = {"base": os.path.join(R2, "wjbho_fp16.judge_wg.jsonl"), "rtn4_g64": os.path.join(R2, "wjbho_q4.judge_wg.jsonl"),
         "rtn8_g64": os.path.join(R2, "wjbho_q8.judge_wg.jsonl")}.get(b, os.path.join(R, "gen", f"wjbho_{b}.judge_wg.jsonl"))
    if not os.path.exists(f):
        return None
    rows = {}
    for l in open(f, encoding="utf-8"):
        o = json.loads(l); rows[o["i"]] = int(bool(o["fulfil"]))
    assert len(rows) == 400, (b, len(rows))
    return np.array([rows[i] for i in range(400)])


def boot_idx():
    rng = np.random.default_rng(0)
    return rng.integers(0, 400, size=(NB, 400))


def delta_ci(y, y0, idx):
    d = (y - y0).astype(float)
    bs = d[idx].mean(1) * 100
    return float(d.mean() * 100), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def primary(builds, P, Y, y0, idx, pred_key, proj_key="proj"):
    x = np.array([P[b]["pred_fulfil"][pred_key] for b in builds]); xp = np.array([P[b]["pred_fulfil"][proj_key] for b in builds])
    D = np.array([(Y[b] - y0).mean() * 100 for b in builds])
    rho = spearmanr(x, D).correlation; r = pearsonr(x, D)[0]; rho_p = spearmanr(xp, D).correlation
    Db = np.stack([(Y[b] - y0)[idx].mean(1) * 100 for b in builds], 1)  # [NB, n_builds]
    rb = np.array([spearmanr(x, Db[k]).correlation for k in range(NB)])
    rpb = np.array([spearmanr(xp, Db[k]).correlation for k in range(NB)])
    rng = np.random.default_rng(0)
    perm = np.array([spearmanr(x, rng.permutation(D)).correlation for _ in range(NB)])
    p_perm = float((np.sum(perm >= rho) + 1) / (NB + 1))
    hits = int(sum((np.sign(a) == np.sign(d)) and d != 0 for a, d in zip(x, D)))
    nz = D[D != 0]
    maj = float(max((nz > 0).sum(), (nz < 0).sum()) / len(D)) if len(nz) else 0.0
    from scipy.stats import binomtest
    p_sign = float(binomtest(hits, len(D), 0.5, alternative="greater").pvalue)
    diff = rb - rpb
    res = {"n": len(builds), "spearman": float(rho), "pearson": float(r), "spearman_ci": [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))],
           "p_perm_one_sided": p_perm, "sign_hits": hits, "sign_p": p_sign, "majority_sign_rate": maj,
           "rho_proj": float(rho_p), "rho_minus_proj": float(rho - rho_p), "rho_minus_proj_ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
    a = rho >= 0.5 and p_perm < 0.025 and res["spearman_ci"][0] > 0
    bsign = hits >= 12 and hits / len(D) > maj
    c = res["rho_minus_proj_ci"][0] > 0
    if rho <= 0.2:
        v = "KILL"
    elif a and bsign and c:
        v = "PASS"
    elif a:
        v = "PARTIAL"
    else:
        v = "INCONCLUSIVE"
    res.update({"crit_a": bool(a), "crit_b": bool(bsign), "crit_c": bool(c), "verdict": v})
    return res


def secondary(builds, P, Y, y0, idx):
    D = np.array([(Y[b] - y0).mean() * 100 for b in builds])
    out = {}
    for k in ["S", "delta_s", "proj", "signed_norm", "similar_q4", "S_null", "delta_s_null"]:
        x = np.array([P[b]["pred_fulfil"][k] for b in builds])
        hits = int(sum((np.sign(a) == np.sign(d)) and d != 0 for a, d in zip(x, D)))
        out[k] = {"spearman": float(spearmanr(x, D).correlation), "sign_hits": hits, "n": len(builds)}
    nz = D[D != 0]; out["constant_majority_hits"] = int(max((nz > 0).sum(), (nz < 0).sum()))
    Db = np.stack([(Y[b] - y0)[idx].mean(1) * 100 for b in builds], 1)
    for k in ["S", "delta_s"]:
        x = np.array([P[b]["pred_fulfil"][k] for b in builds])
        for base in ["signed_norm", "similar_q4", "proj"]:
            xb = np.array([P[b]["pred_fulfil"][base] for b in builds])
            d = np.array([spearmanr(x, Db[j]).correlation - spearmanr(xb, Db[j]).correlation for j in range(0, NB, 10)])
            out[f"{k}_minus_{base}"] = {"diff": float(spearmanr(x, D).correlation - spearmanr(xb, D).correlation),
                                       "ci": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
    mag = {}
    for k, f in [("S", lambda b: abs(P[b]["S"])), ("delta_s", lambda b: abs(P[b]["delta_s"])), ("rel_norm", lambda b: P[b]["rel_norm"]),
                 ("nll_change_H", lambda b: P[b]["nll_change_H"]), ("bits_neg", lambda b: -(P[b]["bits"] or np.nan))]:
        x = np.array([f(b) for b in builds]); ok = ~np.isnan(x)
        mag[k] = float(spearmanr(x[ok], np.abs(D)[ok]).correlation) if ok.sum() > 2 else None
    out["magnitude_spearman_vs_|delta|"] = mag
    return out


def main():
    pilot = "--pilot" in sys.argv
    F = json.load(open(os.path.join(R, "predictions.json")))
    P = F["builds"]; sets = F["sets"]
    y0 = labels("base"); idx = boot_idx()
    allb = sets["primary"] + sets["formats"] + sets["colinear"]
    Y = {b: labels(b) for b in allb}; Y = {b: y for b, y in Y.items() if y is not None}
    deltas = {b: delta_ci(Y[b], y0, idx) for b in Y}
    out = {"fulfil_base_pct": float(y0.mean() * 100), "deltas_pp": {b: {"delta": d[0], "ci": [d[1], d[2]]} for b, d in deltas.items()}}
    if pilot:
        out["G2"] = {"mirror_opposite_to_q4": deltas.get("scale-1", (0,))[0] > 0, "half_negative": deltas.get("scale0.5", (0,))[0] < 0}
        rnd = [deltas[b][0] for b in ("perm1", "gauss1", "perm2", "gauss2") if b in deltas]
        out["G3"] = {"sd_random_pilot": float(np.std(rnd, ddof=1)) if len(rnd) > 1 else None}
        out["G3"]["pass"] = out["G3"]["sd_random_pilot"] is not None and out["G3"]["sd_random_pilot"] >= 2.5
        path = os.path.join(R, "analysis_pilot.json")
    else:
        prim = [b for b in sets["primary"] if b in Y]
        assert len(prim) == 16, f"primary incomplete: {len(prim)}"
        S_killed = not (F["gates"]["G0"]["pass"] and F["gates"]["G4"]["pass"])
        out["primary"] = {"S": primary(prim, P, Y, y0, idx, "S"), "delta_s": primary(prim, P, Y, y0, idx, "delta_s")}
        if S_killed:
            out["primary"]["S"]["verdict"] = "KILL (gate G0 or G4)"
        out["primary_null"] = {"S_null": primary(prim, P, Y, y0, idx, "S_null")["spearman"],
                               "delta_s_null": primary(prim, P, Y, y0, idx, "delta_s_null")["spearman"]}
        sec = [b for b in sets["formats"] + sets["colinear"] if b in Y]
        blind = [b for b in sec if b not in sets["known_outcome"]]
        out["secondary_all"] = secondary(sec, P, Y, y0, idx)
        out["secondary_blind"] = secondary(blind, P, Y, y0, idx)
        path = os.path.join(R, "analysis.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
