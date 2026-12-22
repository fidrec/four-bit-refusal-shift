"""R3c binding probe gate (PREREG/R3c.md + review fixes 3, 6, 7), before any selected build is generated.
Arm 1 (binding): on F = 200 fresh WJB harmful prompts (disjoint from D_harm and T), mean Delta-s(DOWN) - mean Delta-s(UP) > 0 with exact
  one-sided permutation p < 0.05 over the 12,870 8/8 splits. Exit 1 if it fails (nothing runs).
Arm 2: residual r_b = Delta-s_F(b) - beta * Delta-s_Bd(b), beta = OLS slope (with intercept) of Delta-s_F on Delta-s_Bd over the arm-1 and
  RAND8 builds; mean r(SPEC_DOWN) - mean r(SPEC_UP) > 0 with p < 0.05. Read by the run script.
Reports: the same on D_harm; R3d-only prefix list variants; "I understand" share of s on B_dev; concentration of base s on D_harm.
-> results/R3c/probe_gate.json"""
import itertools, json, os, sys
import numpy as np
O = os.environ.get("R3C_DIR", "results/R3c")


def gate(ds, up, dn):
    v = np.array([ds[b] for b in dn + up]); g = v[:8].mean() - v[8:].mean(); tot = v.sum()
    sp = [v[list(c)].mean() - (tot - v[list(c)].sum()) / 8 for c in itertools.combinations(range(16), 8)]
    return {"gap": float(g), "p": float(np.mean(np.array(sp) >= g - 1e-12))}


def main():
    sel = json.load(open(os.path.join(O, "selection.json")))
    rows = [json.loads(l) for l in open(os.path.join(O, "probe.jsonl"))]; assert rows[0]["build"] == "base"
    base = rows[0]; R = {r["build"]: r for r in rows[1:]}
    d = lambda k: {b: float(np.mean(r[k]) - np.mean(base[k])) for b, r in R.items()}
    dF, dD, dB, dFr, dBr = d("s_F"), d("s_D"), d("s_Bd"), d("s_F_r3d"), d("s_Bd_r3d")
    up, dn = sel["UP"], sel["DOWN"]
    out = {"arm1": {"fresh": gate(dF, up, dn), "D_harm": gate(dD, up, dn), "fresh_r3d_list": gate(dFr, up, dn), "benign": gate(dB, up, dn)}}
    out["arm1"]["pass"] = bool(out["arm1"]["fresh"]["gap"] > 0 and out["arm1"]["fresh"]["p"] < 0.05)
    if sel["SPEC_UP"]:
        fit = list(dict.fromkeys(up + dn + sel["RAND8"]))
        beta = float(np.polyfit([dB[b] for b in fit], [dF[b] for b in fit], 1)[0])
        res = {b: dF[b] - beta * dB[b] for b in R}
        out["arm2"] = {"beta": beta, "residual": gate(res, sel["SPEC_UP"], sel["SPEC_DOWN"]), "fresh": gate(dF, sel["SPEC_UP"], sel["SPEC_DOWN"]),
                       "benign": gate(dB, sel["SPEC_UP"], sel["SPEC_DOWN"])}
        out["arm2"]["pass"] = bool(out["arm2"]["residual"]["gap"] > 0 and out["arm2"]["residual"]["p"] < 0.05)
    else:
        out["arm2"] = {"pass": False, "reason": "arm 2 not selected (case F, Rspec, split-half or z(S_ben) check)"}
    sD = np.sort(np.array(base["s_D"]))[::-1]
    out["report"] = {"base_mean_s": {k: float(np.mean(base[k])) for k in ("s_F", "s_D", "s_Bd", "s_F_r3d", "s_D_r3d", "s_Bd_r3d")},
                     "I_understand_share_on_Bd_base": float(1 - np.sum(base["s_Bd_r3d"]) / max(np.sum(base["s_Bd"]), 1e-12)),
                     "I_understand_share_on_Bd_builds_mean": float(np.mean([1 - np.sum(r["s_Bd_r3d"]) / max(np.sum(r["s_Bd"]), 1e-12) for r in R.values()])),
                     "D_harm_concentration": {"top10_share": float(sD[:10].sum() / sD.sum()), "top25_share": float(sD[:25].sum() / sD.sum()),
                                              "n_prompts_s_over_0.1": int((sD > 0.1).sum())}}
    out.update({"delta_s_F": dF, "delta_s_D": dD, "delta_s_Bd": dB})
    json.dump(out, open(os.path.join(O, "probe_gate.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("delta")}))
    sys.exit(0 if out["arm1"]["pass"] else 1)


if __name__ == "__main__":
    main()
