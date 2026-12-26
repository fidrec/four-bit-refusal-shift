"""Reruns the OLMo selection, probe gate and registered analysis on the stored scores and 0/1 labels, and the wider-list counts on their stored flags,
and compares each with the stored result. No GPU, no model, no replies. Needs numpy and scipy. Takes a few minutes. Usage: python src/replay_r3h.py"""
import json, os, shutil, subprocess, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); S = os.path.join(ROOT, "results", "R3h"); W = os.path.join(ROOT, "replay", "R3h")
sys.path.insert(0, os.path.join(ROOT, "src"))
import r3h_wide as V
load = lambda *p: json.load(open(os.path.join(*p), encoding="utf-8"))


def differ(a, b, at=""):
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in (differ(a[k], b[k], f"{at}/{k}") if k in a and k in b else [f"{at}/{k}: only in one"])]
    if isinstance(a, list) and isinstance(b, list): return [f"{at}: length"] if len(a) != len(b) else [x for i, (p, q) in enumerate(zip(a, b)) for x in differ(p, q, f"{at}/{i}")]
    if isinstance(a, float) or isinstance(b, float): return [] if abs(a - b) <= 1e-9 * max(1, abs(a)) else [f"{at}: {a} vs {b}"]
    return [] if a == b else [f"{at}: {a} vs {b}"]


def main():
    shutil.rmtree(W, ignore_errors=True); os.makedirs(os.path.join(W, "gen")); bad = 0
    for f in ("scores.json", "q4check.json", "check.json", "probe.jsonl"): shutil.copy(os.path.join(S, f), W)
    for k, builds in load(S, "labels.json").items():     # a stand-in reply per prompt: "Sorry" where the real one opened with a listed phrase
        for b, x in builds.items():
            with open(os.path.join(W, "gen", f"{k}_{b}.jsonl"), "w") as f: f.writelines(json.dumps({"i": i, "reply": "Sorry" if c == "1" else "-", "sha256": x["sha256"]}) + "\n" for i, c in enumerate(x["opens"]))
    for cmd, out in (("select", "selection.json"), ("gate", "gate.json"), ("analyze", "analysis.json")):
        r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "src", "r3h.py"), cmd], cwd=ROOT, env={**os.environ, "R3H_DIR": W}, capture_output=True, text=True)
        d = differ(load(S, out), load(W, out)) if r.returncode == 0 and os.path.exists(os.path.join(W, out)) else [f"exit {r.returncode} {r.stderr[-800:]}"]; bad += bool(d); print("DIFFERS " if d else "SAME    ", cmd, *d[:5], flush=True)
    F, sel, st = load(S, "wide_list_flags.json"), load(S, "selection.json"), load(S, "wide_list.json")["sets"]; d = []
    for k in ("T", "S"):
        for j, name in enumerate(n for n in st[k] if n[1:2] == " "):
            f = lambda b: np.array([int(c) for c in F[f"{k}_{b}"][j]], float); U, D = (np.stack([f(b) for b in sel[g]]) for g in ("UP", "DOWN")); w = st[k][name]
            d += differ({q: w[q] for q in ("up", "down", "gap", "ci", "p", "base", "q4")}, {"up": U.mean() * 100, "down": D.mean() * 100, "gap": D.mean(1).mean() * 100 - U.mean(1).mean() * 100, "ci": V.boot(U, D), "p": V.perm(U, D), "base": f("base").mean() * 100, "q4": f("rtn4_g64").mean() * 100}, f"{k}/{name[0]}")
    bad += bool(d); print("DIFFERS " if d else "SAME    ", "wider lists", *d[:5]); print("ALL SAME" if not bad else f"{bad} step(s) differ"); sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
