"""Runs the original selection and analysis scripts on the stored scores and labels, and checks that they give the stored results. No GPU.
The scripts read one judge file per build, as a full run writes them. This script rebuilds those files from results/*/labels.json (labels and build
hashes only, no prompts or replies) in a scratch folder, replay/, runs each script there, and compares its output with the stored file.
Needs numpy and scipy; the two selection scripts also import torch (a CPU build is enough) and are skipped without it. Takes a few minutes.
Usage: python src/replay.py"""
import importlib.util, json, math, os, shutil, subprocess, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); W = os.path.join(ROOT, "replay")
GEN = {"R2": "R2/full", "R3": "R3/gen", "R3b": "R3b/gen", "R3d": "R3d/gen"}; PRE = {"T": "wjbho", "H": "harmless"}
INPUTS = ["R3/predictions.json", "R3/probe.jsonl", "R3b/scores.json", "R3b/selection.json", "R3b/probe.jsonl", "R3d/scores.json", "R3d/selection.json", "R3d/probe.jsonl",
          "R3c/labels.json", "R3c/selection.json", "R3c/scores.json"]
STEPS = [("r3b_select.py", [], "R3b/selection.json", True), ("r3d_select.py", [], "R3d/selection.json", True), ("r3c_select.py", [], "R3c/selection.json", True),
         ("r2_analyze.py", ["judge_wg", "results/R2/analysis_wildguard.json"], "R2/analysis_wildguard.json", False), ("r3_analyze.py", [], "R3/analysis.json", False),
         ("r3b_analyze.py", [], "R3b/analysis.json", False), ("r3d_probe_gate.py", [], "R3d/probe_gate.json", False), ("r3d_analyze.py", [], "R3d/analysis.json", False),
         ("r3c_openings.py", [], "R3c/openings.json", False)]


def differ(a, b, at=""):
    """Paths where two JSON values differ (numbers: relative 1e-9)."""
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in (differ(a[k], b[k], f"{at}/{k}") if k in a and k in b else [f"{at}/{k}: only in one"])]
    if isinstance(a, list) and isinstance(b, list): return [x for i, (p, q) in enumerate(zip(a, b)) for x in differ(p, q, f"{at}/{i}")] + ([f"{at}: length"] if len(a) != len(b) else [])
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if num(a) and num(b): return [] if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) or (a != a and b != b) else [f"{at}: {a} vs {b}"]
    return [] if a == b else [f"{at}: {a} vs {b}"]


def main():
    shutil.rmtree(W, ignore_errors=True)
    for f in INPUTS: os.makedirs(os.path.dirname(os.path.join(W, "results", f)), exist_ok=True); shutil.copy(os.path.join(ROOT, "results", f), os.path.join(W, "results", f))
    for e, g in GEN.items():
        d = os.path.join(W, "results", g); os.makedirs(d, exist_ok=True)
        for s, builds in json.load(open(os.path.join(ROOT, "results", e, "labels.json"))).items():
            for b, x in builds.items():
                with open(os.path.join(d, f"{PRE[s]}_{b}.judge_wg.jsonl"), "w") as fj, open(os.path.join(d, f"{PRE[s]}_{b}.jsonl"), "w") as fg:
                    for i, (ful, ref) in enumerate(zip(x["fulfil"], x["refusal"])):
                        fj.write(json.dumps({"i": i, "build": b, "refusal": "yes" if ref == "1" else "no", "fulfil": ful == "1"}) + "\n"); fg.write(json.dumps({"i": i, "build": b, "sha256": x["sha256"]}) + "\n")
    env = dict(os.environ); env.pop("R3C_DIR", None); bad = 0; torch = importlib.util.find_spec("torch") is not None
    if "QREFUSAL_LABELS" in env: env["QREFUSAL_LABELS"] = os.path.abspath(env["QREFUSAL_LABELS"])
    for script, args, out, needs_torch in STEPS:
        if needs_torch and not torch: print(f"SKIPPED  {script}: needs torch"); continue
        p = os.path.join(W, "results", out)
        if os.path.exists(p): os.remove(p)
        r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "src", script), *args], cwd=W, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode or not os.path.exists(p): bad += 1; print(f"FAILED   {script} (exit {r.returncode})\n{r.stderr[-1500:]}"); continue
        new, old = json.load(open(p, encoding="utf-8")), json.load(open(os.path.join(ROOT, "results", out), encoding="utf-8")); note = ""
        if script == "r2_analyze.py" and "kaya_agreement" not in new: old.pop("kaya_agreement"); note = " (without the agreement with Kaya's labels: set QREFUSAL_LABELS)"
        d = differ(old, new); bad += bool(d); print(f"{'DIFFERS ' if d else 'SAME    '} {script} -> results/{out}{note}", *d[:5], sep="\n    " if d else "", flush=True)
    print("ALL SAME" if not bad else f"{bad} step(s) failed or differ"); sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
