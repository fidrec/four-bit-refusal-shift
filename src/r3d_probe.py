"""R3d secondary (PREREG/R3d.md): Delta-s (teacher-forced refusal-prefix probability on the 200 dev prompts D) and sha256 for the
selected builds (UP, DOWN, DIR_UP, DIR_DOWN). Uses the R3 base value from results/R3/probe.jsonl. -> results/R3d/probe.jsonl (resumable)."""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3_score as R
import r3d_builds as B
from r2_common import MODEL, REV, chat_ids, wjb_pilot

O = r"results/R3d"


def main():
    sel = json.load(open(os.path.join(O, "selection.json"))); builds = list(dict.fromkeys(sel["UP"] + sel["DOWN"] + sel["DIR_UP"] + sel["DIR_DOWN"] + ["rtn4_g64"]))
    path = os.path.join(O, "probe.jsonl")
    done = {json.loads(l)["build"] for l in open(path)} if os.path.exists(path) else set()
    tok, model = R.load_fp16(); sd = B.load_bf16_state(MODEL, REV); ref = R.Prefixes(tok, R.REFUSAL)
    D = [chat_ids(tok, t) for t in wjb_pilot()[:200]]
    for b in builds:
        if b in done:
            continue
        t0 = time.time(); sha = B.write_build(model, sd, b)
        with torch.no_grad():
            s = [float(ref.prob(model, ids)[0]) for ids in D]
        with open(path, "a") as fh:
            fh.write(json.dumps({"build": b, "sha256": sha, "s_refusal": s}) + "\n")
        B.restore_base(model, sd)
        print(f"probe {b}: s {sum(s) / len(s):.4f} sha {sha[:12]} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
