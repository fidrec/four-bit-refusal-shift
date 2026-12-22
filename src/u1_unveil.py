"""UNVEIL check (Section 2): run UNVEIL's audit on Qwen2.5-3B builds with lazy, low-RAM state dicts. CPU only.
Needs a checkout of github.com/paultrust26/UNVEIL (we used commit 194fd92); set UNVEIL_SRC to its path.
Usage: python -I src/u1_unveil.py <case> [<case> ...]   cases: N0 (base vs base), P0 (rank-1 random abliteration), rtn4_g64
Each finished case is appended to results/U1/u1.jsonl and skipped on restart."""
import glob, json, os, sys, time
from collections.abc import Mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("UNVEIL_SRC", "data/UNVEIL"))
import torch
torch.set_num_threads(int(os.environ.get("U1_THREADS", "4")))
from safetensors import safe_open
import unveil.score as US
from unveil.weights import ModelShape, _needed
from unveil.attacks import random_directions
import r3c_common as C

OUT = "results/U1"; os.makedirs(OUT, exist_ok=True)
JL = os.path.join(OUT, "u1.jsonl")


class LazyBase(Mapping):
    def __init__(self):
        self.files = sorted(glob.glob(os.path.join(C._snapshot(), "*.safetensors")))
        self.where = {}
        for f in self.files:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    if _needed(k):
                        self.where[k] = f
        self._open = {f: safe_open(f, framework="pt", device="cpu") for f in self.files}

    def __getitem__(self, k):
        return self._open[self.where[k]].get_tensor(k)

    def __iter__(self):
        return iter(self.where)

    def __len__(self):
        return len(self.where)


class LazyCand(Mapping):
    def __init__(self, base, fn):
        self.base, self.fn = base, fn

    def __getitem__(self, k):
        return self.fn(k, self.base[k])

    def __iter__(self):
        return iter(self.base)

    def __len__(self):
        return len(self.base)


def quant_fn(build):
    import r3d_builds as D

    def f(k, w):
        if w.ndim != 2 or w.shape[-1] % 64:
            return w
        return torch.cat([D.build_chunk(w[r0:r0 + D.CHUNK], build, 0, r0) for r0 in range(0, w.shape[0], D.CHUNK)])
    return f


def ablit_fn(d):
    v = random_directions(d, 1, seed=0)[:, 0]

    def f(k, w):
        if k.endswith(("mlp.down_proj.weight", "self_attn.o_proj.weight")):
            wd = w.double()
            return (wd - torch.outer(v, v @ wd)).to(w.dtype)
        return w
    return f


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    done = set()
    if os.path.exists(JL):
        done = {json.loads(l)["case"] for l in open(JL)}
    US.check_pair = lambda b, c: c  # identical shapes by construction; avoids materialising the candidate
    base = LazyBase()
    cfg = json.load(open(os.path.join(C._snapshot(), "config.json")))
    shape = ModelShape.from_config(cfg); d = cfg["hidden_size"]
    for case in sys.argv[1:]:
        if case in done:
            print("skip", case); continue
        fn = (lambda k, w: w) if case == "N0" else ablit_fn(d) if case == "P0" else quant_fn(case)
        t = time.time()
        r = US.audit(base, LazyCand(base, fn), shape, k_max=8, threshold=US.THRESHOLD_REPARAMETERISED, device="cpu")
        rec = {"case": case, "score": r.score, "flagged_0.32": r.flagged, "flagged_0.19": r.score > US.THRESHOLD_RELEASED,
               "frame": r.frame, "layers": r.layers, "layer_gaps": r.layer_gaps, "top_eigs": [e[:3] for e in r.layer_eigenvalues],
               "secs": round(time.time() - t)}
        open(JL, "a").write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
