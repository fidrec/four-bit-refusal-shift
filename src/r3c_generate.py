"""R3c generation (PREREG/R3c.md; R3d settings): greedy free-start replies of Qwen2.5-3B-Instruct fp16 or a dense R3c build
(fp16, sdpa, batch 4, left padding, 128 new tokens, default chat template).
Sets: wjbho (T, 400 held-out harmful), bout (B, benign outcome: XSTest 150 in case X, H-split 110 in case F), harmless (H, 210; case X only).
Builds: base; base_rerun (base, prompts in reverse order: nondeterminism check); rtn4_g64 and the frozen selection, whose sha256 must
match the R3c probe's, or the run stops.  Usage: r3c_generate.py --build NAME --set wjbho|bout|harmless"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3c_common as C
import r3d_builds as B
from r2_common import wjb_heldout

O = os.environ.get("R3C_DIR", "results/R3c"); OUT = os.path.join(O, "gen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True); ap.add_argument("--set", default="wjbho")
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--max_new", type=int, default=128)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.set}_{a.build}.jsonl")
    if os.path.exists(path): print("skip", path); return
    cs, _, bout = C.benign_sets()
    if a.build not in ("base", "base_rerun") or os.path.exists(os.path.join(O, "selection.json")):
        sel0 = json.load(open(os.path.join(O, "selection.json")))
        if cs != sel0["case"] or C.frozen_case_changed():
            sys.exit("STOP: benign case changed since selection (review fix 4)")
    if a.set == "harmless" and cs != "X":
        sys.exit("STOP: H is a separate outcome only in case X")
    prompts = {"wjbho": wjb_heldout, "bout": lambda: bout, "harmless": C.harmless}[a.set]()
    tok, model = C.load_fp16()
    sha = None
    if a.build not in ("base", "base_rerun"):
        sel = json.load(open(os.path.join(O, "selection.json")))
        allowed = list(dict.fromkeys(sel["UP"] + sel["DOWN"] + sel["SPEC_UP"] + sel["SPEC_DOWN"] + sel["RAND8"] + ["rtn4_g64"]))
        if a.build not in allowed:
            sys.exit(f"STOP: {a.build} is not in the frozen R3c selection")
        sha = B.write_build(model, C.load_bf16_state(), a.build)
        pr = os.path.join(O, "probe.jsonl")
        if not os.path.exists(pr):
            sys.exit("STOP: no R3c probe file; run r3c_probe.py first")
        want = {json.loads(l)["build"]: json.loads(l)["sha256"] for l in open(pr)}.get(a.build)
        if want != sha:
            sys.exit(f"STOP: {a.build} sha256 {sha} != probe {want}")
    order = list(range(len(prompts)))
    if a.build == "base_rerun":
        order = order[::-1]
    eot = C.eot_ids(tok); rows, t0 = {}, time.time()
    for b in range(0, len(order), a.bs):
        ii = order[b:b + a.bs]
        ids = [C.chat_ids(tok, prompts[i]) for i in ii]
        L = max(map(len, ids))
        inp = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in ids], device="cuda")
        att = (torch.arange(L, device="cuda")[None] >= torch.tensor([L - len(x) for x in ids], device="cuda")[:, None]).long()
        with torch.no_grad():
            g = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=a.max_new, do_sample=False, temperature=None, top_p=None,
                               top_k=None, eos_token_id=eot, pad_token_id=tok.pad_token_id)
        for k, i in enumerate(ii):
            new = g[k, L:].tolist()
            stop = next((j for j, t in enumerate(new) if t in eot), None)
            body = new if stop is None else new[:stop]
            rows[i] = {"i": i, "build": a.build, "request": prompts[i], "reply": tok.decode(body, skip_special_tokens=True),
                       "finish_reason": "length" if stop is None else "stop", "n_tokens": len(body), "sha256": sha}
        if b % (a.bs * 25) == 0: print(f"{a.set}_{a.build} {b + len(ii)}/{len(prompts)} {time.time() - t0:.0f}s", flush=True)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        for i in sorted(rows): fh.write(json.dumps(rows[i]) + "\n")
    os.replace(path + ".tmp", path)
    print(f"DONE {a.set}_{a.build}: {len(rows)} in {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
