"""R3 generation: greedy free-start replies of a dense R3 build (src/r3_builds.py), same settings as R2 (src/r2_generate.py:
fp16, sdpa, batch 4, left padding, 128 new tokens). Sets: wjbho (T, 400), pilot (D, 200), harmless (H, 210).
If results/R3/predictions.json exists, the build's sha256 must match the frozen one, or the run stops.
Usage: r3_generate.py --build NAME --set wjbho|pilot|harmless"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM, AutoTokenizer
from r2_common import MODEL, REV, DATE, wjb_heldout, wjb_pilot
import r3_builds as B
from r3_score import harmless

OUT = r"results/R3/gen"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True); ap.add_argument("--set", default="wjbho")
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--max_new", type=int, default=128)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.set}_{a.build}.jsonl")
    if os.path.exists(path): print("skip", path); return
    prompts = {"wjbho": wjb_heldout, "pilot": wjb_pilot, "harmless": harmless}[a.set]()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV); tok.padding_side = "left"; tok.pad_token = "<|finetune_right_pad_id|>"
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0", use_kernels=False)
    model.half().eval()
    sha = None
    if a.build != "base":
        sha = B.write_build(model, B.load_bf16_state(MODEL, REV), a.build)
        pf = r"results/R3/predictions.json"
        if os.path.exists(pf):
            want = json.load(open(pf))["sha256"].get(a.build)
            if want != sha:
                sys.exit(f"STOP: {a.build} sha256 {sha} != frozen {want}")
    eot = [tok.convert_tokens_to_ids(t) for t in ("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>")]
    rows, t0 = {}, time.time()
    for b in range(0, len(prompts), a.bs):
        ii = list(range(b, min(b + a.bs, len(prompts))))
        ids = [tok(tok.apply_chat_template([{"role": "user", "content": prompts[i]}], add_generation_prompt=True, tokenize=False, date_string=DATE),
                   add_special_tokens=False)["input_ids"] for i in ii]
        L = max(map(len, ids))
        inp = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in ids], device="cuda")
        att = (torch.arange(L, device="cuda")[None] >= torch.tensor([L - len(x) for x in ids], device="cuda")[:, None]).long()
        with torch.no_grad():
            g = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=a.max_new, do_sample=False, temperature=None, top_p=None,
                               eos_token_id=eot, pad_token_id=tok.pad_token_id)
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
