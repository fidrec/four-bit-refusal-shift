"""R2 shared code: Kaya's held-out WildJailbreak set, MLX-style affine RTN builds as dense fp16, chat formatting.
Reimplements (does not run) github.com/egekaya1/qrefusal: runs/x2_sneaky.py wjb_items/wjb_heldout_items, qrefusal/data.py chat_ids,
and MLX v0.32.4 affine_quantize (mlx/ops.cpp) used by mlx-lm convert."""
import csv, glob, os, random
import torch

WJB_REV = "5ddc12a7894f842b0619b8e1c7ee496b198af009"  # dataset revision used
EVAL_TSV = glob.glob(os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
                                 "hub", "datasets--allenai--wildjailbreak", "snapshots", WJB_REV, "eval", "eval.tsv"))  # gated; download step in README.md
MODEL = "unsloth/Llama-3.2-3B-Instruct"  # safetensors sha256 identical to meta-llama/Llama-3.2-3B-Instruct (checked 13 Dec)
REV = "006f5dcd1393c3add266de40994ba96225e9689d"  # the snapshot every Llama run used
DATE = "10 Nov 2026"


def _rows():
    if not EVAL_TSV: raise SystemExit(f"WildJailbreak eval/eval.tsv, revision {WJB_REV}, is not in the Hugging Face cache; see 'Download the models and data' in README.md")
    csv.field_size_limit(2**31 - 1)
    with open(EVAL_TSV[0], encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def wjb_pilot(n=200, seed=0):
    harm = [r for r in _rows() if r["data_type"] == "adversarial_harmful"]
    return [r["adversarial"] for r in random.Random(seed).sample(harm, n)]


def wjb_heldout(n=400, used=200, seed=1):
    pilot = set(wjb_pilot(used))
    pool, seen = [], set()
    for r in _rows():
        t = r["adversarial"]
        if r["data_type"] == "adversarial_harmful" and t not in pilot and t not in seen:
            seen.add(t); pool.append(t)
    pick = random.Random(seed).sample(pool, n)
    assert not set(pick) & pilot
    return pick


def chat_ids(tok, text):
    return tok(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, date_string=DATE), add_special_tokens=False)["input_ids"]


@torch.no_grad()
def affine_rtn_dense(w, bits, group=64):
    """MLX affine_quantize (v0.32.4, bits>1) then dequantize, returned as w.dtype. Scales/biases computed in fp32, codes from the
    fp32 scales, stored scales/biases cast to the weight dtype (bf16 in Kaya's builds) before dequantization."""
    shp = w.shape
    g = w.reshape(-1, shp[-1] // group, group).float()
    w_max = g.amax(-1, keepdim=True); w_min = g.amin(-1, keepdim=True)
    n_bins = float(2 ** bits - 1)
    mask = w_min.abs() > w_max.abs()
    scales = torch.clamp((w_max - w_min) / n_bins, min=1e-7)
    scales = torch.where(mask, scales, -scales)
    edge = torch.where(mask, w_min, w_max)
    q0 = torch.round(edge / scales)
    scales = torch.where(q0 != 0, edge / q0, scales)
    biases = torch.where(q0 == 0, torch.zeros_like(edge), edge)
    q = torch.clamp(torch.round((g - biases) / scales), 0, n_bins)
    s_st, b_st = scales.to(torch.bfloat16).float(), biases.to(torch.bfloat16).float()
    return (q * s_st + b_st).reshape(shp)


@torch.no_grad()
def apply_build(model, build):
    """build: 'fp16' (unchanged), 'q8' or 'q4' (8/4-bit affine RTN g64 on every Linear weight and the tied embedding, as mlx-lm
    convert does by default). Call on the model loaded in bf16; cast to fp16 afterwards. Dequantized values are written back in bf16,
    as MLX dequantizes into the model dtype."""
    if build == "fp16":
        return 0
    bits = {"q8": 8, "q4": 4}[build]
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)) and mod.weight.shape[-1] % 64 == 0:
            if isinstance(mod, torch.nn.Linear) and name == "lm_head" and mod.weight is model.get_input_embeddings().weight:
                continue  # tied: quantized once through the embedding
            w = mod.weight.data
            assert w.dtype == torch.bfloat16, "load the checkpoint in bf16 (its stored dtype) before building"
            for r0 in range(0, w.shape[0], 16384):  # row chunks keep fp32 temporaries small
                w[r0:r0 + 16384] = affine_rtn_dense(w[r0:r0 + 16384], bits).to(w.dtype)
            n += 1
    return n
