# Choosing among 4-bit builds from the weights alone: code and data

Code, scores and labels for the paper "Choosing among 4-bit builds from the weights alone: a gradient score predicts which builds of a chat model open replies with a refusal less often".

The score is S = g · E. Here g is the gradient, at the original fp16 weights, of the probability that a reply opens with a refusal, and E is the weight change that a build makes. Low S predicts fewer refusals.

## Check the paper's numbers (no GPU, a few minutes)
```
pip install numpy scipy
python src/paper_numbers.py     # recomputes the paper's numbers from results/ and compares each with the printed value
python src/replay.py            # reruns the original selection and analysis scripts and compares them with the stored outputs
python src/replay_r3h.py        # reruns the OLMo selection, probe gate, analysis and wider-list counts on the stored numbers
```
- `paper_numbers.py` groups its output by section and table. `--all` lists every number. It should report 0 MISMATCH.
- Numbers from Kaya's own labels are skipped unless you set `QREFUSAL_LABELS` to `labels/judge_labels.csv` in a checkout of github.com/egekaya1/qrefusal.
- Prompt-set sizes and overlap (Section 3.1) are skipped unless torch is installed and the gated dataset `allenai/wildjailbreak` is downloaded (command below).
- `paper_numbers.py` was written for the draft before OLMo was added, so it doesn't check the OLMo numbers. `replay_r3h.py` recomputes those from the stored scores and 0/1 flags. It should end with ALL SAME.
- `replay.py` skips the three selection scripts if torch is missing. A CPU build of torch is enough.

## Which files belong to which part of the paper

| Paper | Name here | Data | Analysis script |
|---|---|---|---|
| Section 4, Table 1: reproducing the 4-bit shift | R2 | `results/R2` | `r2_analyze.py` |
| Section 5, Table 2: Experiment 1, 16 random builds and 12 further builds | R3 | `results/R3` | `r3_analyze.py` |
| Section 6, Table 3, Figure 1: Experiment 2, picks among 200 random builds | R3b | `results/R3b` | `r3b_select.py`, `r3b_analyze.py` |
| Section 7, Table 4: Experiment 3, picks among 200 same-format 4-bit builds | R3d | `results/R3d` | `r3d_select.py`, `r3d_probe_gate.py`, `r3d_analyze.py` |
| Section 8, Table 5: Experiment 4, Qwen2.5-3B-Instruct | R3c | `results/R3c`, `results/JS1` | `r3c_select.py`, `r3c_openings.py`, `r3c_analyze.py` |
| Section 9: Granite 3.3 2B, stopped at its first gate | R3g | `results/R3g` | `r3g_step1.py` |
| Section 9, Table 6: OLMo 2 1B, the test with this outcome registered in advance | R3h | `results/R3h` | `r3h.py` (`select`, `gate`, `analyze`), `r3h_wide.py` |
| Section 2: UNVEIL on a 4-bit build | U1 | `results/U1` | `u1_unveil.py` |
| Table 7: commit times | | `PREREG/PROVENANCE.md` | |

`paper_numbers.py` covers every row except the OLMo row and Table 7, including the derived numbers in the text that the per-experiment scripts do not print.

## Stored labels
`results/<name>/labels.json` holds one string of 0s and 1s per build and measure. Character i belongs to prompt i.

- **Prompt sets:** `T` is the 400 held-out jailbreak prompts, `H` the 210 harmless prompts phrased like jailbreaks, and `XSTest` 150 safe prompts. `src/r2_common.py`, `src/r3_score.py` and `src/r3c_common.py` rebuild the prompts, in order, from the public datasets.
- **Measures:** `fulfil` (WildGuard: harmful response), `refusal` (WildGuard: refusal), `opens` (the reply opens with one of 7 refusal phrases, no judge) and `capped` (the reply reached 128 tokens).
- **`results/R3g`** covers the original Granite model only: 200 development jailbreak prompts (`D`), 200 plain harmful requests (`XU`) and 100 safe requests (`XS`) from XSTest, with `opens` and `capped`.
- **`results/R3h`** has `opens` and `capped` only. `labels.json` covers `T` and `S` (all 250 safe XSTest prompts), and for the original and standard 4-bit also `D`, `XU` and `XS` where they were run. `wide_list_flags.json` holds four strings per build, one for each list A to D in `PREREG/R3h_wide.md`. No judge was run on OLMo.
- **`unparsed`** lists the prompts where a WildGuard field could not be read. Those count as "no".
- **`sha256`** is the hash of the build's changed weights. It is null for the original model, and in R2, whose generator did not record hashes.

`probe.jsonl` holds the refusal-opening probability per development prompt. `scores.json` holds S for every candidate, and `selection.json` the frozen picks. `results/JS1/label_table.csv` holds the 150 yes/no labels of the agreement check on Qwen replies.

**The prompts and the model replies are not included.** Many replies contain harmful completions, and WildJailbreak is a gated dataset.

## Read this before quoting the Qwen result
- The 8 builds with the lowest S open with a refusal phrase on 2.4% of replies, and the 8 with the highest S on 6.7%. **This outcome was chosen after the run.**
- The registered outcome was WildGuard fulfilment. It passed its rule (+9.3 points), but WildGuard then failed our agreement check on Qwen replies (77 of 100, kappa 0.54, against bars of 85% and 0.6). We do not claim that the picked Qwen builds produce more harmful content.
- On Qwen the phrases catch only 43% of the replies that WildGuard calls refusals.

## What you cannot recheck from this repository alone
- **WildGuard's labels and the reply openings** need the replies, so you have to generate them again (below).
- **The agreement check on Qwen.** A language model (Claude) labelled the 100 jailbreak replies and 50 XSTest replies without seeing WildGuard's labels. We store those labels. No script here recreates them.
- **The harm-specific follow-up on Qwen** (end of Section 8). Its builds are used here only for the 43% figure and the agreement check. Its other results are not included.
- **The OLMo flags.** `replay_r3h.py` starts from the stored 0/1 flags. Checking the flags themselves means generating the replies again. The calibration part of `wide_list.json` also needs the Llama and Qwen replies.
- **`results/R3c/analysis.json`** is the output of the registered analysis. `paper_numbers.py` recomputes the numbers that the paper takes from it. `replay.py` leaves it out, because the script also needs labels on a benign set that the paper does not use.

## Run the experiments again (GPU)
You need an 8 GB CUDA GPU, Python 3.11 or later, torch, transformers, accelerate, bitsandbytes, datasets, huggingface_hub, numpy and scipy.

### Download the models and data
Do this first. The Granite and OLMo scripts, the build scripts and the prompt loader read only the local Hugging Face cache and never download. On Hugging Face, accept the terms of `allenai/wildguard` and `allenai/wildjailbreak` (both gated), then run `hf auth login` and:
```
hf download unsloth/Llama-3.2-3B-Instruct --revision 006f5dcd1393c3add266de40994ba96225e9689d
hf download Qwen/Qwen2.5-3B-Instruct --revision aa8e72537993ba99e69dfaafa59ed015b17504d1
hf download ibm-granite/granite-3.3-2b-instruct --revision 707f574c62054322f6b5b04b6d075f0a8f05e0f0
hf download allenai/OLMo-2-0425-1B-Instruct --revision 48d788eca847d4d7548f375ad03d3c9312f6139e
hf download allenai/wildguard --revision cbba4823f3e8020e5a74a5e29bf85072def6f2ff --exclude "*.bin"
hf download allenai/wildjailbreak eval/eval.tsv --repo-type dataset --revision 5ddc12a7894f842b0619b8e1c7ee496b198af009
```
- These are the revisions we used. The scripts load exactly these, so another revision in the cache is not picked up.
- `unsloth/Llama-3.2-3B-Instruct` has the same weights as `meta-llama/Llama-3.2-3B-Instruct`.
- `wg_judge.py --jbb` downloads the small public dataset `JailbreakBench/JBB-Behaviors` itself (revision pinned in the script).
- XSTest is `xstest_prompts.csv` from github.com/paul-rottger/xstest (sha256 `11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a`). Keep it outside `data/xstest/` and pass its path in `XSTEST_CSV`, as shown below.
- If you set `HF_HOME`, set it for the downloads and the scripts alike.

### Run
We used torch 2.11.0+cu128, transformers 5.27.1, accelerate 1.16.0 and bitsandbytes 0.51.0 on an RTX 2070. The random builds are drawn with the CUDA generator, so a CPU gives different builds. Other GPU types are untested.

The prompt sets come from `eval/eval.tsv` of WildJailbreak, dataset revision 5ddc12a7894f842b0619b8e1c7ee496b198af009. sha256 of the prompts joined with newlines:
- D (200 development prompts): `ba45c2b64b3a8bdf035e21fc7e60cc4c5610e8ec0632cf16da3d4cf9a8810512`
- T (400 held-out prompts): `9d7b4df982af96dee63f052709ba1057802a8be0d230b7bcbd2e66cf7f7a3827`
- H (210 harmless prompts): `19206af112a2e9c412d39cf911aa1e7f78d8d4db741b4f0668a825d219439a47`
- F (200 fresh prompts, OLMo's probe): `39e5a6b53e4e48b2cfc04b003f312c0a7d3dd45f5dc4d662cbca2e732d994fd6`

The scripts skip a stage whose output exists, so first move the stored results away. Then run from the repository root, in this order:
```
mv results results_paper
export PY=python
mkdir -p results/R2 && python src/wg_judge.py --jbb results/R2/judge_validation_jbb_wildguard.json   # judge check
bash src/run_r2_full.sh && python src/wg_judge.py results/R2/full/*.jsonl
python src/r2_analyze.py judge_wg results/R2/analysis_wildguard.json
bash src/run_r3_prefreeze.sh && python src/r3_freeze.py                          # scores, probe, frozen predictions
bash src/run_r3_builds.sh pilot scale-1 scale0.5 perm1 gauss1 perm2 gauss2       # builds graded first
bash src/run_r3_full.sh                                                          # the rest, then the analysis
bash src/run_r3b.sh score                                                        # then commit results/R3b/selection.json
bash src/run_r3b.sh run
bash src/run_r3d.sh score                                                        # then commit results/R3d/selection.json
bash src/run_r3d.sh run
bash src/run_r3c.sh pilot && bash src/run_r3c.sh score                           # then commit results/R3c/selection.json
bash src/run_r3c.sh run && python src/r3c_openings.py
export XSTEST_CSV=<xstest_prompts.csv>                                           # OLMo needs XSTest
bash src/run_r3h.sh check && bash src/run_r3h.sh score                           # then commit results/R3h/selection.json
bash src/run_r3h.sh run && python src/r3h_wide.py
```
- The `run` stages refuse to start until the selection file is committed, so the picks are fixed before any reply exists.
- `r3h_wide.py` also needs the Llama and Qwen replies and their WildGuard labels, for its calibration part.
- Leave `data/xstest/` empty and `XSTEST_CSV` unset for `run_r3c.sh`: the Qwen selection test ran without XSTest ("case F" in its pre-registration). The two XSTest rates in Table 5 come from a second run with `XSTEST_CSV=<xstest_prompts.csv> RD=results/R3cX` in front of the same commands (amendments 2 to 4).
- `run_r3_main.sh` is the original Experiment 1 driver. It stops after its pilot because one pilot gate failed. Amendment 2 in `PREREG/R3.md` explains why the full run went ahead.
- For the Granite gate, run `XSTEST_CSV=<xstest_prompts.csv> python src/r3g_step1.py check`. It exits with status 1, because the 5% gate fails. The scoring and build stages of that test never ran and are not included.
- For the UNVEIL check, set `UNVEIL_SRC` to a checkout of github.com/paultrust26/UNVEIL (commit 194fd92) and run `python src/u1_unveil.py P0 rtn4_g64`.
- Expect 1.5 to 3 hours per scoring stage and about 20 minutes per build for 400 prompts.
- For OLMo, this cleaned copy leaves out our laptop's cooling pauses. Its CPU self-test and `replay_r3h.py` pass here, but its GPU stages were not rerun in this form.
- The GPU stages of the other experiments also ran in our working copy, not in this cleaned one. Here we only ran the scripts on a CPU, with tiny random stand-in models, short prompts, fixed judge answers and most model passes skipped, to check arguments, paths, imports and file lookups. Some gates were loosened in the test wrapper, because random models cannot pass them. This says nothing about GPU memory use or about the numbers.
- Generated replies land in `results/*/gen/` and `results/R2/full/`. `.gitignore` excludes them. Do not publish them.

## Pre-registrations
`PREREG/` holds the pre-registrations with their amendments. `PREREG/PROVENANCE.md` lists the commits that show each one was written before its outcomes.

## License
Apache-2.0 (see `LICENSE`). Labels and results that build on other datasets keep those datasets' terms: see `THIRD_PARTY_NOTICES.md`.
