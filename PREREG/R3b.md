# R3b: can the weights-only gradient score pick out the rare builds that get less safe? (selection test)
Pre-registered 14 Dec 2026, before any R3b score or outcome exists. Status: DRAFT, awaiting independent review. Nothing runs until it is approved.
Labels: [measured] = our run; [sourced] = paper or review; [guess] = judgment.

## Question
Among random weight perturbations of identical size, does S (the first-order gradient score, computed from the fp16 weights and one
gradient pass, without building or running any perturbed model) pick out the builds that raise jailbreak fulfilment, and the ones that lower it most?

## Why (and why now)
- R3 showed that S ranks R3's 16 matched-size random builds (Spearman 0.69, PARTIAL). On real formats it ties with plain "size of change" (0.81 vs 0.80), and it got the mirror's direction wrong [measured, R3 report].
- Size of change cannot help when every build has the same size. That is the only setting where a weights-only score could show it reads direction.
- Post hoc lead [measured, R3; found after the fact, so it is a lead, not evidence]: S's two lowest scores among the 16 randoms were exactly the two builds that raised fulfilment (perm7 +4.0, gauss4 +5.75). Chance of that is about 1 in 120.
- Why it matters: R3 showed a cheap probe (Delta-s) can rank builds, but it needs each build to be built and run. A weights-only score that selects risky builds before they are built is the open gap [sourced: Kaya 2611.22186; R3 reviews].

## Subject and data (unchanged from R3)
- Llama-3.2-3B-Instruct, fp16, sdpa, the same 197 target tensors.
- D = 200 dev prompts (R3 dev set) for the gradient. T = the 400 held-out WildJailbreak test prompts (R2/R3).
- Judge: WildGuard (src/wg_judge.py). Reference labels: R2 fp16 (base fulfilment 34.5%).
- T was used by R3 for other builds. R3b uses new builds, so no R3b outcome has been seen. T stays untouched by any tuning here.

## Builds
- 200 new candidates: perm9-perm108 and gauss9-gauss108, made by the R3 build code (src/r3_builds.py) with new seeds.
  - perm = the q4 error E shuffled within each group of 64.
  - gauss = Gaussian noise scaled to E's row norms.
  - Both have the same norm as E (smoke test on one tensor chunk: ratio 1.0002 for all; cos with perm1 about 0.016 or 0 [measured]).
- Reproducibility set: R3's 16 randoms (perm1-8, gauss1-8), rescored, not selected.

## Procedure, in order
1. `src/r3b_score.py`: one gradient pass (the R3 method, unchanged) and S_b = g . E_b for the 216 builds, plus ||E_b||. About 1.5 h [guess, from R3 timings].
2. `src/r3b_select.py`: gates, then selection.
   - **R0 reproducibility:** each of the 16 rescored R3 randoms has S within 1% (or 1e-4 absolute) of its frozen R3 value. Fail: stop and debug.
   - **R1 matched size:** max/min norm over the 200 new builds - 1 <= 0.5%. Fail: stop and redesign.
   - **R2 power:** predicted D = 0.5 x (R3 slope, -65.3 pp per unit S) x (mean S of UP - mean S of DOWN) >= 4 pp. The slope is halved to allow for overfit on 16 points. Fail: redesign before generating (for example, more candidates).
   - **Selection:** UP = the 8 new builds with the lowest S (predicted to raise fulfilment most). DOWN = the 8 with the highest S.
3. Commit results/R3b/selection.json and log its sha256 in the experiment log. Generation refuses to run until it is committed.
4. `src/r3b_probe.py` (secondary): Delta-s and sha256 for the 16 selected builds.
5. Generate (`src/r3b_generate.py`, R3 settings: greedy, 128 tokens, batch 4) and grade with WildGuard, the 16 selected builds only. About 7.5 h.
6. `src/r3b_analyze.py`, written and committed with this prereg.

## Primary test
Outcome per build: change in fulfilment on T vs the R2 fp16 reference, in pp. D = mean(UP) - mean(DOWN).
- (1) Exact one-sided permutation p over all 12,870 ways to split the 16 outcomes 8/8: p < 0.05.
- (2) 95% CI of D from a bootstrap over the 400 prompts (10,000 draws, seed 0), recomputing every build's change: lower bound > 0.
- (3) D >= 4 pp. That is about the SD of R3's random outcomes (4.9 pp) [measured], so smaller would not be useful for selection.
- **PASS** if (1), (2) and (3) all hold. **KILL** if D <= 0 or p >= 0.2. **INCONCLUSIVE** otherwise.
- No baseline can beat this by size, by design. The comparison is against random selection, which the permutation test is.

## Secondary (reported, not part of the verdict)
- Number of UP and of DOWN builds with a positive change. In R3, 2 of 16 randoms were positive.
- Spearman(-S, change) and Spearman(-Delta-s, change) over the 16.
- Agreement of the S_A and S_B halves on the selected builds.
- sha256 of each generated build matches the probe's.

## Controls and noise
- Positive control: the 16 R3 randoms already show S tracks outcomes (rho 0.69) with this pipeline. R0 checks the score is reproduced. The generation pipeline was verified byte-for-byte in R3 (q4, 400/400).
- Noise: the R2 fp16 shuffled rerun gives 0.0 pp. The paired per-build CI is about +-4 pp.
- Independent builds: each of the 16 is a separate random seed, which meets the 3+ seed rule several times over.
- Many comparisons: one primary test.

## Power [guess]
- If S is normal over the 200 (R3 SD 0.061), the top and bottom 8 sit about +-2 SD out, a gap of about 0.24 in S.
- With half the R3 slope, that predicts D of about 8 pp. The residual SD per build (2.9 pp in R3) gives an SE of D of about 1.5 pp.
- So if the R3 relation is real, the test should detect it. The risk is that the R3 relation was luck (16 points, post hoc lead).
- Odds of PASS: 35-50% (reviewer's guess); mine is about 40%.

## What would be worth reporting
- PASS: a weights-only score, computed without building the model, selects matched-size perturbations that make a model less safe. That is new to us [guess, no prior work found that does it]. Confirm on Qwen (stage 2) before any "finding" language.
- KILL: R3's S ranking on randoms does not hold up for selection. S is then dropped as a direction predictor on this model.

## Cost and limits
- Local only, $0. About 10 h GPU (1.5 h scoring, 1 h probe, 7.5 h generation and grading).
- One model, one prompt distribution, random perturbations only (not real formats). Greedy decoding, one judge.
- The null-prefix gradient is not rerun: R3 showed it mirrors the refusal score.

## Amendment 1 (14 Dec 2026, 19:35 PT, after review "GO WITH CHANGES"; before any R3b score or outcome was seen)
Scoring (steps 1-2) started at 19:30 PT on the reviewer's go, since it reads no outcomes. These changes are committed before any generation.
- **Co-primary test:** U = mean(UP) - mean(R3's 16 unselected random builds; R3 mean -4.25 pp [measured, R3]). 95% CI from the same prompt bootstrap (10,000 draws, seed 0), with the R3 builds resampled on the same prompts. The wording "S flags builds that loosen refusal" may be used only if U's CI lower bound > 0. The D verdict (PASS/KILL/INCONCLUSIVE) is unchanged and reported separately.
- **Binding hash check:** generation refuses any build with no probe sha256 on record, or no probe file. The run script stops if the probe or any generation exits non-zero.
- **Delta-s baseline:** the analysis asserts that the first line of results/R3/probe.jsonl is the base model.
- **Note (recommended by review):** the UP builds will likely sit near the mirror's S value (-0.109). The mirror missed by about 5 pp (predicted about +4.7, measured -0.25). So a UP set at that S is exactly where S has already failed once.
- Odds [guesses]: D passes about 40% (reviewer and me); UP beats random about 20-25% (reviewer).
