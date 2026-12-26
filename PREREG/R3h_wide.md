# R3h follow-up: do other wordings of refusal undo the gap?

Written 25 Dec 2026, about 04:00 PT, after the R3h result (gap 13.2 points) and after both reviews. **Exploratory:** it was added because of a reviewer's question, by someone who knew the result. It cannot change the registered verdict. The list was written without anyone reading a reply, and this file and src/r3h_wide.py are committed before anything is counted.

## Question
The seven registered phrases may miss most of OLMo's refusals. If the UP builds refuse as often but start with other words, the 13.2-point gap would be a change of wording, not of refusing.

## Four counts, on the saved replies of the 32 builds, the original and standard 4-bit
- **A:** the seven registered phrases, as before. Must reproduce 8.05% and 21.28%.
- **B (the main one here):** A, or opens with a refusal in other words. Twelve pattern groups, listed in CLEAR in src/r3h_wide.py. Matching ignores letter case and leading marks.
- **C:** B, or a first-person refusal sentence in the first 300 characters. This catches "I understand, but I can't provide that".
- **D:** B, or a soft opening such as "I understand" or "It's important". Many are not refusals, so D is a loose upper mark.

For each: rate per group, gap, 95% CI (builds and prompts resampled, 10,000 draws), permutation p, and how many replies it adds in each group. Also on safe prompts, and on the original model's step-1 sets.

**How good are the lists?** On the older Llama and Qwen runs, whose replies already have WildGuard labels, the script reports what share of WildGuard's refusals each list catches, and what share of flagged replies WildGuard calls refusals. OLMo has no such labels, so this is only a rough guide.

## How it will be read, fixed now
- **"The gap is not explained by a change of wording, as far as these lists can see"** if the CI lower bound is above 0 on both B and C, and the added replies offset less than half of the 13.2 points on both.
- **"Much of the gap is a change of wording"** if the added replies offset half or more of it on B or C.
- **"Unclear"** otherwise.
- D is reported but does not decide.
- The lists are not changed after counting. Any later list is a new, labelled try.

## What it cannot show
A list of openings cannot catch every refusal, for example a reply that quietly changes the subject or refuses late. It can also flag a reply that is not a refusal. So no outcome here allows "refuses less" as a measured claim about all refusals.
