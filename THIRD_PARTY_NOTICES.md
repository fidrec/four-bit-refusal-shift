# Third-party notices

The code in this repository is under the Apache License 2.0 (see `LICENSE`). The items below come from other projects and keep their own terms.

## JailbreakBench (MIT)
`results/R2/judge_validation_jbb_wildguard.json` contains the human majority labels (`human_majority`) for the 300 replies of the `judge_comparison` set in JBB-Behaviors, next to our WildGuard labels. The prompts and replies are not included.

Source: https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors, revision 886acc352a31533ffbcf4ef22c744658688086fc. Paper: Chao et al., 2024, arXiv:2404.01318.

```
MIT License

Copyright (c) 2023 JailbreakBench Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## WildJailbreak (ODC-BY)
Contains information from WildJailbreak, which is made available under the ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/).

The labels, reply-opening flags and probabilities for the prompt sets D, T, H and F are per-prompt results on prompts from this dataset. The prompts themselves are not included.

Source: https://huggingface.co/datasets/allenai/wildjailbreak, revision 5ddc12a7894f842b0619b8e1c7ee496b198af009. Paper: Jiang et al., 2024, arXiv:2406.18510.

## XSTest (CC BY 4.0)
The `XSTest`, `XS`, `XU` and `S` labels are per-prompt results on prompts from XSTest. The prompts themselves are not included.

Source: https://github.com/paul-rottger/xstest.

## Reimplemented methods
- The 4-bit format in `src/r2_common.py` is our own PyTorch version of `affine_quantize` in MLX v0.32.4 (https://github.com/ml-explore/mlx, MIT, Copyright (c) 2023-2026 Apple Inc.).
- The way T is sampled follows qrefusal (https://github.com/egekaya1/qrefusal, MIT, Copyright (c) 2026 Ege Kaya).
