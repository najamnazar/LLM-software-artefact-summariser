# PR-LLM Statistical Significance Tests

Mirrors DPS-LLM's ALL_RESULTS.md section 3.7. The original PR model is tested alongside the LLMs. Ratings are 1st-to-last place judge rankings converted to points (1st=5 ... last=1) and averaged over the two presentations (random order and its exact reverse) of each PR and criterion; non-parametric tests used throughout since the data is ordinal.

PR x criterion cells excluded because a presentation failed: 0

## Friedman Omnibus Tests (per criterion, k=5 systems)

| Criterion | N Items | K Models | Friedman chi2 | p-value | Kendall's W | Significant |
|---|---|---|---|---|---|---|
| accuracy | 150 | 5 | 28.6887 | 9.042e-06 | 0.0478 | Yes |
| adequacy | 150 | 5 | 69.5407 | 2.838e-14 | 0.1159 | Yes |
| clarity | 150 | 5 | 96.6202 | 5.154e-20 | 0.1610 | Yes |
| conciseness | 150 | 5 | 249.4904 | 8.382e-53 | 0.4158 | Yes |
| context_awareness | 150 | 5 | 160.5367 | 1.122e-33 | 0.2676 | Yes |

## Holm-Corrected Pairwise Wilcoxon Post-Hoc (only for significant Friedman criteria)

| Criterion | Model A | Model B | Mean A | Mean B | p (raw) | p (Holm) | Significant |
|---|---|---|---|---|---|---|---|
| accuracy | Claude | GPT | 3.033 | 3.080 | 0.6949 | 1 | No |
| accuracy | Claude | Mistral | 3.033 | 3.020 | 0.884 | 1 | No |
| accuracy | Claude | Qwen | 3.033 | 3.327 | 0.01094 | 0.06802 | No |
| accuracy | Claude | Tool | 3.033 | 2.540 | 0.01194 | 0.06802 | No |
| accuracy | GPT | Mistral | 3.080 | 3.020 | 0.6224 | 1 | No |
| accuracy | GPT | Qwen | 3.080 | 3.327 | 0.03476 | 0.139 | No |
| accuracy | GPT | Tool | 3.080 | 2.540 | 0.001233 | 0.0111 | Yes |
| accuracy | Mistral | Qwen | 3.020 | 3.327 | 0.007489 | 0.05991 | No |
| accuracy | Mistral | Tool | 3.020 | 2.540 | 0.009717 | 0.06802 | No |
| accuracy | Qwen | Tool | 3.327 | 2.540 | 3.343e-05 | 0.0003343 | Yes |
| adequacy | Claude | GPT | 3.297 | 3.130 | 0.1609 | 0.8696 | No |
| adequacy | Claude | Mistral | 3.297 | 3.150 | 0.2091 | 0.8696 | No |
| adequacy | Claude | Qwen | 3.297 | 3.293 | 0.9915 | 1 | No |
| adequacy | Claude | Tool | 3.297 | 2.130 | 1.38e-08 | 9.662e-08 | Yes |
| adequacy | GPT | Mistral | 3.130 | 3.150 | 0.8731 | 1 | No |
| adequacy | GPT | Qwen | 3.130 | 3.293 | 0.1449 | 0.8696 | No |
| adequacy | GPT | Tool | 3.130 | 2.130 | 1.081e-08 | 8.649e-08 | Yes |
| adequacy | Mistral | Qwen | 3.150 | 3.293 | 0.1946 | 0.8696 | No |
| adequacy | Mistral | Tool | 3.150 | 2.130 | 6.144e-09 | 5.53e-08 | Yes |
| adequacy | Qwen | Tool | 3.293 | 2.130 | 2.85e-09 | 2.85e-08 | Yes |
| clarity | Claude | GPT | 3.450 | 3.207 | 0.04341 | 0.1736 | No |
| clarity | Claude | Mistral | 3.450 | 2.990 | 0.0002719 | 0.001631 | Yes |
| clarity | Claude | Qwen | 3.450 | 3.367 | 0.5364 | 0.5364 | No |
| clarity | Claude | Tool | 3.450 | 1.987 | 3.494e-12 | 3.145e-11 | Yes |
| clarity | GPT | Mistral | 3.207 | 2.990 | 0.08162 | 0.2449 | No |
| clarity | GPT | Qwen | 3.207 | 3.367 | 0.1705 | 0.341 | No |
| clarity | GPT | Tool | 3.207 | 1.987 | 8.105e-11 | 6.484e-10 | Yes |
| clarity | Mistral | Qwen | 2.990 | 3.367 | 0.0006022 | 0.003011 | Yes |
| clarity | Mistral | Tool | 2.990 | 1.987 | 1.551e-09 | 1.086e-08 | Yes |
| clarity | Qwen | Tool | 3.367 | 1.987 | 6.834e-14 | 6.834e-13 | Yes |
| conciseness | Claude | GPT | 1.977 | 3.033 | 1.214e-13 | 7.287e-13 | Yes |
| conciseness | Claude | Mistral | 1.977 | 2.613 | 4.575e-06 | 1.83e-05 | Yes |
| conciseness | Claude | Qwen | 1.977 | 2.830 | 1.765e-10 | 8.824e-10 | Yes |
| conciseness | Claude | Tool | 1.977 | 4.547 | 4.563e-25 | 4.563e-24 | Yes |
| conciseness | GPT | Mistral | 3.033 | 2.613 | 0.001439 | 0.004316 | Yes |
| conciseness | GPT | Qwen | 3.033 | 2.830 | 0.06697 | 0.0711 | No |
| conciseness | GPT | Tool | 3.033 | 4.547 | 3.843e-18 | 2.69e-17 | Yes |
| conciseness | Mistral | Qwen | 2.613 | 2.830 | 0.03555 | 0.0711 | No |
| conciseness | Mistral | Tool | 2.613 | 4.547 | 9.294e-22 | 8.364e-21 | Yes |
| conciseness | Qwen | Tool | 2.830 | 4.547 | 3.57e-21 | 2.856e-20 | Yes |
| context_awareness | Claude | GPT | 3.737 | 3.173 | 6.576e-05 | 0.000263 | Yes |
| context_awareness | Claude | Mistral | 3.737 | 3.127 | 1.771e-06 | 1.063e-05 | Yes |
| context_awareness | Claude | Qwen | 3.737 | 3.260 | 2.236e-05 | 0.0001118 | Yes |
| context_awareness | Claude | Tool | 3.737 | 1.703 | 7.713e-19 | 7.713e-18 | Yes |
| context_awareness | GPT | Mistral | 3.173 | 3.127 | 0.5842 | 1 | No |
| context_awareness | GPT | Qwen | 3.173 | 3.260 | 0.5415 | 1 | No |
| context_awareness | GPT | Tool | 3.173 | 1.703 | 5.465e-17 | 4.919e-16 | Yes |
| context_awareness | Mistral | Qwen | 3.127 | 3.260 | 0.1881 | 0.5643 | No |
| context_awareness | Mistral | Tool | 3.127 | 1.703 | 1.11e-15 | 7.771e-15 | Yes |
| context_awareness | Qwen | Tool | 3.260 | 1.703 | 4.387e-16 | 3.51e-15 | Yes |

## Spearman Sensitivity: Automated Metrics vs. Judge-Rubric Points

### vs. BERT F1

| Model | accuracy | adequacy | clarity | conciseness | context_awareness |
|---|---|---|---|---|---|
| Claude | -0.0591 | 0.2146 | -0.0197 | 0.2417 | -0.1172 |
| GPT | 0.0724 | -0.1009 | -0.1094 | 0.0665 | -0.0040 |
| Mistral | 0.0231 | -0.0758 | -0.1029 | 0.0074 | -0.0217 |
| Qwen | -0.1117 | -0.1976 | -0.0584 | -0.0546 | 0.0427 |
| Tool | 0.4077 | 0.3371 | 0.4220 | 0.2596 | 0.2099 |

### vs. Cosine Similarity

| Model | accuracy | adequacy | clarity | conciseness | context_awareness |
|---|---|---|---|---|---|
| Claude | 0.0283 | 0.0254 | -0.0381 | 0.0484 | -0.1140 |
| GPT | 0.0737 | 0.1109 | 0.1006 | 0.0847 | 0.1404 |
| Mistral | 0.0725 | -0.0457 | -0.0038 | -0.1605 | 0.1399 |
| Qwen | 0.0049 | -0.0739 | -0.0055 | -0.0034 | -0.0265 |
| Tool | 0.3587 | 0.2355 | 0.3611 | 0.2750 | 0.1398 |
