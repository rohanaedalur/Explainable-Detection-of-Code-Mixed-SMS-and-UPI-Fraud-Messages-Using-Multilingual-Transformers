# Experiment results

The train, calibration, and test splits contain 52, 24, and 43 synthetic messages, respectively. Each template and its amount variants appear in one split. The test set contains 21 templates and 17 legitimate, 9 suspicious, and 17 fraudulent messages.

The two pretrained transformers ran on CPU for four epochs with one unfrozen encoder layer, a batch size of eight, a learning rate of 0.0003, and seed 42. The temperature and decision threshold were estimated on the calibration split, with a target fraud recall of at least 90%. Baselines use their native decision rules.

| Method | Accuracy | Macro F1 | Fraud precision | Fraud recall | Tactic micro F1 |
|---|---:|---:|---:|---:|---:|
| Rules | 0.488 | 0.367 | 1.000 | 0.176 | — |
| Character TF-IDF + linear SVM | 0.767 | 0.743 | 0.773 | 1.000 | — |
| Byte BiLSTM | 0.349 | 0.278 | 0.438 | 0.412 | — |
| MuRIL | 0.628 | 0.474 | 0.515 | 1.000 | 0.221 |
| XLM-R | 0.535 | 0.477 | 0.459 | 1.000 | 0.298 |

TF-IDF + SVM had the highest accuracy and macro F1. Both transformers caught 17 of 17 fraudulent messages. MuRIL flagged 16 of 26 legitimate or suspicious messages as fraud and correctly identified none of the nine suspicious messages. XLM-R flagged 20 of 26 non-fraudulent messages as fraud. Tactic predictions were weak for both models.

## Calibration

| Model | Fraud threshold | Brier before | Brier after | Expected calibration error after |
|---|---:|---:|---:|---:|
| MuRIL | 0.249 | 0.230 | 0.181 | 0.084 |
| XLM-R | 0.495 | 0.291 | 0.243 | 0.251 |

Lower Brier scores indicate better probability estimates on these examples. The small calibration set and authored class proportions limit any real-world interpretation of the probability estimates.

## Language results

| Test subset | Messages | Templates | SVM macro F1 | MuRIL macro F1 | XLM-R macro F1 |
|---|---:|---:|---:|---:|---:|
| en | 5 | 3 | 0.619 | 0.556 | 0.467 |
| hi-Deva | 5 | 3 | 1.000 | 0.250 | 0.619 |
| hi-Latn | 5 | 3 | 0.286 | 0.619 | 0.250 |
| kn | 7 | 3 | 0.556 | 0.200 | 0.200 |
| ml | 7 | 3 | 0.467 | 0.619 | 0.200 |
| ta | 5 | 3 | 0.556 | 0.111 | 0.467 |
| te | 9 | 3 | 1.000 | 0.556 | 0.556 |

The test provides three templates per language subset. Amount variants contribute correlated predictions. Per-language scores are descriptive given the small sample. The raw reports include confusion matrices and breakdowns by script and detected code-mixing.

- [Baseline metrics](baselines.json)
- [MuRIL metrics](muril.json)
- [XLM-R metrics](xlmr.json)

## Software verification

- All 14 pytest checks passed. The suite exercised normalization, identifier masking, script cues, split leakage, calibration, LIME evidence offsets, HTTP validation, reviewer access, checkpoint round-tripping, and inference through both trained checkpoints.
- Headless Chromium exercised the live Streamlit dashboard against the trained MuRIL API. The check covered empty input, classification, masked URLs, evidence highlights, and code-mixing feedback.
