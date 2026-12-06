# Public SMS benchmark results

The original prototype trained on 52 authored messages and used a recall-first threshold. On its small test, the transformer cutoffs caught all fraudulent messages and mislabeled 16 to 20 of 26 other messages as fraud. The experiment below uses published corpora, template-group holdouts, and a precision-aware calibration objective.

## Dataset and split

| Source and split | Messages | Template groups |
|---|---:|---:|
| Mendeley training | 3,408 | 3,220 |
| Mendeley calibration | 1,129 | 1,074 |
| Mendeley test | 1,128 | 1,072 |
| India-linked IMC transfer test | 2,438 | 1,333 |

The main holdout has 969 ham, 86 spam, and 73 smishing messages. The source uses the labels ham, spam, and smishing. The build masks common identifiers, canonicalizes case, punctuation and digit runs, connects texts with character 4–5-gram cosine similarity at least 0.85 and length ratio at least 0.65, and partitions complete connected components. It removes 168 exact duplicates and 138 rows in conflicting-label clusters from the main corpus. The transfer set excludes groups that overlap the main corpus.

## Training set scaling

The same Mendeley test set is used at each size. Nested samples retain complete template groups and approximate the training class proportions. A separate calibration set fits each model's temperature and ensemble weight. The operating threshold maximizes smishing F1 subject to at least 85% calibration precision where feasible.

| Model | Macro F1 with 602 messages | Macro F1 with 1,800 | Macro F1 with 3,408 |
|---|---:|---:|---:|
| Character and word TF-IDF | 0.807 | 0.844 | 0.895 |
| MuRIL | 0.779 | 0.867 | 0.855 |
| XLM-R | 0.770 | 0.861 | 0.871 |
| TF-IDF + MuRIL | 0.832 | 0.892 | 0.909 |
| TF-IDF + XLM-R | 0.835 | 0.853 | 0.909 |

## Full training set

| Model | Accuracy | Macro F1 and 95% CI | Smishing precision | Smishing recall | Smishing average precision | Smishing Brier |
|---|---:|---:|---:|---:|---:|---:|
| Character and word TF-IDF | 97.0% | 0.895 (0.854–0.928) | 91.3% | 86.3% | 0.955 | 0.011 |
| MuRIL | 96.0% | 0.855 (0.808–0.896) | 81.9% | 80.8% | 0.907 | 0.016 |
| XLM-R | 96.7% | 0.871 (0.827–0.916) | 79.7% | 86.3% | 0.908 | 0.018 |
| TF-IDF + MuRIL | 97.6% | 0.909 (0.870–0.941) | 89.0% | 89.0% | 0.956 | 0.011 |
| TF-IDF + XLM-R | 97.6% | 0.909 (0.872–0.940) | 90.1% | 87.7% | 0.946 | 0.012 |

Intervals resample complete test template groups in 400 bootstrap replicates. MuRIL and XLM-R were frozen. Their scoring heads learn from attention-mask mean-pooled representations and six structured security features. TF-IDF uses character and word n-grams. Ensembles combine calibrated lexical and transformer probabilities.

The paired 95% intervals for macro F1 against TF-IDF span zero for both hybrids. They are approximately −0.007 to +0.033 for the MuRIL hybrid and −0.011 to +0.037 for the XLM-R hybrid.

## India-linked transfer and adaptation

The source links these messages to India through sender network metadata or the Hindi language label. The external set contains labeled smishing reports only. Recall measures coverage on those reports. The subtype and language tags come from the publisher, and UPI/BHIM subsets use explicit keyword mentions.

| Model | Recall across all 2,438 reports | Template-weighted recall | Hindi recall on 156 messages |
|---|---:|---:|---:|
| Character and word TF-IDF | 73.6% | 64.6% | 9.0% |
| MuRIL | 83.1% | 76.9% | 59.6% |
| XLM-R | 87.0% | 79.3% | 51.3% |
| TF-IDF + MuRIL | 83.3% | 74.1% | 26.9% |
| TF-IDF + XLM-R | 80.4% | 70.4% | 14.1% |

The adaptation run adds 966 India-linked messages to Mendeley training for 4,374 total and adds 590 positive reports to calibration. The comparison uses the same 882 India-linked messages in 530 held-out template groups, including 56 Hindi messages across 47 groups. The Mendeley holdout remains fixed for a check on precision and false alarms.

The adaptation holdout includes 39 messages flagged by the code-mixing heuristic across 31 groups. The adapted MuRIL hybrid caught 38 and the adapted XLM-R hybrid caught 39. The heuristic excludes masked identifiers and uses script and vocabulary cues. The corpus has no human-verified code-mixing annotations.

| Model | Transfer recall before | Transfer recall after | Hindi recall before | Hindi recall after | Mendeley precision after |
|---|---:|---:|---:|---:|---:|
| Character and word TF-IDF | 75.3% | 96.5% | 14.3% | 87.5% | 91.2% |
| MuRIL | 79.6% | 96.8% | 64.3% | 94.6% | 83.3% |
| XLM-R | 86.3% | 98.6% | 58.9% | 100.0% | 72.7% |
| TF-IDF + MuRIL | 83.2% | 98.9% | 30.4% | 96.4% | 87.5% |
| TF-IDF + XLM-R | 80.4% | 98.2% | 14.3% | 96.4% | 85.1% |

The wider India-linked holdout contains nine messages with an explicit UPI or BHIM mention in eight groups. Six are in the adaptation holdout. That sample is too small for a reliable UPI-specific score. The corpora do not establish false-positive rates for legitimate Indian payment messages, verified code-mixed performance, or the original eight fraud-tactic labels.

## Reproducibility

- [Source manifest](public_manifest.json) and [raw aggregate results](public_benchmark.json)
- [Mendeley SMS Phishing Dataset](https://doi.org/10.17632/f45bkkt8pr.1)
- [ACM IMC 2025 smishing dataset](https://github.com/reportsmishing/Smishing-Dataset-IMC25)

## Verification

- All 18 automated tests passed.
- Rebuilding the dataset produced byte-identical benchmark rows and split counts.
- Exported MuRIL and XLM-R heads reproduced cached scores on held-out examples for both variants.
- Headless Chromium verified the live India-adapted XLM-R dashboard, including prediction, identifier masking, and LIME evidence highlighting.
