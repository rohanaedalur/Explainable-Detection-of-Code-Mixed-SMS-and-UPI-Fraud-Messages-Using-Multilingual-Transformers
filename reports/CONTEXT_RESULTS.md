# Contextual model evaluation

The prior India-adapted hybrid scored the reported completed-payment alert at 84.6% and classified it as smishing. The context model scored it at 6.1% and classified it as ham. The reported example was reserved for regression testing.

## Method

XLM-R's final encoder block and classification head were fine-tuned for 2 epochs. The scorer uses the normalized, masked token sequence. The training data contained 900 Mendeley messages, 221 India-linked IMC reports, 438 historical Indian financial messages, and 30 authored contrasts repeated 4 times. The contrasts cover completed payments, security reminders, and requests to approve a transfer or disclose credentials.

The banking cohort uses the revised Indian SMS workbook at the pinned repository revision. Cohort selection uses finance terms. Their purpose is to find relevant benchmark examples. Template components shared with either public benchmark source were excluded before the banking group split. The workbook retains its published ham and spam annotations.

The model temperature was fitted on the combined Mendeley and historical banking calibration splits. The cutoff of 0.871 was selected on calibration to keep the smishing false-positive rate at or below 1% across the combined negatives and avoid false flags on four separate authored benign calibration cases. There is no requirement that the same rate hold on evaluation data.

## Model comparison

| Measurement | Prior India-adapted hybrid | Contextual XLM-R |
|---|---:|---:|
| Smishing score on the reported completed-payment alert | 84.6% | 6.1% |
| False smishing flags among 270 held-out historical ham messages | 268 | 0 |
| False smishing flags among 12 held-out historical spam messages | 11 | 0 |
| False smishing flags across eight authored benign regressions | 4 | 1 |
| Smishing catches across eight authored phishing regressions | 5 | 8 |
| Mendeley test macro F1 | 0.891 | 0.770 |
| Mendeley test smishing precision | 85.1% | 75.6% |
| Mendeley test smishing recall | 86.3% | 46.6% |
| Recall across 882 India-linked smishing reports | 98.2% | 95.0% |

The historical financial holdout contains 282 messages from 56 template groups. The IMC holdout contains reported phishing only. The authored examples are targeted regression checks, and results on them do not establish accuracy across live Indian payment SMS.

All 21 automated tests passed. The API smoke test loaded the trained checkpoint and verified the reported alert, a phishing regression, and that LIME offsets match the displayed masked text.

[Aggregate results](context.json) · [Historical workbook source](https://github.com/shshnk158/Multilingual-SMS-spam-detection-using-RNN/tree/7d9fcdb9260c67e489a443ef0154a3bac936e489) · [Mendeley corpus](https://doi.org/10.17632/f45bkkt8pr.1) · [IMC corpus](https://doi.org/10.1145/3730567.3764431)
