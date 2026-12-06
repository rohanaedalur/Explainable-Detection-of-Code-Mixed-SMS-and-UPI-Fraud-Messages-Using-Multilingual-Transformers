# Explainable Detection of Code-Mixed SMS and UPI Fraud Messages Using Multilingual Transformers

This research prototype classifies SMS and payment-related messages as legitimate, suspicious, or fraudulent. It also estimates the probability of fraud, predicts one or more fraud tactics, and explains its decision with highlighted words and structured security signals.

## Design

1. Normalize Unicode and mask common identifiers before tokenization. URL placeholders preserve the presence of a link. All scoring is local and the service does not visit message links.
2. Detect script and code-mixing cues for English, Hindi, Kannada, Tamil, Telugu, and Malayalam. Romanized Indic detection uses a small vocabulary of common cues.
3. Combine a MuRIL or XLM-R message representation with binary features for links, urgency, credential requests, payment instructions, institutional claims, and identifiers.
4. Train separate heads for the three status classes and eight overlapping fraud tactics. Use the calibration split to fit a temperature and select a fraud threshold for a target recall.
5. Use LIME to estimate which words supported the selected status. Independently remove each active structured feature from the model input and measure the change in that status probability. The API returns both kinds of evidence, with spans indexed against the normalized, masked text.

Status probabilities sum to one. If the fraud probability meets the calibrated cutoff, the service predicts fraudulent. Otherwise it chooses the higher-probability status between legitimate and suspicious. Tactics use a separate 0.5 sigmoid cutoff and are returned only for suspicious or fraudulent messages. Tactic scores have no independent calibration.

## Run locally

Requires Python 3.10 or later. Installing the dependencies and downloading the pretrained encoders requires network access. Initial encoder downloads are roughly 1 GB each.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m fraud.train --model muril --layers 1 --epochs 4 --lr 0.0003 --output artifacts/muril --report reports/muril.json
python -m fraud.train --model xlmr --layers 1 --epochs 4 --lr 0.0003 --output artifacts/xlmr --report reports/xlmr.json
python -m fraud.baselines --report reports/baselines.json
python -m pytest -q
```

Omit `--layers` for full fine-tuning on a GPU. Use `--checkpoint` with a local copy of a trusted pretrained encoder to run offline. Trained model checkpoints are local artifacts.

Start the API in one terminal and the dashboard in another.

```sh
FRAUD_MODEL_DIR=artifacts/muril uvicorn fraud.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

```sh
streamlit run dashboard.py
```

```sh
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"Aapka UPI payment successful. OTP share mat karein."}'
```

The API accepts messages up to 1,000 characters. Set `"explain": false` to skip LIME and feature ablation. The transformer uses a configurable subword limit of 128 by default. Structured features can inspect the full normalized message.

Set `FRAUD_REVIEW_TOKEN` to enable reviewer feedback. Authorized reviewers can POST `{"predicted":"fraudulent","reviewed":"suspicious"}` to `/feedback` and GET the aggregate counts using an `Authorization: Bearer …` header. Feedback stays in process memory and contains only label pairs.

## Data and evaluation

The presentation supplies example messages and design requirements. The `data/templates.txt` benchmark was authored for this implementation. It includes English, Romanized Hindi, Devanagari Hindi, and code-mixed Kannada, Tamil, Telugu, and Malayalam. Several templates produce amount variants. Splits keep a template and its variants together. Reserved `.invalid` URLs are used for examples. Link masking means the benchmark evaluates link-presence cues, with no domain-reputation evaluation.

To train with a reviewed dataset, pass `--data path/to/messages.csv` to both experiment commands. The CSV fields are `text,label,tactics,language,campaign,split`. Supply the split values `train`, `calibration`, and `test`. Put near-duplicate campaigns into a single split and quote comma-separated tactic labels in CSV. Supported tactic names are `phishing_link`, `fake_kyc`, `cashback_refund`, `impersonation`, `collect_request`, `investment`, `job_scam`, and `other`. Legitimate examples have an empty tactics field. Reviewers should de-identify free-form names and other unusual identifiers before ingest.

Synthetic test results measure behavior on a small set of authored scenarios. Treat the scores and risk probabilities as experimental. Production evaluation needs reviewed real messages, larger per-language samples, and independent validation. The service estimates text risk and leaves payment decisions to the user or an authorized reviewer.

See [Experiment results](reports/RESULTS.md) for the held-out comparison and the JSON reports for language, script, and code-mixing breakdowns.

## References

- Khanuja et al. (2021), [MuRIL](https://arxiv.org/abs/2103.10730)
- Conneau et al. (2020), [XLM-R](https://aclanthology.org/2020.acl-main.747/)
- Ribeiro et al. (2016), [LIME](https://doi.org/10.1145/2939672.2939778)
