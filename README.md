# Explainable Detection of Code-Mixed SMS and UPI Fraud Messages Using Multilingual Transformers

This research prototype classifies SMS and payment-related messages as legitimate, suspicious, or fraudulent. It also estimates the probability of fraud, predicts one or more fraud tactics, and explains its decision with highlighted words and structured security signals.

## Contextual model for payment alerts

This profile fine-tunes XLM-R's final encoder block and classifier on message text. It uses the published benchmark, a separate set of historical Indian banking alerts, and authored contrasts between completed transactions or safety reminders and phishing requests. The scorer uses the token sequence. The API keeps masked message text and LIME explanations.

Start the API with the trained checkpoint. XLM-R's pretrained weights are loaded from the Hugging Face cache or downloaded on first use.

```sh
FRAUD_CONTEXT_DIR=models/context python -m uvicorn fraud.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

In a second terminal, activate the same environment and run `python -m streamlit run dashboard.py`.

To reproduce training, run the public dataset build and the context trainer. The trainer downloads and SHA-256 verifies the pinned banking workbook. The public banking data includes historical `ham` and `spam` labels. Raw examples and the workbook stay in the local cache.

```sh
python -m pip install 'xlrd>=2,<3'
python -m fraud.public_data --cache artifacts/public
python -m fraud.context_train --data artifacts/public/benchmark.json --output artifacts/context --report artifacts/context/results.json
```

Use `--checkpoint` for a local pretrained XLM-R directory and `--baseline artifacts/public/heads.joblib` to compare against the prior India-adapted hybrid. See [contextual evaluation](reports/CONTEXT_RESULTS.md) and the [historical Indian SMS corpus mirror](https://github.com/shshnk158/Multilingual-SMS-spam-detection-using-RNN/tree/7d9fcdb9260c67e489a443ef0154a3bac936e489).

## Public SMS benchmark

The primary benchmark trains from published messages and uses the original **ham**, **spam**, and **smishing** labels. It evaluates a character/word TF-IDF classifier, frozen MuRIL and XLM-R with trained scoring heads, and calibrated lexical–transformer ensembles. It uses roughly 600, 1,800, and 3,408 training messages and one fixed holdout of 1,128 messages from 1,072 template groups.

The Mendeley corpus supplies the three-way benchmark. A disjoint India-linked subset of the ACM IMC 2025 dataset supplies out-of-source positive examples. The IMC subset tests smishing recall. Its labels do not cover benign traffic, a complete UPI taxonomy, or code-mixed language annotations. A separate adaptation experiment adds India-linked training campaigns and measures transfer on a disjoint campaign holdout.

See [Public benchmark results](reports/PUBLIC_RESULTS.md) for the learning curve, false positives, and transfer results.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m fraud.public_data --cache artifacts/public
python -m fraud.embeddings --model xlmr --data artifacts/public/benchmark.json --output artifacts/public/xlmr.npz
python -m fraud.embeddings --model muril --data artifacts/public/benchmark.json --output artifacts/public/muril.npz
python -m fraud.public_benchmark --data artifacts/public/benchmark.json \
  --embedding artifacts/public/xlmr.npz --embedding artifacts/public/muril.npz \
  --report reports/public_benchmark.json --artifact artifacts/public/heads.joblib
python -m pytest -q
```

The public benchmark API offers the three corpus labels with LIME highlights and calibrated smishing scores. Set `FRAUD_PUBLIC_VARIANT=india` for the India-adapted model. Select a fitted profile with `FRAUD_PUBLIC_PROFILE`. Use `FRAUD_PUBLIC_CHECKPOINT` for a local pretrained encoder, and load only a trusted, locally produced head artifact.

```sh
FRAUD_PUBLIC_ARTIFACT=artifacts/public/heads.joblib FRAUD_PUBLIC_PROFILE=hybrid_xlmr \
  uvicorn fraud.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

See [Mishra and Soni (2022)](https://doi.org/10.17632/f45bkkt8pr.1) and [Agarwal et al. (2025)](https://doi.org/10.1145/3730567.3764431) for corpus provenance. Both sources are licensed CC BY 4.0. The downloader pins source revisions and SHA-256 digests. Keep message caches and trained heads under the Git-ignored `artifacts/` directory.

## Original tactic-label prototype

The following sections document the original three-status, eight-tactic prototype. Its synthetic examples are retained as a reproducible demonstration of the tactic head. The public corpus cannot validate those eight tactic labels.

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
