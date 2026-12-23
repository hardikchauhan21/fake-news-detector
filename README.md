# Fake News Detector

Scores a news headline by how much its wording resembles headlines that fact-checkers rated fake, and shows which words drove the score. It says "uncertain" when it isn't confident.

The first version of this project reported 99% accuracy. This version shows why that number was misleading, replaces the model, and measures it on news outlets it has never seen.

![Performance falls from 1.00 in the original test to 0.46 on GossipCop headlines; the new model reaches 0.86 on unseen publishers](docs/results.png)

## What went wrong with 99%

The Kaggle dataset (ISOT) takes every real article from Reuters and every fake one from other sites.

| Check | Result |
| --- | --- |
| Accuracy of a one-word rule: "contains `(Reuters)`, so it's real" | 99.6% |
| Accuracy of a TF-IDF model on the original random split | 99.3% |
| Same, after removing duplicates and source clues | 98.3% |
| ROC-AUC of an ISOT headline model on ISOT headlines | 0.99 |
| ROC-AUC of that model on PolitiFact headlines | 0.71 |
| ROC-AUC of that model on GossipCop headlines | 0.46 (worse than a coin flip) |

Cleaning the text did not fix it. The model had learned how Reuters writes, not what fake news looks like.

## Results of the new model

Trained on 21,588 fact-checked headlines from [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet). Tested with 5-fold cross-validation in which **no publisher appears in both training and test**, on the 21,260 headlines whose publisher is known (2,269 publishers).

| | New model | Always answer "real" |
| --- | --- | --- |
| ROC-AUC | **0.858** (95% interval 0.842 to 0.874) | 0.500 |
| Accuracy | 84.1% | 76.8% |
| Balanced accuracy | 71.8% | 50.0% |
| Calibration error | 0.009 | |

With the "uncertain" option at the default threshold of 0.7, it answers 83% of headlines and is right on 89% of those. When it says "likely fake" it is right 83% of the time, but it catches only 32% of all fakes. That trade-off is deliberate: a false accusation costs more than an "uncertain".

All numbers come from [`reports/metrics.json`](reports/metrics.json), which `fakenews evaluate` writes.

## Limits

- It judges wording, not truth. A calmly written lie can pass.
- 95% of the training headlines are celebrity news. On the political (PolitiFact) headlines accuracy is only 66% and probabilities are poorly calibrated.
- It doesn't transfer between topics: trained on GossipCop alone, it scores 0.60 ROC-AUC on PolitiFact.
- Names such as "Kanye" carry weight because gossip sites write about the same people, so a true story about them can look suspicious.
- The headlines are in English and mostly from before 2019.

See the [model card](docs/MODEL_CARD.md) for intended use.

## Run it

Needs Python 3.11 or newer. A trained model is included.

```bash
pip install -r requirements.lock && pip install -e . --no-deps
fakenews serve          # web page on http://127.0.0.1:8000, API docs on /docs
fakenews predict "Senate passes budget bill after late night vote"
```

With Docker:

```bash
docker build -t fakenews . && docker run -p 8000:8000 fakenews
```

To reproduce the results, put `Fake.csv` and `True.csv` in `data/isot/` (see [`data/README.md`](data/README.md)), then:

```bash
pip install -e ".[dev]"
fakenews download && fakenews evaluate && fakenews train
```

![The web page, showing a verdict and the words behind it](docs/screenshot.png)

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/predict` | Score one headline: `{"headline": "..."}` |
| `POST /v1/predict/batch` | Score up to 100 headlines |
| `GET /health`, `GET /ready` | Is the process alive; is the model loaded |
| `GET /metrics` | Prometheus counters and latency |

## How it is built

```
headline ─► remove source clues ─► TF-IDF (1-2 words) ─► logistic regression ─► calibration ─► threshold ─► label + words
```

| Path | Purpose |
| --- | --- |
| `src/fakenews/data.py` | Loading, source-clue removal, de-duplication, publisher from URL |
| `src/fakenews/model.py` | Model, calibration, abstention, explanations, hash-checked loading |
| `src/fakenews/evaluate.py` | The dataset audit and every evaluation protocol |
| `src/fakenews/service.py` | FastAPI service |
| `tests/` | 34 tests on synthetic data, no download needed |
| `docs/INTERVIEW_GUIDE.md` | How to explain the project |
| `legacy/` | The first version, kept for comparison |
