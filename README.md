# Fake News Detector

Paste a headline or claim, and it does two things:

1. **Looks for a published fact check** of the same claim among 37,264 from 41 fact-checkers, such as PolitiFact, FACTLY and BBC, and links to it.
2. **Scores the wording** by how much it resembles headlines that fact-checkers rated fake, and shows which words drove the score. It says "uncertain" when it isn't confident.

The first version of this project reported 99% accuracy. This version shows why that number was misleading, replaces the model, and measures it on news outlets it has never seen.

![Performance falls from 1.00 in the original test to 0.46 on GossipCop headlines; version 3 reaches 0.88 on unseen publishers](docs/results.png)

## New in version 4: has this already been fact-checked?

Versions 1 to 3 judged only the wording, so a calmly written lie could pass. Version 4 searches for evidence. The hard part is not finding similar text. It is knowing when two texts make *the same claim*, and staying silent when they don't.

I measured it on a public benchmark, [CheckThat! 2022 Task 2A](https://gitlab.com/checkthat_lab/clef2022-checkthat-lab/clef2022-checkthat-lab): 209 test tweets and 14,231 verified claims. All settings came from other tweets, and the test tweets were scored once.

| Search | Right fact check comes first | MAP@5 |
| --- | --- | --- |
| Shared words (BM25) | 73% | 0.784 |
| Shared words + meaning (embeddings) | 87% | 0.894 |
| **Both, then a trained "same claim" model** | **88%** | **0.910** |

For scale: the best system in the competition reached [0.956, and the organisers' keyword baseline 0.818](https://ceur-ws.org/Vol-3180/paper-40.pdf). Mine searches the claim text only, without article titles, because that is all the app's archive has.

The trained model adds little to the ranking. Its real job is deciding when to say nothing:

| With the threshold used in the app | Test tweets |
| --- | --- |
| Shows the right fact check first | 65% |
| Shows a wrong one first | 2% |
| Shows nothing, although one exists | 33% |
| Shows something after the right one was removed from the archive | 5% |

On 120 real headlines from FakeNewsNet, it showed a fact check for one.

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

## Results of the wording score

Trained on 21,588 fact-checked headlines from [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet). Tested with 5-fold cross-validation in which **no publisher appears in both training and test**, on the 21,260 headlines whose publisher is known (2,269 publishers).

| | Always "real" | Version 2: word counts | Version 3: word counts + language model |
| --- | --- | --- | --- |
| ROC-AUC, all headlines | 0.500 | 0.858 | **0.880** (95% interval 0.863 to 0.894) |
| Accuracy, all headlines | 76.8% | 84.1% | **85.6%** |
| ROC-AUC, political headlines | 0.500 | 0.778 | **0.894** |
| Accuracy, political headlines | 54.3% | 65.8% | **79.2%** |
| Share of fakes it catches, at 0.7 | 0% | 32% | **40%** |
| How often "likely fake" is right, at 0.7 | | 83% | **85%** |

It answers 85% of headlines, says "uncertain" for the rest, and is right on 90% of its answers. It still misses 60% of fakes. That trade-off is deliberate: a false accusation costs more than an "uncertain".

### What changed in version 3

Version 2 had two weak spots: politics, and people's names. I fine-tuned a small language model (DistilRoBERTa) with one change for each.

- **Politics.** Political headlines are 4% of the data, so training draws them four times as often.
- **Names.** Half of the training headlines get their celebrity names swapped for other names, so the model can't learn that a person means "fake".

The language model alone does not beat word counts on all headlines (0.850 against 0.858), but the two make different mistakes. Averaging them beats both.

**The name test.** I swapped the names in 15,244 headlines and counted how often the answer flipped. A fair model would not care who is in the story.

| | Answers that flip |
| --- | --- |
| Word counts | 16.3% |
| Language model | **6.7%** |
| Both, as served | 12.3% |
| Both, with names hidden from word counts | **5.0%** |

Hiding names from the word counts nearly removes the bias, but ROC-AUC drops from 0.880 to 0.856. The names do carry signal; the question is whether it is fair to use it. I serve the more accurate version because it only ranks headlines for a human to check. For anything that judges people, I would serve the last one.

Storing the language model in 8 bits costs 0.004 ROC-AUC on held-out publishers (0.870 against 0.874).

All numbers come from [`reports/metrics.json`](reports/metrics.json), [`reports/neural.json`](reports/neural.json) and [`reports/search.json`](reports/search.json).

## Limits

- "No fact check found" does not mean a claim is true. Most claims were never checked.
- The search can confuse a topic with a claim. For the true sentence "India won the T20 World Cup in 2024" it shows three fact checks about other cricket claims. That is why the page shows the matched claim and never turns it into a verdict of its own.
- It was measured on English tweets matched to Snopes-style claims, not on the app's own archive.
- The archive is a copy from 24 December 2026. `scripts/build_search.py archive` renews it.
- The wording score judges style, not truth.
- 96% of the test headlines are celebrity news. Political headlines are better than before but still weaker, and their probabilities are off by about 11 points on average.
- Changing only the names still flips 1 in 8 answers.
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

The language model needs PyTorch and the `distilroberta-base` files (`config.json`, `vocab.json`, `merges.txt`, `pytorch_model.bin`) in a folder:

```bash
pip install -e ".[train]"
python scripts/train_neural.py test --base DIR    # 35 minutes on 4 CPU cores
python scripts/train_neural.py final --base DIR   # 8 minutes; exports the 8-bit model
```

The search models and the archive are included. To make them again, see `python scripts/build_search.py --help`.

The example below shows why version 4 was needed. The claim is false, but it is written like real news, so the wording score alone would have waved it through.

![The web page, showing fact checks, a wording score and the words behind it](docs/screenshot.png)

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/predict` | Fact checks and wording score for one headline: `{"headline": "..."}` |
| `POST /v1/predict/batch` | Score up to 100 headlines |
| `GET /health`, `GET /ready` | Is the process alive; is the model loaded |
| `GET /metrics` | Prometheus counters and latency |

## How it is built

```
headline ─► remove source clues ─┬─► TF-IDF + logistic regression ─┬─► average ─► calibration ─► threshold ─► label
                                 └─► DistilRoBERTa (8-bit ONNX) ───┘
```

```
claim ─┬─► BM25 (shared words) ──────────┬─► best 20 ─► "same claim" cross-encoder ─► threshold ─► up to 3 links, or none
       └─► bge-small (shared meaning) ───┘
```

Anyone can add the ClaimReview tags that feed the archive, and spammers do. So only publishers on [a short list](src/fakenews/data_files/publishers.json) are kept. 42,574 entries from others were dropped, many of them good sources in other languages.

For the explanation, the app leaves out one word at a time and shows how much the score changes. Serving needs no PyTorch.

| Path | Purpose |
| --- | --- |
| `src/fakenews/data.py` | Loading, source-clue removal, de-duplication, publisher from URL |
| `src/fakenews/model.py` | Word-count model, calibration, abstention, hash-checked loading |
| `src/fakenews/neural.py`, `names.py` | Training the language model, and finding and swapping names |
| `src/fakenews/combined.py` | The served model: both models averaged |
| `src/fakenews/evaluate.py` | The dataset audit and every evaluation protocol |
| `src/fakenews/search.py`, `archive.py` | Finding fact checks, and building the archive |
| `scripts/build_search.py` | Training and testing the search |
| `src/fakenews/service.py` | FastAPI service |
| `tests/` | 64 tests on synthetic data, no download needed |
| `docs/INTERVIEW_GUIDE.md` | How to explain the project |
| `legacy/` | The first version, kept for comparison |

## Sources

This repository contains my code and the trained models. The work it builds on:

- **Fact checks.** `models/archive.jsonl.gz` holds claims, ratings and links from the [Data Commons fact-check feed](https://datacommons.org/factcheck/download) (CC BY-NC 4.0, so non-commercial use only). The fact checks belong to their publishers, and every answer links to the original page.
- **Tweets for the search.** [CheckThat! 2022, task 2A](https://gitlab.com/checkthat_lab/clef2022-checkthat-lab/clef2022-checkthat-lab). Not included here.
- **Headlines.** [ISOT](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) and [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet). Not included here.
- **Language models I fine-tuned or converted.** [distilroberta-base](https://huggingface.co/distilbert/distilroberta-base) (Apache 2.0), [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT) and [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache 2.0).

## License

The code is under the [MIT license](LICENSE). The fact-check archive keeps its own terms (CC BY-NC 4.0). The trained models in `models/` learned from third-party data, so use them for research and learning only.

## Credits

Built by [Hardik Chauhan](https://github.com/hardikchauhan21), with help from Claude (Anthropic).
