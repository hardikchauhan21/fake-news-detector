# Data (not committed)

| Path | Source | How to get it |
| --- | --- | --- |
| `isot/Fake.csv`, `isot/True.csv` | [Fake and Real News, Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (ISOT) | Download by hand; needs a Kaggle account |
| `fakenewsnet/*.csv` | [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet) (PolitiFact and GossipCop) | `fakenews download` |

Both are third-party datasets. Check their terms before you redistribute them.

## Fact-check search

- `checkthat/`: the English files of [CheckThat! 2022 Task 2A](https://gitlab.com/checkthat_lab/clef2022-checkthat-lab/clef2022-checkthat-lab) (`CT2022-Task2A-EN-*.tsv`) and the folder `vclaims/` with one JSON file per verified claim.
- `claimreview.json`: downloaded by `python scripts/build_search.py archive` from [Data Commons](https://datacommons.org/factcheck/download).
