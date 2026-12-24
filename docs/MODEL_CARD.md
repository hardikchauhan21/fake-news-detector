# Model card

**Model:** the average of two models, with Platt calibration. One is TF-IDF (words and word pairs) with logistic regression. The other is DistilRoBERTa, fine-tuned and stored as 8-bit ONNX. Version 4.0.0.

**Intended use:** teaching, demos, and ranking headlines for a human fact-checker to read first.

**Not for:** removing posts automatically, labelling people or outlets, medical or election decisions, or languages other than English.

**Training data:** 21,588 unique headlines from FakeNewsNet, 24% fake. Labels come from PolitiFact and GossipCop. Headlines carrying both labels were dropped.

**Evaluation:** 5-fold cross-validation grouped by publisher. The interval for ROC-AUC resamples whole publishers, because headlines from one outlet are not independent.

| Subset | Headlines | Accuracy | Balanced accuracy | ROC-AUC | Calibration error |
| --- | --- | --- | --- | --- | --- |
| All | 21,260 | 85.6% | 75.0% | 0.880 | 0.007 |
| GossipCop | 20,339 | 85.9% | 74.8% | 0.878 | 0.008 |
| PolitiFact | 921 | 79.2% | 77.7% | 0.894 | 0.108 |

The calibration for each headline was fitted on other publishers.

**Known risks**

- Probabilities assume about 24% of headlines are fake. Where fakes are rarer, "likely fake" will be wrong more often.
- Names matter more than they should. Swapping the people in a headline for others flips 12.3% of answers.
- Someone who knows the model can avoid the words it looks for.

**Fact-check search:** bge-small-en-v1.5 (unchanged) and ms-marco-MiniLM-L6-v2 (fine-tuned on 999 CheckThat! 2022 tweets), both as 8-bit ONNX. The archive holds 37,264 English claims from the Data Commons ClaimReview feed. Ratings are quoted in the fact-checker's words. The short verdict (false, misleading, true, other) comes from simple rules and is only used for color. It can be wrong for unusual wording.

**Decision not to use ISOT:** adding its headlines to the word-count model lowered ROC-AUC on unseen publishers from 0.858 to 0.798.

**Security:** the model file is a joblib pickle, which can run code when opened. The loader refuses a file whose SHA-256 differs from `models/manifest.json`, or `models/neural.json` for the language model. This catches corruption or a swapped file, not an attacker who can change both.
