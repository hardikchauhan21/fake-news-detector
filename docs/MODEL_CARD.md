# Model card

**Model:** TF-IDF (words and word pairs) with logistic regression and Platt calibration. Version 2.0.0.

**Intended use:** teaching, demos, and ranking headlines for a human fact-checker to read first.

**Not for:** removing posts automatically, labelling people or outlets, medical or election decisions, or languages other than English.

**Training data:** 21,588 unique headlines from FakeNewsNet, 24% fake. Labels come from PolitiFact and GossipCop. Headlines carrying both labels were dropped.

**Evaluation:** 5-fold cross-validation grouped by publisher. The interval for ROC-AUC resamples whole publishers, because headlines from one outlet are not independent.

| Subset | Headlines | Accuracy | Balanced accuracy | ROC-AUC | Calibration error |
| --- | --- | --- | --- | --- | --- |
| All | 21,260 | 84.1% | 71.8% | 0.858 | 0.009 |
| GossipCop | 20,339 | 84.9% | 72.5% | 0.863 | 0.011 |
| PolitiFact | 921 | 65.8% | 63.2% | 0.778 | 0.180 |

**Known risks**

- Probabilities assume about 24% of headlines are fake. Where fakes are rarer, "likely fake" will be wrong more often.
- Names of celebrities who attract gossip push the score towards fake.
- Someone who knows the model can avoid the words it looks for.

**Decision not to use ISOT:** adding its headlines to training lowered ROC-AUC on unseen publishers from 0.858 to 0.798.

**Security:** the model file is a joblib pickle, which can run code when opened. The loader refuses a file whose SHA-256 differs from `models/manifest.json`. This catches corruption or a swapped file, not an attacker who can change both.
