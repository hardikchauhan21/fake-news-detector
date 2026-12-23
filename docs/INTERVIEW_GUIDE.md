# Interview guide

## 30 seconds

> My first fake news detector scored 99%, and I didn't trust it. I found that every real article in the dataset came from Reuters, so a rule that only looks for the word "Reuters" scores 99.6%. When I tested that kind of model on headlines from other fact-checkers, it did no better than a coin flip on one of them. So I rebuilt it on fact-checked headlines, tested only on news outlets it had never seen, and got a ROC-AUC of 0.86. It also says "uncertain" when it isn't sure.

## Two minutes

1. **Problem.** Rank headlines so that a human fact-checker sees the most suspicious ones first.
2. **Discovery.** The model's top "real" words were "reuters", "said" and weekday names. Those describe a writing style, not truth.
3. **Proof.** One-word rule: 99.6%. ISOT headline model on GossipCop: 0.46 ROC-AUC.
4. **Fix.** New data (FakeNewsNet), and cross-validation grouped by publisher so an outlet is never in both train and test.
5. **Result.** 0.858 ROC-AUC, 84% accuracy against a 77% baseline.
6. **Product.** FastAPI service, calibrated probabilities, an "uncertain" answer, word-level explanations, metrics, Docker and CI.

## Questions to expect

**Why is 84% better than 99%?**
Because 84% was measured on outlets the model had never seen. The 99% measured whether it could recognise Reuters.

**What is data leakage?**
Information in training that you won't have in real use, or that gives the answer away. Here the outlet's name did that.

**Why group by publisher?**
Headlines from one site share a style and usually a label. With random folds, the model can score by recognising the site. In this data the gap was small (0.867 random, 0.858 grouped), which is a good sign, but you only know that after testing.

**Why not BERT?**
I would need to show it beats this baseline on the same publisher-held-out test. The linear model runs on a CPU, and its explanations are exact. BERT is the natural next experiment.

**What does ROC-AUC 0.86 mean?**
Pick one fake and one real headline at random. The model gives the fake one a higher score 86% of the time.

**What is calibration?**
If the model says 70% for many headlines, about 70% of them should be fake. I fit a small logistic regression on scores for headlines the model had not trained on (Platt scaling). Average error is about 1 point overall, but 18 points on PolitiFact.

**Why did you drop LIME?**
LIME approximates a model by sampling around one input. For a linear model you can read the exact effect: word weight times TF-IDF value. A test checks that the effects add up to the score.

**Why only 32% recall on fakes?**
That is at the 0.7 threshold, chosen so that "likely fake" is right 83% of the time. Lowering it to 0.5 raises recall to 49% and lowers precision to 74%. The right point depends on what a false accusation costs.

**What would you do next?**
More political headlines, since that is the weakest area. Then a transformer on the same test, and monitoring for drift as news topics change.

## Be ready to admit

- It reads wording, not facts. Checking facts needs evidence retrieval.
- It is much weaker on politics (66% accuracy) than on celebrity news (85%).
- The threshold and the results come from the same cross-validation, so the 89% figure for answered headlines may be slightly optimistic.

## Resume bullets

- Found that a 99%-accurate fake news model relied on source leakage: a one-word rule matched it, and a headline model trained on the same data fell to 0.46 ROC-AUC on another fact-checker's headlines.
- Rebuilt it on 21.6K fact-checked headlines with publisher-held-out validation (0.86 ROC-AUC across 2,269 publishers), calibrated probabilities and an "uncertain" option.
- Served it with FastAPI, Docker, Prometheus metrics, CI and 34 automated tests.
