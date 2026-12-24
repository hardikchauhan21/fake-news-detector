# Interview guide

## 30 seconds

> My first fake news detector scored 99%, and I didn't trust it. Every real article in the dataset came from Reuters, so a rule that only looks for the word "Reuters" scores 99.6%. I rebuilt it on fact-checked headlines and tested it only on news outlets it had never seen. Then I measured where it was weak, politics and celebrity names, and trained a language model aimed at those two. Accuracy on political headlines went from 66% to 79%.

## Two minutes

1. **Problem.** Rank headlines so that a human fact-checker sees the most suspicious ones first.
2. **Discovery.** The model's top "real" words were "reuters", "said" and weekday names. Those describe a writing style, not truth.
3. **Proof.** One-word rule: 99.6%. ISOT headline model on GossipCop: 0.46 ROC-AUC.
4. **Fix.** New data (FakeNewsNet), and cross-validation grouped by publisher so an outlet is never in both train and test.
5. **Second round.** Word counts were weak on politics (66%) and leaned on names: swapping celebrity names flipped 16% of answers. I fine-tuned DistilRoBERTa with more political headlines and randomly swapped names.
6. **Result.** Averaging both models gives 0.880 ROC-AUC (0.858 before) and 86% accuracy against a 77% baseline.
7. **Product.** The language model is shrunk to an 8-bit ONNX file, so serving needs no PyTorch. FastAPI, calibrated probabilities, an "uncertain" answer, word-level explanations, metrics, Docker and CI.

## Questions to expect

**Why is 86% better than 99%?**
Because 86% was measured on outlets the model had never seen. The 99% measured whether it could recognise Reuters.

**What is data leakage?**
Information in training that you won't have in real use, or that gives the answer away. Here the outlet's name did that.

**Why group by publisher?**
Headlines from one site share a style and usually a label. With random folds, the model can score by recognising the site. In this data the gap was small (0.867 random, 0.858 grouped), which is a good sign, but you only know that after testing.

**Did the language model help?**
Not by itself: 0.850 ROC-AUC against 0.858 for word counts. It was much better on politics (0.901 against 0.778) and slightly worse on celebrity news. The two make different mistakes, so I averaged their scores and got 0.880. I would not have seen this with only one overall number.

**How did you train on a laptop-class CPU?**
The word embeddings stay frozen, and training uses 16-bit numbers and batches of similar-length headlines. One round takes about seven minutes.

**How did you test for name bias?**
I kept each headline and replaced the people in it with other celebrities. A fair model gives the same answer. Word counts changed 16.3% of answers, the language model 6.7%, and the average 12.3%. This is called a counterfactual test.

**Can you remove the name bias?**
Nearly. With names hidden from the word counts, only 5.0% of answers flip, but ROC-AUC falls from 0.880 to 0.856. Names do help the score, because gossip sites write about the same people. I serve the accurate version because it only ranks headlines for a human. If it judged people, I would serve the other one.

**What does ROC-AUC 0.88 mean?**
Pick one fake and one real headline at random. The model gives the fake one a higher score 88% of the time.

**What is calibration?**
If the model says 70% for many headlines, about 70% of them should be fake. I fit a small logistic regression on scores for headlines the model had not trained on (Platt scaling). Average error is about 1 point overall. On political headlines it was 18 points and is now 11.

**How do you explain an answer?**
I leave out one word at a time and measure how much the score changes. It works for any model. Its limit is that it misses words that only matter together.

**Why only 40% recall on fakes?**
That is at the 0.7 threshold, chosen so that "likely fake" is right 85% of the time. Lowering it finds more fakes and accuses more real headlines. The right point depends on what a false accusation costs.

**What would you do next?**
More political headlines, since there are only 921 to test on. Then add monitoring for drift as news topics change.

## Be ready to admit

- It reads wording, not facts. Checking facts needs evidence retrieval.
- It is weaker on politics (79% accuracy) than on celebrity news (86%).
- Swapping names still flips 1 in 8 answers.
- It misses 60% of fakes at the default setting.
- The threshold and the results come from the same cross-validation, so the 90% figure for answered headlines may be slightly optimistic.

## Resume bullets

- Found that a 99%-accurate fake news model relied on source leakage: a one-word rule matched it, and a headline model trained on the same data fell to 0.46 ROC-AUC on another fact-checker's headlines.
- Rebuilt it on 21.6K fact-checked headlines with publisher-held-out validation (2,269 publishers), then combined a fine-tuned DistilRoBERTa with word counts: 0.88 ROC-AUC, and accuracy on political headlines up from 66% to 79%.
- Built a counterfactual test for name bias; training with swapped names cut the language model's flipped answers to 6.7%, against 16.3% for the word-count model.
- Served it with FastAPI, 8-bit ONNX, Docker, Prometheus metrics, CI and 44 automated tests.
