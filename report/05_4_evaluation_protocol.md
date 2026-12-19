## 5.4 Evaluation protocol

<!-- 5.4.1 Author: Bartu. 5.4.2 (tournament, E5/E6) is written by Deniz. -->

### 5.4.1 Learned models

- **One test set, used once.** 200,000 mirror groups (214,876 positions) are held out before any model selection (`data.final_split`) and used only to score the final models. A team code review found that an earlier version drew its tuning sample from all positions; the split was moved first and every dependent experiment was re-run.
- **Model selection.** A sample of 1,000,000 pool positions is split 80/20 by mirror group. On the 80 %, a small grid per model is searched with five-fold `GroupKFold`, and the setting with the best mean ROC-AUC is kept; the 20 % gives the held-out comparison of Table 1. The final models are then retrained on the whole pool of 8,785,123 positions.
- **No leakage through symmetry or scaling.** Every split, fold and early-stopping split keeps a position and its mirror image in one group, and feature scaling is fitted on training data only.
- **Metrics.** ROC-AUC is the main metric because alpha-beta only uses the order of leaf values; accuracy, macro-F1, balanced accuracy, Brier score and expected calibration error are reported beside it, against a majority-class baseline. Evaluation time is measured on single positions, as alpha-beta calls the evaluator one leaf at a time.
- **Reproducibility.** Seed 42 everywhere; every number in the report is read from a CSV under `results/`, and each experiment is one command (Appendix B).

### 5.4.2 Tournament

<!-- Deniz: equal depth and equal time runs, 49 two-move openings × both colours, Wilson 95 % intervals, measured depth and time per move (E5, E6). -->
