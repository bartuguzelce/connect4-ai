# 4. Data

<!-- Author: Bartu. Every number below comes from results/e0_data_audit.csv unless another CSV is named.
     Re-generate with: python experiments/exp0_data_audit.py -->

We train and test on one Kaggle file, `C4_dataset_evaluated.csv`, with 9,999,999 scored positions. We chose it by checking its labels, not its size. Where the side to move can win with its next move, the correct label is known without a solver: this file has the right sign in 99.99 % of such positions, while the smaller 1M "scored" file has the wrong sign in 9.9 % and 16.7 % of them (first or second player to move) and repeats 26.4 % of its boards. A third file (`tbrewer/connect-4`) records finished games (96.5 % of its boards already contain four in a row), not the UCI 8-ply set its page refers to. All checks are scripted (`experiments/exp0_data_audit.py`) and the format findings are locked in unit tests (`tests/test_data.py`).

## 4.1 Format and target

The file stores a board as 42 columns with values +1, −1 and 0 but does not document their order or the point of view of the score, so we tested both. Reading the first column as the top-left cell leaves no piece floating above an empty cell, while the bottom-left reading does so in 99.96 % of boards: cells run row by row from the top, as in the Kaggle ConnectX environment. On boards that already contain four in a row, the sign of the score matches the winner in 100 % of cases when read from the first player's view, so the scores are absolute rather than relative to the side to move.

The search engine scores finished games itself, so we removed the 10 % terminal boards, leaving 8,999,999 positions. Each position is described from the side to move, and the target is *win* if that player's score is positive and *loss* otherwise. 72.4 % of the positions are wins, so a model that always predicts *win* is already 72 % accurate; we therefore compare models by ROC-AUC (Section 7.2).

## 4.2 Mirror symmetry and the single test set

A position and its left–right mirror image have the same value (Figure 1). The data contain 619,794 such pairs, covering 13.8 % of the positions. A random split would test a model on the mirror image of a training position, a form of data leakage (Week 7). Every split, cross-validation fold and early-stopping split therefore keeps a position and its mirror in one group (8,380,205 groups), just as all images of one patient stay in one partition (Week 11). One test set of 200,000 groups (214,876 positions) is held out before any model selection and used once, for the final models; all tuning uses the remaining 8,785,123 positions.

![Figure 1](../results/figures/f_data_mirror_pair.png)

**Figure 1.** A position from the data and its mirror image. Both have the same true game value and always share a split; their scores in the data differ slightly (−0.733 and −0.837), because the labels are estimates.

## 4.3 Limitations of the labels

- **The scores are estimates, not exact values.** The two scores of a mirror pair differ by 0.069 on average and have opposite signs in 4.4 % of the pairs, which a perfect solver would never produce. This label noise limits the error any model can reach (Section 7.2).
- **The data over-represent easy tactics.** In 41 % of the positions the side to move can win immediately. Every model handles these, and positions met in real games may be harder than the test set suggests (Section 8).
