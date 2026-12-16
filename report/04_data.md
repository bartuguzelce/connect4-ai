# 4. Data

<!-- Author: Bartu. Every number below comes from results/e0_data_audit.csv unless another CSV is named.
     Re-generate with: python experiments/exp0_data_audit.py -->

We chose the training data by testing the labels, not by size alone. A learned evaluation function can only be as good as the scores it imitates, so every candidate file was checked for its format, its label quality and its hidden dependencies before any model was trained. All checks are scripted (`experiments/exp0_data_audit.py`) and the format findings are locked in unit tests (`tests/test_data.py`).

## 4.1 Sources and selection

Kaggle offers three files of Connect Four positions (Table 1). For the comparison we used a check whose correct answer is known without a solver: when the side to move can complete four in a row with its next move, the position is a win for that side. On such positions the 10M "evaluated" file agrees with this answer in 99.99 % of cases, while the 1M "scored" file gives the wrong sign in 9.9 % (first player to move) and 16.7 % (second player to move) of them, and 26.4 % of its boards are repeated. The third file (`tbrewer/connect-4`) turned out not to be the UCI 8-ply set its page refers to: 96.5 % of its boards already contain four in a row, so it records finished games. We therefore use the 10M evaluated file as the only training and test data.

**Table 1.** Candidate datasets (results/e0_data_audit.csv). Last column: share of positions where the side to move can win immediately but the label says otherwise, with the first / second player to move.

| File | Rows | Label | Repeated boards | Label sign wrong on one-move wins |
|---|---|---|---|---|
| `C4_dataset_evaluated.csv` (used) | 9,999,999 | score in [−1, 1], 4 decimals | 0 % | 0.007 % / 0.005 % |
| `connect4_dataset_scored.csv` | 999,999 | score in [−1, 1], 2 decimals | 26.4 % | 9.9 % / 16.7 % |
| `c4_game_database.csv` (tbrewer) | 376,640 | {−1, 0, +1} | 0 % | — (96.5 % finished games) |

## 4.2 Verifying the format

The file stores each board as 42 columns `pos_01 … pos_42` with values +1, −1 and 0, but does not document their order or the point of view of the score. We verified both instead of assuming them:

- **Cell order (gravity test).** Pieces cannot float in Connect Four. Reading `pos_01` as the top-left cell gives 0 % boards with a piece above an empty cell; reading it as the bottom-left cell gives 99.96 %. The order is therefore row by row from the top, the same as the Kaggle ConnectX environment (`index = 7·row + column`).
- **Move order.** In every board the number of +1 pieces equals or exceeds the number of −1 pieces by one, so +1 always moves first.
- **Score perspective.** On boards that already contain a four, the sign of the score matches the actual winner in 100 % of cases when read from the first player's view. The score is therefore absolute (positive = good for the first player), not relative to the side to move.

`c4.data` converts the boards to the project's representation (an 8-bit 6 × 7 array with 0 = empty, 1 = first player, 2 = second player).

## 4.3 Pre-processing and target

The evaluation function is only called on non-terminal positions (finished games are scored by the search itself), so the 10 % of terminal boards were removed, leaving 8,999,999 positions. Each position is described from the point of view of the side to move: the score is negated when the second player is to move, and the target is binary, *win* if that score is positive and *loss* otherwise. 72.4 % of the positions are wins for the side to move; because of this imbalance, a model that always predicts *win* already reaches 72 % accuracy, which is why we report ROC-AUC and balanced metrics as well (Section 7). The 50 input features (42 cells plus 8 engineered features) are computed by the same function during training and during play (Section 5.3), so no information unavailable at prediction time can enter the model.

## 4.4 Mirror symmetry and the single test set

Connect Four is symmetric under a left–right mirror: a position and its mirror image have the same value (Figure 1). The data contain 619,794 such pairs, covering 13.8 % of the non-terminal positions. A random split would place one half of a pair in training and the other in testing, letting a model be evaluated on a position it has effectively seen (data leakage, Week 7). We therefore assign each position and its mirror to the same group (8,380,205 groups; `data.mirror_group_ids`) and perform every split, cross-validation fold and early-stopping split by group, in the same way as all images of one patient are kept in a single partition (Week 11). The mirror is also the board-game counterpart of a horizontal-flip data augmentation (Week 11); following the rule "split first, augment only the training data", Section 7 measures how much a protocol that augments before splitting would inflate the scores.

One test set of 200,000 mirror groups (214,876 positions) is held out before any model selection (`data.final_split`) and used only once, for the final models. All tuning, cross-validation and validation curves use the remaining pool of 8,785,123 positions. A team review of our code (Section 8) found that an earlier version drew its tuning sample from all positions; after moving the split first, the E2 test ROC-AUC values changed by at most 0.0013 (results/e2_models.csv, before and after).

![Figure 1](../results/figures/f_data_mirror_pair.png)

**Figure 1.** A position from the data and its mirror image. Both have the same game-theoretic value and are always placed in the same split. Their scores in the data differ slightly, which illustrates that the labels are estimates (Section 4.5).

## 4.5 Properties and limitations of the labels

- **The scores are estimates, not exact values.** If they came from a perfect solver, a position and its mirror image would have identical scores. Instead the two scores of a mirror pair differ by 0.069 on average, and in 4.4 % of the pairs they even have opposite signs. This label noise sets a floor on the achievable error: Section 7 shows that the models' errors concentrate on positions with scores near zero.
- **Most labels are confident.** The score distribution is U-shaped: 54.6 % of the positions have |score| > 0.9 and only 5.0 % have |score| ≤ 0.1.
- **The data over-represent tactical positions.** In 41 % of the non-terminal positions the side to move can win immediately. These positions are easy for every model, and an alpha-beta search would detect such wins by itself. The positions met during real play may be distributed differently, which limits how far accuracy on this data predicts playing strength (Section 8).
