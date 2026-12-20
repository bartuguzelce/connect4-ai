## 7.1 Search efficiency (E1, RQ1)

<!-- Author: Ataberk. DRAFT written with Claude, to be revised by Ataberk before merge.
     The interpretation is a first proposal for the team to discuss.
     Numbers: results/e1_summary.csv (means over 50 positions); per search: results/e1_nodes.csv.
     Figure: results/figures/f1_search_nodes.png. Table and figure numbers are provisional. -->

**Table [E1].** Mean nodes visited per move over 50 random positions (results/e1_summary.csv). Minimax was run to depth 5 only.

| Depth | Minimax | Alpha-beta (columns 0–6) | Alpha-beta + centre-out ordering |
|---|---|---|---|
| 1 | 8 | 8 | 8 |
| 2 | 56 | 35 | 27 |
| 3 | 383 | 174 | 114 |
| 4 | 2,601 | 693 | 347 |
| 5 | 17,452 | 3,047 | 1,349 |
| 6 | — | 11,377 | 4,135 |
| 7 | — | 45,226 | 15,717 |

![Figure F1](../results/figures/f1_search_nodes.png)

**Figure [F1].** Nodes (left) and time (right) per move against depth, log scale, heuristic evaluator.

In all 50 positions and at every depth the three searches returned the same value, so the savings come at no cost in play. At depth 5, plain alpha-beta visits 17.5 % of the nodes of minimax and alpha-beta with ordering 7.7 %; at depth 7 ordering alone reduces alpha-beta to 34.8 %. On the log scale the lines grow at different rates, so the gap widens with every ply, as the best case of Section 3 predicts, although a fixed centre-out order stays well above it. Time falls in the same proportion as nodes, and the gain shows up as depth: alpha-beta with ordering searches 7 plies in 0.21 s on average, faster than minimax searches 5 plies (0.28 s). This is why every tournament agent uses alpha-beta with ordering.

**Limits.** E1 uses one evaluator and positions from random play, which may differ from positions in real games; another evaluator would give other cutoffs and a different time per node. Times are from one machine and are relative, not absolute.
