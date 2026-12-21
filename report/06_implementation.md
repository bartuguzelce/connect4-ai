# 6. Implementation

<!-- Author: Ataberk. DRAFT written with Claude, to be revised by Ataberk before merge.
     Figure: results/figures/f_architecture.png (python experiments/fig_architecture.py).
     Figure numbers are provisional; the editor renumbers them. -->

The system is a Python 3.11 package, `c4`, with one module per responsibility, one script per experiment and a `pytest` test suite. This section explains what the parts do and how they fit together; Appendix A has the key code and Appendix B the commands.

![Figure arch](../results/figures/f_architecture.png)

**Figure [arch].** The game loop asks an agent for a move; the agent runs the fixed search engine, which calls one of the interchangeable evaluation functions at its leaves.

**Architecture.** The design follows one rule: the search is fixed and the evaluation function is a parameter (Figure [arch]). Four interfaces, agreed at the start, made this possible and let three people work in parallel:

| Interface | Contract |
|---|---|
| Board (`board.py`) | `np.int8` array of shape (6, 7), row 0 at the top; 0 empty, 1 and 2 the players |
| Evaluation function | `eval_fn(board, mark) → float` in [−1, 1], positive is good for `mark`; called only on non-terminal positions |
| Search result (`search.py`) | `SearchResult(col, score, nodes, depth, time_s)` |
| Agent (`agents.py`) | `agent(obs, config) → column`, the Kaggle ConnectX signature |

**Board (`board.py`).** Row 0 is the top row because this is the cell order of Kaggle's `obs.board` and of the dataset's 42 columns (Section 4.1), so positions move between game, data and models without conversion. `canonical_key` gives a position and its mirror image the same key, with the same definition that `data.py` uses to keep mirror pairs in one fold (Section 4.2); a unit test checks that the two agree, since a mismatch could split mirror pairs across folds.

**Search engine (`search.py`).** Three choices make the search fast enough in Python. The board is copied once per search, and moves are then made and unmade in that copy, using an array of the next free row per column, instead of creating a new board at every node. After a move, only the lines of four through the new piece are checked for a win: from the 69 lines in `features.WINDOWS`, the lines through each cell (3 to 13) are precomputed. In a timed search every node compares the clock with the deadline and aborts the whole search with an exception, undoing its moves on the way out. The code of Appendix A.2 makes and unmakes one move (`_child_value`) and handles a non-terminal node (`_node`); in `_node`, the leaf line `return float(self.eval_fn(self.view, self.root_mark))` implements rule (a), and `self.nodes += 1` is the counter measured in E1.

**Agents (`agents.py`).** `make_agent(eval_fn, depth, time_limit_s)` turns any evaluator into a Kaggle agent. With a depth only, it searches to that depth and ignores the clock; the equal-depth tournament uses this mode. Otherwise it runs iterative deepening for the given time, but never longer than Kaggle's per-move limit `actTimeout` minus a safety margin of a quarter of it (at least 0.1 s), so 1.5 s under Kaggle's 2 s limit; the equal-time tournament uses this mode. After each move the agent keeps the full search result in `agent.last_result`, from which the tournament reads the depth and time per move (E6) without changing the Kaggle signature.

**Verification.** The tests for board, search and agents were written before the code, from the interfaces. They check, among others, that alpha-beta returns the same value as minimax on random positions; that the evaluator is never called on a finished board and always receives the root player's mark; that immediate wins are taken and threats blocked; that iterative deepening keeps its time limit; and that an agent plays full games in the Kaggle ConnectX environment without an invalid move or timeout. Before the tournament, every evaluator was also run once through the engine and in ConnectX games, as an integration check outside the test suite. The suite runs with `pytest` and must pass before a change is merged.
