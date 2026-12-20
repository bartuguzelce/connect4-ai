# 2. Introduction

<!-- Author: Ataberk. DRAFT written with Claude, to be revised by Ataberk before merge.
     Numbered 2 because CLAUDE.md §9.1 counts the Abstract as 1 and Data is Section 4; the editor may renumber.
     No result numbers here on purpose: results are stated in Section 7 with their CSVs. -->

A game-playing program has two parts: a search that looks ahead over possible moves, and an evaluation function that scores the positions where the search stops. The evaluation function can be written by hand, built from fuzzy rules or learned from data. This project asks what each choice is worth when everything else stays the same.

We study Connect Four (six rows, seven columns, four in a row wins). It is small enough for a complete experimental pipeline, yet too large to search to the end in real time. It is also solved: the first player wins with perfect play (Allis, 1988). Our aim is therefore not a perfect player but a controlled comparison of evaluation functions.

**Approach.** One alpha-beta search engine is kept fixed and only the function called at its leaves changes. The evaluators come from three families of the course: a hand-crafted heuristic (the baseline), fuzzy inference (Mamdani and Sugeno), and models learned from ten million scored Kaggle positions (Naive Bayes, Logistic Regression, gradient boosting and a multilayer perceptron). All share one interface, `eval_fn(board, mark) → [−1, 1]`, so each can be plugged into the same agent, which plays in the Kaggle ConnectX environment and in our tournament.

**Research questions.**

- **RQ1.** How much do alpha-beta pruning and move ordering speed up the search?
- **RQ2.** Which model evaluates positions best, and does a large dataset help?
- **RQ3.** Is the most accurate evaluation function also the strongest player?
- **RQ4.** Can interpretable fuzzy rules compete with learned models?

RQ3 is the central question: a more accurate but slower evaluator lets the search look less far ahead in the same time.

Section 3 gives the background, Section 4 the data and Section 5 the methods. Section 6 explains the implementation, Section 7 the results of experiments E1–E6, and Sections 8–9 discuss and conclude. Appendix A holds the key code and Appendix B the commands that reproduce every result.
