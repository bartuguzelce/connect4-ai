# Appendix A. Key source code

<!-- Compiled by Bartu from the repository (branch state of 19 Dec 2026); excerpts are copied verbatim,
     only blank lines and a few comments are trimmed. Section numbers refer to the main text. -->

These excerpts are the parts of the code that the main text explains. The full repository, with tests, is listed in Appendix B.

## A.1 Board features, shared by training and play (`src/c4/features.py`, Bartu; Section 5.3)

All features of many boards are computed at once from the 69 four-cell windows; the same function is called when the data are prepared and when a model evaluates a position during play.

```python
def features_batch(boards: np.ndarray, marks: np.ndarray | int) -> np.ndarray:
    """Vectorised features for many boards. boards: (n, 6, 7) in {0, 1, 2}; marks: (n,) or int."""
    boards = np.asarray(boards, dtype=np.int8)
    n = len(boards)
    marks = np.broadcast_to(np.asarray(marks, dtype=np.int8), (n,))
    flat = boards.reshape(n, N_CELLS)

    own = flat == marks[:, None]
    opp = (flat != 0) & ~own
    empty = flat == 0
    cells = own.astype(np.float32) - opp.astype(np.float32)

    own_w, opp_w, empty_w = own[:, WINDOWS], opp[:, WINDOWS], empty[:, WINDOWS]  # (n, 69, 4)
    n_own, n_opp, n_empty = own_w.sum(2), opp_w.sum(2), empty_w.sum(2)

    my_open2 = ((n_own == 2) & (n_empty == 2)).sum(1)
    opp_open2 = ((n_opp == 2) & (n_empty == 2)).sum(1)
    my_open3 = ((n_own == 3) & (n_empty == 1)).sum(1)
    opp_open3 = ((n_opp == 3) & (n_empty == 1)).sum(1)

    center = flat.reshape(n, ROWS, COLS)[:, :, CENTER_COL]
    center_diff = (center == marks[:, None]).sum(1) - ((center != 0) & (center != marks[:, None])).sum(1)
    ply = (~empty).sum(1)

    # A cell is playable if it is empty and sits on the bottom row or on a filled cell.
    filled = ~empty.reshape(n, ROWS, COLS)
    support = np.concatenate([filled[:, 1:, :], np.ones((n, 1, COLS), dtype=bool)], axis=1)
    playable = (empty.reshape(n, ROWS, COLS) & support).reshape(n, N_CELLS)

    my_wins = _immediate_wins(own_w, empty_w, playable)
    opp_wins = _immediate_wins(opp_w, empty_w, playable)

    extra = np.stack(
        [my_open2, opp_open2, my_open3, opp_open3, center_diff, ply, my_wins, opp_wins], axis=1
    ).astype(np.float32)
    return np.concatenate([cells, extra], axis=1)
```

## A.2 Alpha-beta search (`src/c4/search.py`, Ataberk; Section 5.1)

One move is made and unmade on a private board; only lines through the new piece are checked for a win. Leaves call the evaluation function with the root player's mark (rule (a)), and the node counter feeds E1.

```python
    def _child_value(self, col: int, mark: int, depth: int, ply: int, alpha: float, beta: float, prune: bool, order) -> float:
        """Value (root player's view) of `mark` playing `col` at distance `ply` from the root."""
        row = self.heights[col]
        cell = row * COLS + col
        self.flat[cell] = mark
        self.heights[col] = row - 1
        self.n_pieces += 1
        try:
            if is_win_at(self.flat, cell, mark):  # terminal: the mover has just won
                self.nodes += 1
                return float(WIN_SCORE - ply) if mark == self.root_mark else float(-WIN_SCORE + ply)
            if self.n_pieces == N_CELLS:  # terminal: board full, nobody won
                self.nodes += 1
                return 0.0
            return self._node(3 - mark, depth - 1, ply, alpha, beta, prune, order)
        finally:
            self.flat[cell] = 0  # unmake (also when a _Timeout passes through)
            self.heights[col] = row
            self.n_pieces -= 1

    # --- a non-terminal position with `mark` to move -----------------------------
    def _node(self, mark: int, depth: int, ply: int, alpha: float, beta: float, prune: bool, order) -> float:
        self.nodes += 1
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise _Timeout
        if depth == 0:
            return float(self.eval_fn(self.view, self.root_mark))  # rule (a): always the root mark

        maximizing = mark == self.root_mark
        best = -math.inf if maximizing else math.inf
        for col in order:
            if self.heights[col] < 0:
                continue
            value = self._child_value(col, mark, depth, ply + 1, alpha, beta, prune, order)
            if maximizing:
                if value > best:
                    best = value
                if prune:
                    alpha = max(alpha, best)
            else:
                if value < best:
                    best = value
                if prune:
                    beta = min(beta, best)
            if prune and alpha >= beta:
                break  # cutoff: the other player will never allow this position
        return best
```

## A.3 Fuzzy inference (`src/c4/eval/fuzzy.py`, Deniz; Section 5.2)

Open-three counts are fuzzified into low / medium / high and combined by the rule table; when both players' threat levels tie, positional rules on centre control and open twos decide. Mamdani defuzzifies by centroid, Sugeno by a weighted average of rule outputs.

```python
THREAT_LEVELS = ("low", "medium", "high")

# Rows represent our threat level. Columns represent the opponent's.
THREAT_RULES = (
    ("neutral", "disadvantage", "strong_disadvantage"),
    ("advantage", "neutral", "disadvantage"),
    ("strong_advantage", "advantage", "neutral"),
)

def _fired_rules(board: np.ndarray, mark: int) -> Iterator[tuple[str, float]]:
    """Yield tactical rules, or positional rules when threat memberships tie."""
    other = 3 - mark
    windows = board.ravel()[WINDOWS]
    own_count = np.count_nonzero(windows == mark, axis=1)
    opponent_count = np.count_nonzero(windows == other, axis=1)
    empty_count = np.count_nonzero(windows == 0, axis=1)
    own = _threat_memberships(np.count_nonzero((own_count == 3) & (empty_count == 1)))
    opponent = _threat_memberships(np.count_nonzero((opponent_count == 3) & (empty_count == 1)))

    if own == opponent:
        two_empty = empty_count == 2
        open_two_diff = np.count_nonzero((own_count == 2) & two_empty) - np.count_nonzero(
            (opponent_count == 2) & two_empty
        )
        center = board[:, COLS // 2]
        center_diff = np.count_nonzero(center == mark) - np.count_nonzero(center == other)
        balance = max(-1.0, min(1.0, CENTER_WEIGHT * center_diff + OPEN_TWO_WEIGHT * open_two_diff))
        yield "positional_disadvantage", max(0.0, -balance)
        yield "neutral", 1.0 - abs(balance)
        yield "positional_advantage", max(0.0, balance)
        return

    for own_level, rule_row in zip(THREAT_LEVELS, THREAT_RULES):
        for opponent_level, output_label in zip(THREAT_LEVELS, rule_row):
            yield output_label, min(own[own_level], opponent[opponent_level])

def mamdani(board: np.ndarray, mark: int) -> float:
    """Evaluate a non-terminal board from mark's perspective."""
    aggregated = np.zeros_like(OUTPUT_POINTS)

    for label, strength in _fired_rules(board, mark):
        if strength > 0.0:
            clipped = np.minimum(strength, OUTPUT_MEMBERSHIPS[label])
            np.maximum(aggregated, clipped, out=aggregated)

    total = aggregated.sum()
    if total == 0.0:
        return 0.0
    return float(np.dot(OUTPUT_POINTS, aggregated) / total)


def sugeno(board: np.ndarray, mark: int) -> float:
    """Evaluate a non-terminal board using zero-order Sugeno inference."""
    weighted_sum = 0.0
    total_strength = 0.0

    for label, strength in _fired_rules(board, mark):
        weighted_sum += strength * OUTPUT_CENTERS[label]
        total_strength += strength

    if total_strength == 0.0:
        return 0.0
    return weighted_sum / total_strength
```

## A.4 Early stopping split by mirror group (`src/c4/mlp.py`, Bartu; Section 5.3)

The early-stopping validation part is chosen by mirror group, the scaler is fitted on the training part only, and the weights of the best epoch are kept.

```python
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        groups = mirror_groups_from_features(X)
        split = GroupShuffleSplit(n_splits=1, test_size=self.validation_fraction,
                                  random_state=self.random_state)
        tr, va = next(split.split(X, y, groups))
        self.scaler_ = StandardScaler().fit(X[tr])
        X_tr, X_va = self.scaler_.transform(X[tr]), self.scaler_.transform(X[va])
        y_tr, y_va = y[tr], y[va]
        classes = np.unique(y)

        rng = np.random.RandomState(self.random_state)  # one generator for all epochs (see 4.)
        self.mlp_ = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                                  learning_rate_init=self.learning_rate_init,
                                  batch_size=self.batch_size, shuffle=True, random_state=rng)
        self.loss_curve_, self.validation_scores_ = [], []
        best, best_weights, no_improvement = -np.inf, None, 0
        for epoch in range(1, self.max_iter + 1):
            self.mlp_.partial_fit(X_tr, y_tr, classes=classes)  # one pass over shuffled mini-batches
            score = float(np.mean(self.mlp_.predict(X_va) == y_va))
            self.loss_curve_.append(float(self.mlp_.loss_))
            self.validation_scores_.append(score)
            no_improvement = no_improvement + 1 if score < best + self.tol else 0
            if score > best:
                best = score
                self.best_epoch_ = epoch
                best_weights = (copy.deepcopy(self.mlp_.coefs_), copy.deepcopy(self.mlp_.intercepts_))
            if no_improvement > self.n_iter_no_change:
                break
        self.mlp_.coefs_, self.mlp_.intercepts_ = best_weights  # keep the best epoch's weights
```

## A.5 Learned evaluation during play (`src/c4/eval/learned.py`, Bartu; Section 5.3)

The model scores the board and its mirror image from the side to move's view; the sign is flipped for the other player.

```python
    def __call__(self, board: np.ndarray, mark: int) -> float:
        board = np.asarray(board)
        mover = int(data.side_to_move(board[None])[0])
        if self.mirror_average:
            x = features.features_batch(np.stack([board, board[:, ::-1]]), mover)
            value = float(self._value_for_mover(x).mean())
        else:
            value = float(self._value_for_mover(features.board_features(board, mover)[None])[0])
        return value if mark == mover else -value
```

## A.6 Tournament game loop (`src/c4/tournament.py`, Deniz; Section 5.4)

A game starts from a forced two-move opening; every agent move is checked for legality and logged with its search depth, nodes and time.

```python
def play_game(first: Agent, second: Agent, opening: tuple[int, int]) -> GameResult:
    """Play a game after two forced opening columns, with first playing mark 1."""
    first_column, second_column = opening
    position = np.zeros((config.ROWS, config.COLS), dtype=np.int8)
    position = board.play(position, first_column, 1)
    position = board.play(position, second_column, 2)

    agents = (first, second)
    settings = {"rows": config.ROWS, "columns": config.COLS, "inarow": config.INAROW}
    moves: list[MoveResult] = []
    mark = 1

    while True:
        agent = agents[mark - 1]
        observation = {"board": position.ravel().tolist(), "mark": mark}
        start = perf_counter()
        col = index(agent(observation, settings))
        move_ms = (perf_counter() - start) * 1000
        ply = len(moves) + 3
        if col not in board.legal_moves(position):
            raise ValueError(f"Player {mark} chose illegal column {col} at ply {ply}")

        search = getattr(agent, "last_result", None)
        moves.append(
            MoveResult(
                ply=ply,
                mark=mark,
                col=col,
                move_ms=move_ms,
                search_ms=search.time_s * 1000 if search is not None else None,
                depth=search.depth if search is not None else None,
                nodes=search.nodes if search is not None else None,
            )
        )
        position = board.play(position, col, mark)
        if board.is_win(position, mark):
            return GameResult(winner=mark, moves=tuple(moves))
        if board.is_full(position):
            return GameResult(winner=0, moves=tuple(moves))
        mark = board.opponent(mark)
```
