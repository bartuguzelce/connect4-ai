"""Tests for mirror augmentation (c4.data.mirror_augment) and the E4 split check."""

import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

from c4 import data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exp4_leakage import mirror_seen_in_train  # noqa: E402


def random_positions(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        b = np.zeros((6, 7), dtype=np.int8)
        player = 1
        for _ in range(rng.integers(1, 25)):
            col = rng.choice([c for c in range(7) if b[0, c] == 0])
            b[max(r for r in range(6) if b[r, col] == 0), col] = player
            player = 3 - player
        out.append(b)
    return np.stack(out)


def test_augment_adds_mirror_with_same_label():
    boards = random_positions(50)
    labels = np.arange(50)
    aug, lab, is_copy = data.mirror_augment(boards, labels)
    assert (aug[~is_copy] == boards[np.isin(labels, lab[~is_copy])]).all()
    for b, l in zip(aug[is_copy], lab[is_copy]):
        assert (b == boards[l][:, ::-1]).all()  # a copy is the mirror of the board with its label


def test_augment_skips_symmetric_boards_and_duplicates():
    sym = np.zeros((6, 7), dtype=np.int8)
    sym[5, 3] = 1  # one piece in the centre column: board == mirror
    asym = np.zeros((6, 7), dtype=np.int8)
    asym[5, 0] = 1
    boards = np.stack([sym, asym, asym[:, ::-1]])  # third board is the mirror of the second
    aug, is_copy = data.mirror_augment(boards)
    assert len(aug) == 3  # nothing new: sym has no distinct mirror, the pair is already complete
    assert not is_copy.any()
    assert len({b.tobytes() for b in aug}) == len(aug)


def test_group_kfold_never_puts_a_mirror_in_training():
    boards, = data.mirror_augment(random_positions(300, seed=1))[:1]
    groups = data.mirror_group_ids(boards)
    for tr, te in GroupKFold(5).split(boards, groups=groups):
        assert not mirror_seen_in_train(groups, tr, te).any()


def test_random_kfold_on_augmented_data_leaks():
    boards, = data.mirror_augment(random_positions(300, seed=2))[:1]
    groups = data.mirror_group_ids(boards)
    tr, te = next(KFold(5, shuffle=True, random_state=0).split(boards))
    # about 80 % of the validation rows have their mirror image in the training fold
    assert mirror_seen_in_train(groups, tr, te).mean() > 0.6
