import itertools

import numpy as np
import pytest

from surgclip_explorer import evaluation


def test_average_precision_extremes() -> None:
    present = np.array([True, True, False, False])
    assert evaluation.average_precision(np.array([0.9, 0.8, 0.2, 0.1]), present) == pytest.approx(1.0)
    assert evaluation.average_precision(np.array([0.1, 0.2, 0.8, 0.9]), present) == pytest.approx((1 / 3 + 2 / 4) / 2)
    assert np.isnan(evaluation.average_precision(np.array([0.1, 0.2]), np.array([False, False])))


def test_chance_average_precision_matches_brute_force() -> None:
    n_classes, n_present = 6, 2
    present = np.array([True] * n_present + [False] * (n_classes - n_present))
    values = [
        evaluation.average_precision(-np.array(order, dtype=float), present)
        for order in itertools.permutations(range(n_classes))
    ]
    assert evaluation.chance_average_precision(n_present, n_classes) == pytest.approx(float(np.mean(values)))


def test_auroc_and_undefined_case() -> None:
    assert evaluation.auroc(np.array([0.9, 0.8, 0.1]), np.array([True, True, False])) == pytest.approx(1.0)
    assert evaluation.auroc(np.array([0.5, 0.5]), np.array([True, False])) == pytest.approx(0.5)
    assert evaluation.auroc(np.array([0.5, 0.6]), np.array([True, True])) is None


def test_sign_test_is_symmetric_and_bounded() -> None:
    assert evaluation.sign_test_p(0, 0) == 1.0
    assert evaluation.sign_test_p(5, 5) == 1.0
    assert evaluation.sign_test_p(10, 0) == pytest.approx(2 / 2**10)
    assert evaluation.sign_test_p(3, 9) == evaluation.sign_test_p(9, 3)


def test_softmax_share_sums_to_one_and_keeps_order() -> None:
    scores = np.array([0.25, 0.28, 0.27])
    share = evaluation.softmax_share(scores, 100.0)
    assert share.sum() == pytest.approx(1.0)
    assert list(np.argsort(share)) == list(np.argsort(scores))


def test_pointing_check_hit_and_chance() -> None:
    labels = np.full((224, 224), 255, dtype=np.uint8)
    labels[:32, :64] = 3  # class 3 fills the first two cells of the top row
    cam = np.zeros((7, 7), dtype=np.float32)
    cam[0, 1] = 1.0
    hit, chance = evaluation.pointing_check(cam, labels, 3)
    assert hit and chance == pytest.approx(2 / 49)
    cam[6, 6] = 2.0
    assert not evaluation.pointing_check(cam, labels, 3)[0]


def test_compare_counts_frames() -> None:
    presence = np.array([[True, False, False], [True, False, False], [False, True, False]])
    worse = np.array([[0.1, 0.9, 0.5], [0.9, 0.1, 0.5], [0.9, 0.1, 0.5]])
    better = np.array([[0.9, 0.1, 0.5], [0.9, 0.1, 0.5], [0.1, 0.9, 0.5]])
    comparison = evaluation.compare(evaluation.evaluate_scores(worse, presence), evaluation.evaluate_scores(better, presence))
    assert (comparison.wins, comparison.losses, comparison.ties) == (2, 0, 1)
    assert comparison.delta_ap > 0
