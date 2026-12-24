from itertools import combinations_with_replacement, permutations

import pytest

from config import DICE_FACES
from evaluator import HAND_RANKINGS, evaluate_hand


@pytest.mark.parametrize(
    "faces, expected",
    [
        (["K", "K", "K", "K", "K"], "REPOKER"),
        (["9", "9", "9", "9", "A"], "POKER"),
        (["9", "9", "9", "K", "K"], "FULL_HOUSE"),
        (["9", "10", "J", "Q", "K"], "STRAIGHT"),
        (["10", "J", "Q", "K", "A"], "STRAIGHT"),
        (["J", "J", "J", "9", "A"], "TRIO"),
        (["J", "J", "K", "K", "Q"], "TWO_PAIR"),
        (["10", "10", "9", "Q", "A"], "PAIR"),
        (["9", "10", "J", "Q", "A"], "NOTHING"),
        (["9", "J", "Q", "K", "A"], "NOTHING"),
    ],
)
def test_five_dice_hands_do_not_depend_on_order(faces, expected):
    for ordering in set(permutations(faces)):
        name, rank, _ = evaluate_hand(list(ordering))
        assert name == expected
        assert rank == HAND_RANKINGS[expected]


def test_hand_frequencies_over_all_rolls():
    """Every roll of five dice maps to one hand, with the known poker dice frequencies."""
    counts = dict.fromkeys(HAND_RANKINGS, 0)
    for multiset in combinations_with_replacement(DICE_FACES, 5):
        name, _, _ = evaluate_hand(list(multiset))
        counts[name] += len(set(permutations(multiset)))
    assert counts == {
        "REPOKER": 6,
        "POKER": 150,
        "FULL_HOUSE": 300,
        "STRAIGHT": 240,
        "TRIO": 1200,
        "TWO_PAIR": 1800,
        "PAIR": 3600,
        "NOTHING": 480,
    }
    assert sum(counts.values()) == 6**5


def test_no_dice():
    assert evaluate_hand([])[:2] == ("NOTHING", 1)


@pytest.mark.parametrize(
    "faces, expected",
    [
        (["A"], "NOTHING"),
        (["A", "A"], "PAIR"),
        (["Q", "Q", "9", "9"], "TWO_PAIR"),
        (["9", "10", "J", "Q"], "NOTHING"),
    ],
)
def test_partial_detections(faces, expected):
    assert evaluate_hand(faces)[0] == expected


def test_full_house_description_names_both_faces():
    assert evaluate_hand(["K", "9", "K", "9", "9"])[2] == "Full House: trio de 9, par de K"
