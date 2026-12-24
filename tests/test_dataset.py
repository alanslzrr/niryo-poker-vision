import numpy as np

from config import DICE_FACES
from dataset import (
    apply_label_corrections,
    capture_blocks,
    capture_timestamps,
    list_images,
    load_label_corrections,
    random_split,
)


def test_versioned_dataset_and_random_split_sizes():
    paths, labels = list_images()
    assert dict(zip(DICE_FACES, np.bincount(labels).tolist())) == {
        "9": 154, "10": 196, "J": 152, "Q": 160, "K": 197, "A": 148,
    }
    train, val = random_split(labels)
    assert (len(train), len(val)) == (805, 202)
    assert not set(train) & set(val)


def test_label_corrections_match_versioned_files():
    paths, labels = list_images()
    corrections = load_label_corrections()
    corrected = apply_label_corrections(paths, labels, corrections)
    assert len(corrections) == 21
    assert int((corrected != labels).sum()) == 21


def test_capture_blocks_split_on_long_pauses():
    timestamps = capture_timestamps(["9/9_1000.png", "K/K_200000.png", "J/J_5000.png"])
    np.testing.assert_allclose(timestamps, [1.0, 200.0, 5.0])
    assert capture_blocks(timestamps, gap_s=60).tolist() == [0, 1, 0]
