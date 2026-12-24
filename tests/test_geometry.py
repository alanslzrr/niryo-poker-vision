import numpy as np
import pytest

from config import LIMIT_1, LIMIT_2, LIMIT_3, LIMIT_4
from robot import NiryoVisionPicker, relative_to_robot_xy
from vision import pixel_to_relative

CORNERS = np.array([[110, 60], [530, 75], [560, 410], [90, 420]], dtype=np.float32)


@pytest.mark.parametrize(
    "corner, expected", zip(CORNERS.astype(int).tolist(), [(0, 0), (1, 0), (1, 1), (0, 1)])
)
def test_workspace_corners_map_to_the_unit_square(corner, expected):
    assert pixel_to_relative(*corner, CORNERS) == pytest.approx(expected, abs=1e-5)


def test_points_outside_the_workspace_are_clipped():
    assert pixel_to_relative(0, 0, CORNERS) == (0.0, 0.0)


@pytest.mark.parametrize(
    "relative, limit",
    [((0, 0), LIMIT_4), ((1, 0), LIMIT_1), ((1, 1), LIMIT_2), ((0, 1), LIMIT_3)],
)
def test_unit_square_corners_map_to_the_calibrated_poses(relative, limit):
    assert relative_to_robot_xy(*relative) == pytest.approx(limit[:2])


def test_each_face_gets_its_own_column_until_reset():
    picker = NiryoVisionPicker("192.0.2.10")
    slots = [picker.assign_drop_slot(face) for face in ["J", "J", "K", "Q", "K"]]
    assert slots == [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1)]
    picker.reset_drops()
    assert picker.assign_drop_slot("K") == (0, 0)
