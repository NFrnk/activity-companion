"""Recognition tests. Real card photos are private (original terms), so they live in the
gitignored data/test-cards/: <name>.jpg plus <name>.json with the expected number and terms.
Those tests are skipped when the directory is missing (e.g. in `nix flake check`).
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.scanner.recognize import MODES_BY_ROW, CardNotFoundError, recognize

TEST_CARDS = Path(__file__).parents[2] / "data" / "test-cards"
PHOTOS = sorted(TEST_CARDS.glob("*.jpg")) if TEST_CARDS.is_dir() else []


def rotate(image: np.ndarray, angle: int) -> np.ndarray:
    exact = {
        0: None,
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if angle in exact:
        return image if exact[angle] is None else cv2.rotate(image, exact[angle])
    # Enlarge the canvas so the whole rotated photo (and card) stays in view.
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(image, matrix, (new_w, new_h), borderValue=(235, 235, 235))


def test_photo_without_card_is_rejected() -> None:
    with pytest.raises(CardNotFoundError):
        recognize(np.full((480, 640, 3), 230, np.uint8))


@pytest.mark.skipif(not PHOTOS, reason="no private test photos in data/test-cards")
@pytest.mark.parametrize("photo", PHOTOS, ids=lambda p: p.stem)
@pytest.mark.parametrize("angle", [0, 90, 180, 270, 37, 200])
def test_terms_in_any_orientation(photo: Path, angle: int) -> None:
    expected = json.loads(photo.with_suffix(".json").read_text())
    card = recognize(rotate(cv2.imread(str(photo)), angle))
    assert [t.text for t in card.terms] == expected["terms"]
    assert [t.mode for t in card.terms] == list(MODES_BY_ROW)


@pytest.mark.skipif(not PHOTOS, reason="no private test photos in data/test-cards")
@pytest.mark.parametrize("photo", PHOTOS, ids=lambda p: p.stem)
@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_card_number(photo: Path, angle: int) -> None:
    expected = json.loads(photo.with_suffix(".json").read_text())
    assert recognize(rotate(cv2.imread(str(photo)), angle)).number == expected["number"]
