import cv2
import numpy as np
import pytest


@pytest.fixture
def jpeg() -> bytes:
    """A small valid JPEG without a card on it."""
    ok, data = cv2.imencode(".jpg", np.full((120, 160, 3), 230, np.uint8))
    assert ok
    return data.tobytes()
