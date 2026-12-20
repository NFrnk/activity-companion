"""Recognise an Activity card front in a photo: card number and the six terms.

Pipeline: find the red card border -> warp to an upright portrait card -> find the six white
term boxes -> OCR each box. The card may lie in any orientation.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

# Fixed layout of every card, top to bottom.
MODES_BY_ROW = ("zeichnen", "erklaeren", "pantomime", "zeichnen", "erklaeren", "pantomime")
CARD_WIDTH = 800  # px of the warped card; height follows the card's aspect ratio
OCR_SCALE = 2
OCR_MARGIN = 20  # px of blank border around each OCR crop (after scaling)
# Icon side decides orientation only if one margin is clearly wider; otherwise OCR both ways.
CLEAR_MARGIN_RATIO = 1.5
DIGIT_HEIGHT = (0.02, 0.045)  # card number digit height as a fraction of the card width
TEXT_DARKNESS = 0.8  # ink is darker than this fraction of the paper's brightness
BOX_MIN_BRIGHTNESS = 120  # HSV value; the paper reads ~140-250 depending on light


class CardNotFoundError(ValueError):
    pass


@dataclass(frozen=True)
class RecognizedTerm:
    row: int
    mode: str
    text: str
    confidence: float  # tesseract mean word confidence, 0-100


@dataclass(frozen=True)
class RecognizedCard:
    number: int | None
    terms: list[RecognizedTerm]
    card_image: np.ndarray  # upright, warped card (BGR)


def recognize(photo: np.ndarray) -> RecognizedCard:
    card = find_card(photo)
    boxes = find_term_boxes(card)
    left, right = _margins(card, boxes)
    if max(left, right) > CLEAR_MARGIN_RATIO * min(left, right):
        if right > left:  # icons are on the right: card is upside down
            card = cv2.rotate(card, cv2.ROTATE_180)
        card, boxes, terms = _read_terms(card)
    else:
        candidates = [_read_terms(card), _read_terms(cv2.rotate(card, cv2.ROTATE_180))]
        card, boxes, terms = max(candidates, key=lambda c: sum(t.confidence for t in c[2]))
    if any(not t.text for t in terms):
        # Every box holds a term; an empty one means a wrong box was found and rows are shifted.
        raise CardNotFoundError("Begriffsfeld ohne Text – Karte neu aufnehmen")
    return RecognizedCard(read_card_number(card, boxes), terms, card)


def _read_terms(card: np.ndarray) -> tuple[np.ndarray, list, list[RecognizedTerm]]:
    boxes = find_term_boxes(card)
    terms = [
        RecognizedTerm(row, MODES_BY_ROW[row], *ocr_term(card, box))
        for row, box in enumerate(boxes)
    ]
    return card, boxes, terms


def find_card(photo: np.ndarray) -> np.ndarray:
    """Locate the card by its red border and warp it to an upright-or-upside-down portrait."""
    hsv = cv2.cvtColor(photo, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255)) | cv2.inRange(
        hsv, (165, 100, 100), (180, 255, 255)
    )
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise CardNotFoundError("Kein roter Kartenrand gefunden")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.02 * photo.shape[0] * photo.shape[1]:
        raise CardNotFoundError("Karte zu klein im Bild")

    corners = cv2.boxPoints(cv2.minAreaRect(cv2.convexHull(contour)))
    corners = _clockwise(corners)
    # Start at a corner whose following edge is a short side, so the result is portrait.
    if np.linalg.norm(corners[1] - corners[0]) > np.linalg.norm(corners[2] - corners[1]):
        corners = np.roll(corners, -1, axis=0)
    short = np.linalg.norm(corners[1] - corners[0])
    long = np.linalg.norm(corners[2] - corners[1])
    width, height = CARD_WIDTH, round(CARD_WIDTH * long / short)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target)
    return cv2.warpPerspective(photo, matrix, (width, height))


def _clockwise(points: np.ndarray) -> np.ndarray:
    """Order points clockwise (in image coordinates, y down), starting with the top-left-most."""
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def find_term_boxes(card: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The six white term boxes as (x, y, w, h), top to bottom."""
    hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
    # Unsaturated and fairly bright: the boxes, also where the light falls off (greyish).
    white = cv2.inRange(hsv, (0, 0, BOX_MIN_BRIGHTNESS), (180, 70, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = card.shape[:2]
    boxes = [
        b
        for b in map(cv2.boundingRect, contours)
        if b[2] > 0.5 * width
        and 0.04 * height < b[3] < 0.15 * height
        # A box is a solid rectangle; background slivers at the card edge are not.
        and cv2.countNonZero(white[b[1] : b[1] + b[3], b[0] : b[0] + b[2]]) > 0.5 * b[2] * b[3]
    ]
    if len(boxes) != len(MODES_BY_ROW):
        raise CardNotFoundError(f"{len(boxes)} statt 6 Begriffsfelder gefunden")
    return sorted(boxes, key=lambda b: b[1])


def _margins(card: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> tuple[float, float]:
    """Median space left and right of the boxes; the icons widen the left one on upright cards."""
    width = card.shape[1]
    left = float(np.median([x for x, _, _, _ in boxes]))
    right = float(np.median([width - (x + w) for x, _, w, _ in boxes]))
    return max(left, 1.0), max(right, 1.0)


def ocr_term(card: np.ndarray, box: tuple[int, int, int, int]) -> tuple[str, float]:
    x, y, w, h = box
    inset = 3
    crop = _text_crop(card[y + inset : y + h - inset, x + inset : x + w - inset])
    return _ocr_line(crop, "--psm 7")


def read_card_number(card: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> int | None:
    """The small light card number printed below the first row's icon, on the green background."""
    gray = cv2.cvtColor(number_region(card, boxes), cv2.COLOR_BGR2GRAY)
    # Top-hat keeps small marks brighter than their surroundings: the digits, not the background.
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
    _, marks = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    digits = _digit_row(marks, card.shape[1])
    if digits is None:
        return None
    digits = cv2.bitwise_not(digits)  # black on white for tesseract
    digits = cv2.resize(digits, None, fx=OCR_SCALE, fy=OCR_SCALE, interpolation=cv2.INTER_CUBIC)
    digits = cv2.copyMakeBorder(digits, *[OCR_MARGIN] * 4, cv2.BORDER_CONSTANT, value=255)
    text = pytesseract.image_to_string(
        digits, config="--psm 7 -c tessedit_char_whitelist=0123456789"
    )
    number = int("".join(c for c in text if c.isdigit()) or 0)
    return number or None  # cards are numbered from 1; 0 means a misread (e.g. blurry photo)


def number_region(card: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Between the first two rows, left of the first box: where the card number is printed."""
    x0, y0, _, h0 = boxes[0]
    return card[y0 + h0 : boxes[1][1], 0:x0]


def _digit_row(marks: np.ndarray, card_width: int) -> np.ndarray | None:
    """Keep only the printed digits: digit-high marks on one line, not touching the region's edge
    (icon and border fragments do). Bold digits often touch, so width is not limited per digit."""
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(marks)
    min_h, max_h = DIGIT_HEIGHT[0] * card_width, DIGIT_HEIGHT[1] * card_width
    h, w = marks.shape
    digits = [
        i
        for i in range(1, n)
        if min_h <= stats[i, cv2.CC_STAT_HEIGHT] <= max_h
        and stats[i, cv2.CC_STAT_WIDTH] <= 4 * stats[i, cv2.CC_STAT_HEIGHT]
        and stats[i, cv2.CC_STAT_LEFT] > 0
        and stats[i, cv2.CC_STAT_TOP] > 0
        and stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] < w
        and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] < h
    ]
    if not digits:
        return None
    line = np.median([centroids[i][1] for i in digits])
    digits = [i for i in digits if abs(centroids[i][1] - line) < min_h / 2]
    mask = np.isin(labels, digits).astype(np.uint8) * 255
    x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in digits)
    x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in digits)
    y0 = min(stats[i, cv2.CC_STAT_TOP] for i in digits)
    y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in digits)
    return mask[y0:y1, x0:x1]


def _text_crop(box: np.ndarray) -> np.ndarray:
    """Crop to the ink inside a box, ignoring fragments that touch its edges (icon, border)."""
    green = box[..., 1].astype(np.float32)  # black and red print are both dark in green
    # Relative to the box's paper brightness, so it works under uneven light.
    ink = green < TEXT_DARKNESS * np.median(green)
    ink |= cv2.cvtColor(box, cv2.COLOR_BGR2HSV)[..., 1] > 90  # strongly coloured print
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    h, w = ink.shape
    keep = [
        s
        for s in stats[1:n]
        if s[cv2.CC_STAT_AREA] > 8
        and s[cv2.CC_STAT_LEFT] > 2
        and s[cv2.CC_STAT_TOP] > 2
        and s[cv2.CC_STAT_LEFT] + s[cv2.CC_STAT_WIDTH] < w - 2
        and s[cv2.CC_STAT_TOP] + s[cv2.CC_STAT_HEIGHT] < h - 2
    ]
    if not keep:
        return box
    x0 = min(s[cv2.CC_STAT_LEFT] for s in keep)
    x1 = max(s[cv2.CC_STAT_LEFT] + s[cv2.CC_STAT_WIDTH] for s in keep)
    y0 = min(s[cv2.CC_STAT_TOP] for s in keep)
    y1 = max(s[cv2.CC_STAT_TOP] + s[cv2.CC_STAT_HEIGHT] for s in keep)
    pad = 6
    return box[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad]


def _ocr_line(image: np.ndarray, config: str) -> tuple[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=OCR_SCALE, fy=OCR_SCALE, interpolation=cv2.INTER_CUBIC)
    # Tesseract misreads characters right at the image edge; pad with the paper's colour.
    paper = int(np.median(gray))
    gray = cv2.copyMakeBorder(gray, *[OCR_MARGIN] * 4, cv2.BORDER_CONSTANT, value=paper)
    data = pytesseract.image_to_data(
        gray, lang="deu", config=config, output_type=pytesseract.Output.DICT
    )
    words = [(w, float(c)) for w, c in zip(data["text"], data["conf"], strict=True) if w.strip()]
    words = _drop_edge_junk(words)
    if not words:
        return "", 0.0
    text = " ".join(w for w, _ in words).strip(" .,:;'\"|\\/_-–—!%")
    return text, sum(c for _, c in words) / len(words)


def _drop_edge_junk(words: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Drop leading/trailing fragments (icon or border edges read as characters, like `«&<`)."""

    def junk(word: str, confidence: float) -> bool:
        return sum(c.isalpha() for c in word) < 2

    while len(words) > 1 and junk(*words[0]):
        words = words[1:]
    while len(words) > 1 and junk(*words[-1]):
        words = words[:-1]
    return words
