"""Scans on disk, one set of files per scanned card front in data/scans/:

0001.jpg        raw photo (kept so recognition can be re-run)
0001.card.jpg   upright, cropped card as recognised
0001.ocr.json   raw recognition result
0001.json       the card as confirmed in the review (the data that counts)
"""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

JPEG_MAGIC = b"\xff\xd8\xff"
SCAN_NAME = re.compile(r"^(\d{4,})\.jpg$")


class CardTerm(BaseModel):
    row: int = Field(ge=0, le=5)
    mode: str
    text: str
    ocr_text: str = ""
    ocr_confidence: float = 0.0
    checked: bool = False  # looked at again in the post-processing check


class CardRecord(BaseModel):
    scan: int
    number: int | None
    points: int = Field(ge=3, le=5)
    terms: list[CardTerm]
    number_checked: bool = False  # number confirmed in the post-processing check
    scanned_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def scan_path(scans_dir: Path, scan: int, suffix: str) -> Path:
    return scans_dir / f"{scan:04d}{suffix}"


def scan_ids(scans_dir: Path) -> list[int]:
    if not scans_dir.is_dir():
        return []
    return sorted(int(m[1]) for p in scans_dir.iterdir() if (m := SCAN_NAME.match(p.name)))


def next_scan_id(scans_dir: Path) -> int:
    return max(scan_ids(scans_dir), default=0) + 1


def save_photo(scans_dir: Path, scan: int, data: bytes) -> Path:
    """Store a JPEG for a scan, replacing an earlier photo (retake)."""
    if not data.startswith(JPEG_MAGIC):
        raise ValueError("not a JPEG image")
    return _write(scan_path(scans_dir, scan, ".jpg"), data)


def save_json(scans_dir: Path, scan: int, suffix: str, model: BaseModel | dict) -> Path:
    data = model.model_dump(mode="json") if isinstance(model, BaseModel) else model
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    return _write(scan_path(scans_dir, scan, suffix), text.encode())


def load_json(scans_dir: Path, scan: int, suffix: str) -> dict | None:
    path = scan_path(scans_dir, scan, suffix)
    return json.loads(path.read_text()) if path.exists() else None


def load_cards(scans_dir: Path) -> list[CardRecord]:
    records = (load_json(scans_dir, s, ".json") for s in scan_ids(scans_dir))
    return [CardRecord.model_validate(r) for r in records if r is not None]


def load_card(scans_dir: Path, scan: int) -> CardRecord | None:
    data = load_json(scans_dir, scan, ".json")
    return None if data is None else CardRecord.model_validate(data)


def scans_with_number(scans_dir: Path, number: int, exclude: int | None = None) -> list[int]:
    """Confirmed scans that already carry this card number (duplicate scan or non-unique id)."""
    return [c.scan for c in load_cards(scans_dir) if c.number == number and c.scan != exclude]


def discard_scan(scans_dir: Path, scan: int) -> None:
    for path in scans_dir.glob(f"{scan:04d}.*"):
        path.unlink()


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path
