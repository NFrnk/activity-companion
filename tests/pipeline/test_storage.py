from pathlib import Path

import pytest

from pipeline.scanner import storage
from pipeline.scanner.storage import CardRecord, CardTerm


def record(scan: int, number: int | None) -> CardRecord:
    terms = [CardTerm(row=r, mode="zeichnen", text=f"Begriff {r}") for r in range(6)]
    return CardRecord(scan=scan, number=number, points=3, terms=terms)


def test_scan_ids_start_at_one(tmp_path: Path) -> None:
    assert storage.next_scan_id(tmp_path / "missing") == 1


def test_next_scan_id_follows_highest_photo(tmp_path: Path, jpeg: bytes) -> None:
    storage.save_photo(tmp_path, 1, jpeg)
    storage.save_photo(tmp_path, 7, jpeg)
    (tmp_path / "0009.card.jpg").write_bytes(jpeg)  # derived files don't count
    assert storage.next_scan_id(tmp_path) == 8


def test_save_photo_rejects_non_jpeg(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        storage.save_photo(tmp_path, 1, b"not an image")


def test_confirmed_cards_roundtrip(tmp_path: Path, jpeg: bytes) -> None:
    storage.save_photo(tmp_path, 1, jpeg)
    storage.save_json(tmp_path, 1, ".json", record(1, 111))
    storage.save_photo(tmp_path, 2, jpeg)  # photo without confirmation
    assert [c.number for c in storage.load_cards(tmp_path)] == [111]


def test_scans_with_number_finds_duplicates(tmp_path: Path, jpeg: bytes) -> None:
    for scan, number in ((1, 111), (2, 112), (3, 111)):
        storage.save_photo(tmp_path, scan, jpeg)
        storage.save_json(tmp_path, scan, ".json", record(scan, number))
    assert storage.scans_with_number(tmp_path, 111) == [1, 3]
    assert storage.scans_with_number(tmp_path, 111, exclude=3) == [1]


def test_discard_scan_removes_all_its_files(tmp_path: Path, jpeg: bytes) -> None:
    storage.save_photo(tmp_path, 1, jpeg)
    storage.save_json(tmp_path, 1, ".ocr.json", {"scan": 1})
    storage.save_photo(tmp_path, 2, jpeg)
    storage.discard_scan(tmp_path, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0002.jpg"]
