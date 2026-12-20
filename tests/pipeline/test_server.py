from pathlib import Path

from fastapi.testclient import TestClient

import pipeline.scanner.main as main
from pipeline.scanner import storage
from pipeline.scanner.recognize import MODES_BY_ROW, RecognizedCard, RecognizedTerm

TEXTS = ["Eins", "Zwei", "Drei", "Vier", "Fünf", "Sechs"]


def fake_recognize(number: int | None):
    def _recognize(image):
        terms = [RecognizedTerm(r, m, TEXTS[r], 90.0) for r, m in enumerate(MODES_BY_ROW)]
        return RecognizedCard(number, terms, image)

    return _recognize


def scan(client: TestClient, jpeg: bytes, **form) -> dict:
    res = client.post("/scans", data=form, files={"photo": ("p.jpg", jpeg, "image/jpeg")})
    assert res.status_code == 200
    return res.json()


def test_unrecognised_photo_reports_error(tmp_path: Path, jpeg: bytes) -> None:
    result = scan(TestClient(main.create_app(tmp_path)), jpeg)
    assert result["scan"] == 1
    assert "error" in result


def test_scan_review_and_confirm(tmp_path: Path, jpeg: bytes, monkeypatch) -> None:
    monkeypatch.setattr(main, "recognize", fake_recognize(111))
    client = TestClient(main.create_app(tmp_path))
    result = scan(client, jpeg)
    assert result["number"] == 111
    assert result["duplicates"] == []
    assert client.get("/scans/1/card.jpg").status_code == 200

    corrected = ["Eins", "Zwei", "Drei", "Vier", "Fünf", "Sechs!"]
    res = client.put("/scans/1", json={"number": 111, "points": 4, "texts": corrected})
    assert res.json() == {"confirmed": 1}
    [card] = storage.load_cards(tmp_path)
    assert card.points == 4
    assert card.terms[5].text == "Sechs!"
    assert card.terms[5].ocr_text == "Sechs"
    assert [t.mode for t in card.terms] == list(MODES_BY_ROW)


def test_second_scan_of_same_number_is_flagged(tmp_path: Path, jpeg: bytes, monkeypatch) -> None:
    monkeypatch.setattr(main, "recognize", fake_recognize(111))
    client = TestClient(main.create_app(tmp_path))
    scan(client, jpeg)
    client.put("/scans/1", json={"number": 111, "points": 3, "texts": TEXTS})
    assert scan(client, jpeg)["duplicates"] == [1]


def test_retake_keeps_scan_id(tmp_path: Path, jpeg: bytes, monkeypatch) -> None:
    monkeypatch.setattr(main, "recognize", fake_recognize(None))
    client = TestClient(main.create_app(tmp_path))
    assert scan(client, jpeg)["scan"] == 1
    assert scan(client, jpeg, scan="1")["scan"] == 1
    assert storage.next_scan_id(tmp_path) == 2


def test_confirm_rejects_invalid_points(tmp_path: Path, jpeg: bytes, monkeypatch) -> None:
    monkeypatch.setattr(main, "recognize", fake_recognize(None))
    client = TestClient(main.create_app(tmp_path))
    scan(client, jpeg)
    res = client.put("/scans/1", json={"number": None, "points": 6, "texts": TEXTS})
    assert res.status_code == 422


def test_discard_removes_scan(tmp_path: Path, jpeg: bytes, monkeypatch) -> None:
    monkeypatch.setattr(main, "recognize", fake_recognize(None))
    client = TestClient(main.create_app(tmp_path))
    scan(client, jpeg)
    client.delete("/scans/1")
    assert list(tmp_path.iterdir()) == []
