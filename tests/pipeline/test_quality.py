from pipeline.scanner import quality
from pipeline.scanner.storage import CardRecord, CardTerm
from pipeline.scanner.wordcheck import WordChecker

checker = WordChecker({"haus", "tür", "garten"})


def card(scan: int, number: int | None, *terms: CardTerm, **fields) -> CardRecord:
    rows = list(terms) + [
        CardTerm(row=r, mode="zeichnen", text="Haus", ocr_text="Haus", ocr_confidence=95)
        for r in range(len(terms), 6)
    ]
    return CardRecord(scan=scan, number=number, points=3, terms=rows, **fields)


def test_unsure_unedited_and_unknown_terms_are_flagged() -> None:
    unsure = CardTerm(row=0, mode="zeichnen", text="Haustür", ocr_text="Haustür", ocr_confidence=55)
    typo = CardTerm(
        row=1, mode="erklaeren", text="Hausgartn", ocr_text="Hausgartn", ocr_confidence=90
    )
    issues = quality.term_issues([card(1, 1, unsure, typo)], checker)
    assert [(i.row, i.reasons) for i in issues] == [
        (0, ["unsicher gelesen"]),
        (1, ["unbekannt: Hausgartn"]),
    ]


def test_edited_or_checked_terms_are_not_flagged_again() -> None:
    edited = CardTerm(row=0, mode="zeichnen", text="Haustür", ocr_text="Haustur", ocr_confidence=40)
    checked = CardTerm(
        row=1, mode="erklaeren", text="Wigwam", ocr_text="Wigwam", ocr_confidence=90, checked=True
    )
    assert quality.term_issues([card(1, 1, edited, checked)], checker) == []


def test_number_issues() -> None:
    cards = [card(1, None), card(2, 7), card(3, 7), card(4, 9), card(5, 9, number_checked=True)]
    issues = quality.number_issues(cards)
    assert [(i.scan, i.reason) for i in issues] == [
        (1, "keine Nummer"),
        (2, "Nummer doppelt"),
        (3, "Nummer doppelt"),
        (4, "Nummer doppelt"),
    ]


def test_missing_numbers() -> None:
    assert quality.missing_numbers([card(1, 1), card(2, 4), card(3, None)]) == [2, 3]
