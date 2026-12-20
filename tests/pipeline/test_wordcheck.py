import pytest

from pipeline.scanner.wordcheck import WordChecker

checker = WordChecker({"fahrrad", "kette", "arbeit", "zimmer", "kap", "der", "guten", "hoffnung"})


@pytest.mark.parametrize(
    "term",
    ["Fahrrad", "Fahrradkette", "Arbeitszimmer", "Kap der guten Hoffnung", "E-Fahrrad 2"],
)
def test_known_terms(term: str) -> None:
    assert checker.unknown_words(term) == []


@pytest.mark.parametrize(
    ("term", "unknown"),
    [
        ("Fahrradkettn", ["Fahrradkettn"]),
        ("Ka der guten Hoffnung", ["Ka"]),
        ("Fahrrad!kette", ["Fahrrad!kette"]),
    ],
)
def test_unknown_words(term: str, unknown: list[str]) -> None:
    assert checker.unknown_words(term) == unknown


def test_german_vocabulary_handles_sharp_s_and_compounds() -> None:
    german = WordChecker.german()
    assert german.unknown_words("Reißverschluss") == []
    assert german.unknown_words("Presslufthammer") == []
    assert german.unknown_words("Pressiufthammer") == ["Pressiufthammer"]
