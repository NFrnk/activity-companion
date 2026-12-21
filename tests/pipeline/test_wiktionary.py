from pipeline.candidates import wiktionary

LEMMA = ["Grundformeintrag (Deutsch)"]


def entry(word: str, pos: str = "noun", categories=LEMMA, senses=None, **extra) -> dict:
    senses = senses if senses is not None else [{"glosses": [f"Bedeutung von {word}"]}]
    return {
        "word": word,
        "lang_code": "de",
        "pos": pos,
        "categories": categories,
        "senses": senses,
    } | extra


def test_keeps_nouns_names_and_phrases() -> None:
    for e in (entry("Zahnbürste"), entry("Eiffelturm", "name"), entry("Adam und Eva", "phrase")):
        assert wiktionary.is_candidate(e)


def test_drops_other_languages_pos_and_inflected_forms() -> None:
    assert not wiktionary.is_candidate(entry("house") | {"lang_code": "en"})
    assert not wiktionary.is_candidate(entry("laufen", "verb"))
    assert not wiktionary.is_candidate(
        entry("Zahnbürsten", categories=["Deklinierte Form (Deutsch)"])
    )


def test_drops_first_and_last_names() -> None:
    assert not wiktionary.is_candidate(entry("Müller", "name", LEMMA + ["Nachname (Deutsch)"]))
    assert not wiktionary.is_candidate(entry("Anna", "name", LEMMA + ["Vorname (Deutsch)"]))


def test_drops_entries_with_only_unusual_senses() -> None:
    obsolete = [
        {"glosses": ["alt"], "tags": ["obsolete"]},
        {"glosses": ["selten"], "tags": ["rare"]},
    ]
    assert not wiktionary.is_candidate(entry("Gewese", senses=obsolete))
    mixed = [*obsolete, {"glosses": ["heute üblich"]}]
    assert wiktionary.is_candidate(entry("Bank", senses=mixed))


def test_candidates_merge_entries_of_the_same_word() -> None:
    entries = [
        entry("Bank", senses=[{"glosses": ["Sitzmöbel"]}], translations=[{}, {}]),
        entry("Bank", senses=[{"glosses": ["Geldinstitut"]}], translations=[{}]),
        entry("Bank", "name"),
        entry("laufen", "verb"),
    ]
    [bank] = wiktionary.candidates(entries).values()
    assert (bank.pos, bank.senses, bank.translations, bank.gloss) == (
        {"noun", "name"},
        3,
        3,
        "Sitzmöbel",
    )
