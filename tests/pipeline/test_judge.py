import json

from pipeline.candidates.judge import judge_batch


def fake_chat(items: list[dict]):
    def chat(model: str, prompt: str, schema: dict) -> str:
        assert "- Zahnbürste" in prompt
        return json.dumps({"bewertungen": items})

    return chat


def test_ratings_are_mapped_back_to_the_requested_terms() -> None:
    items = [
        {"begriff": "zahnbürste ", "werte": [5, 5, 4, 5, 4, 0]},
        {"begriff": "Hirngespinst", "werte": [4, 1, 1, 5, 2, 0]},
    ]
    result = judge_batch(["Zahnbürste", "Hirngespinst"], "m", fake_chat(items))
    assert result["Zahnbürste"] == {
        "bekannt": 5,
        "konkret": 5,
        "zeichnen": 4,
        "erklaeren": 5,
        "pantomime": 4,
        "anstoessig": False,
    }
    assert result["Hirngespinst"]["konkret"] == 1


def test_renamed_or_invalid_items_are_dropped() -> None:
    items = [
        {"begriff": "Zahnbürsten", "werte": [5, 5, 5, 5, 5, 0]},
        {"begriff": "Zahnbürste", "werte": [7, 5, 5, 5, 5, 0]},
        {"begriff": "Zahnbürste", "werte": [5, 5, 5, 5, 5, 2]},
        {"begriff": "Zahnbürste", "werte": [5, 5]},
    ]
    assert judge_batch(["Zahnbürste"], "m", fake_chat(items)) == {}
