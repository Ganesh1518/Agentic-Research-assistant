import json

import pytest

from training.dpo_train import load_preference_pairs, to_conversation


def test_seed_dataset_is_valid():

    pairs = load_preference_pairs()

    assert len(pairs) >= 10
    assert {pair["category"] for pair in pairs} == {
        "grounding",
        "abstention",
        "injection",
        "contradiction",
    }


def test_conversation_matches_inference_prompt_format():

    conversation = to_conversation(load_preference_pairs()[0])

    system, user = conversation["prompt"]

    assert system["role"] == "system"
    assert "[Evidence ID: e1]" in user["content"]
    assert "<UNTRUSTED_RESEARCH_EVIDENCE>" in user["content"]
    assert conversation["chosen"][0]["role"] == "assistant"
    assert conversation["chosen"] != conversation["rejected"]


def test_missing_keys_are_rejected(tmp_path):

    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps({"question": "q", "chosen": "a"}) + "\n")

    with pytest.raises(ValueError, match="missing"):
        load_preference_pairs(path)


def test_identical_answers_are_rejected(tmp_path):

    path = tmp_path / "pairs.jsonl"
    path.write_text(
        json.dumps(
            {"question": "q", "evidence": [], "chosen": "a", "rejected": "a"}
        )
        + "\n"
    )

    with pytest.raises(ValueError, match="identical"):
        load_preference_pairs(path)
