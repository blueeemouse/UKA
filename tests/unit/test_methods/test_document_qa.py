from ragbench.methods.memory.document_qa import (
    MSRS_STORY_AGENT_LOOP_USER_PREFIX,
    MSRS_STORY_ANSWER_PROMPT,
    MSRS_STORY_ANSWER_SYSTEM_PROMPT,
    apply_dataset_answer_profile,
)
from ragbench.methods.memory.letta_document_qa import LettaDocumentQAMethod


def test_msrs_story_answer_profile_sets_long_form_prompt_and_budget():
    config = {"answer_max_tokens": 128, "prompt_template": "short", "answer_system_prompt": "short"}

    apply_dataset_answer_profile(
        config,
        {"answer_max_tokens", "prompt_template", "answer_system_prompt"},
        {"answer_prompt_profile": "msrs_story_long_form", "answer_max_tokens": 1024},
    )

    assert config["answer_max_tokens"] == 1024
    assert config["prompt_template"] == MSRS_STORY_ANSWER_PROMPT
    assert config["answer_system_prompt"] == MSRS_STORY_ANSWER_SYSTEM_PROMPT


def test_without_answer_profile_keeps_existing_method_config():
    config = {"answer_max_tokens": 128, "prompt_template": "short"}

    apply_dataset_answer_profile(config, {"answer_max_tokens", "prompt_template"}, {})

    assert config == {"answer_max_tokens": 128, "prompt_template": "short"}


def test_msrs_story_profile_supports_answer_prompt_field():
    config = {"answer_max_tokens": 128, "answer_prompt": "short"}

    apply_dataset_answer_profile(
        config,
        {"answer_max_tokens", "answer_prompt"},
        {"answer_prompt_profile": "msrs_story_long_form", "answer_max_tokens": 1024},
    )

    assert config["answer_max_tokens"] == 1024
    assert config["answer_prompt"] == MSRS_STORY_ANSWER_PROMPT


def test_msrs_story_profile_uses_letta_memories_placeholder_when_needed():
    config = {
        "answer_max_tokens": 128,
        "answer_prompt": "short",
        "answer_system_prompt": "short",
        "prompt_template": "short",
        "answer_postprocess": "first_sentence",
        "agent_loop_user_prefix": "short",
        "agent_loop_max_tokens": 128,
        "answer_mode": "workflow",
        "additional_tools": [],
        "system_prompt_mode": "letta_default",
    }

    apply_dataset_answer_profile(
        config,
        {
            "answer_max_tokens",
            "answer_prompt",
            "answer_system_prompt",
            "prompt_template",
            "answer_postprocess",
            "agent_loop_user_prefix",
            "agent_loop_max_tokens",
            "answer_mode",
            "additional_tools",
            "system_prompt_mode",
        },
        {"answer_prompt_profile": "msrs_story_long_form", "answer_max_tokens": 1024},
    )

    assert config["agent_loop_user_prefix"] == MSRS_STORY_AGENT_LOOP_USER_PREFIX
    assert config["agent_loop_max_tokens"] == 1024
    assert config["answer_mode"] == "agent_loop"
    assert config["additional_tools"] == ["archival_memory_search"]
    assert config["system_prompt_mode"] == "memgpt_paper"
    assert config["answer_prompt"] == "short"
    assert config["answer_system_prompt"] == "short"
    assert config["answer_postprocess"] == "first_sentence"


def test_letta_document_qa_preserves_full_answer_only_for_full_mode():
    answer = "The first relevant detail. The second relevant detail."

    assert LettaDocumentQAMethod._postprocess_answer(answer, "first_sentence") == (
        "The first relevant detail"
    )
    assert LettaDocumentQAMethod._postprocess_answer(answer, "full") == answer
