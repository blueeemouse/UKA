import json

from ragbench.methods.raptor.raptor_qa_adapter import RAPTORCachedQA, RAPTORCachedQAConfig


def test_manifest_is_optional_and_only_records_a_valid_manifest(tmp_path):
    def make(path):
        return RAPTORCachedQA(embedding_model=object(), answer_llm=object(),
                              config=RAPTORCachedQAConfig(qa_tree_manifest=path))

    assert make(None)._qa_tree_manifest_path is None
    assert make(str(tmp_path / 'missing.json'))._qa_tree_manifest_path is None
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps([{'qid': 'q1', 'tree_path': 'tree'}]))
    method = make(str(path))
    assert method._qa_tree_manifest_path == path
    assert 'q1' in method._qa_trees


def test_main_summary_prompt_is_part_of_tree_cache_identity():
    from pathlib import Path
    from ragbench.methods.raptor.raptor import RAPTOR, SUMMARY_SYSTEM, SUMMARY_TEMPLATE

    method = RAPTOR(embedding_model=object(), answer_llm=object())
    identity = method._tree_cache_identity({'source_root': Path('third_party/raptor')})
    assert SUMMARY_SYSTEM == 'You are a helpful assistant.'
    assert SUMMARY_TEMPLATE.format(context='evidence') == (
        'Write a summary of the following, including as many key details as possible: evidence:'
    )
    assert identity['summary_system_prompt'] == SUMMARY_SYSTEM
    assert identity['summary_prompt_template'] == SUMMARY_TEMPLATE
