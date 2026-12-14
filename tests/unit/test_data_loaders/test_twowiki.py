"""The two supported 2Wiki path forms share one data protocol."""
import pandas as pd

from ragbench.data.loaders.twowiki import load_2wiki_multihop, load_twowiki


def test_file_and_split_loader_return_identical_question_local_samples(monkeypatch, tmp_path):
    row = {"_id": "q1", "question": "Who?", "answer": "Alice", "type": "bridge",
           "context": '[["Title", ["Evidence."]]]', "supporting_facts": '[["Title", 0]]'}
    monkeypatch.setattr(pd, "read_parquet", lambda path: pd.DataFrame([row]))
    direct = load_twowiki(tmp_path / "dev.parquet")
    by_split = load_2wiki_multihop(tmp_path, split="dev")
    assert direct == by_split
    assert direct[0].context_docs[0].text == "Evidence."
    assert direct[0].metadata["split"] == "dev"
