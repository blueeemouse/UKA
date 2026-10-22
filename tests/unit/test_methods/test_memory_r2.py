from types import SimpleNamespace

import numpy as np

from ragbench.core.types import Query, Sample
from ragbench.methods.memory.memory_r2 import MemoryR2Config, MemoryR2MemoryMethod


class _Manager:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt, **kwargs):
        del prompt, kwargs
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(text='{"facts":[{"speaker":"John","dia_id":"s1:0","fact":"John likes chess"}]}', prompt_tokens=3, completion_tokens=2)
        return SimpleNamespace(text='{"operations":[{"operation":"INSERT","speaker":"John","content":"John likes chess","dia_id":"s1:0"}]}', prompt_tokens=4, completion_tokens=3)


class _Answer:
    def complete(self, prompt, **kwargs):
        del kwargs
        assert "John likes chess" in prompt
        return SimpleNamespace(text="chess", prompt_tokens=2, completion_tokens=1)


class _Embedder:
    def encode(self, texts, **kwargs):
        del kwargs
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


def test_memory_r2_ingests_manager_operations_and_answers_from_memory():
    method = MemoryR2MemoryMethod(MemoryR2Config(chunk_turns=8), _Answer(), _Manager(), _Embedder())
    method.prepare_sample(Sample(qid="s", question="", answers=[], conversation_turns=[{"speaker": "John", "content": "I like chess", "session_id": "s1", "turn_id": "s1:0"}]))

    answer, trace = method.answer(Query(qid="q", question="What does John like?"))

    assert answer.text == "chess"
    assert trace.retrieved_docs[0].text == "John likes chess"
    assert trace.extra["memory_operations_applied"] == 1
