"""The shared local embedding service supports its consumers' API endpoints."""
import pytest

pytest.importorskip('fastapi')
pytest.importorskip('sentence_transformers')
from scripts.services.serve_openai_embeddings import EmbeddingRequest, build_app


def test_service_exposes_models_health_and_embeddings():
    class FakeEncoder:
        model_name_or_path = 'local-model'

        def encode(self, texts):
            return [[float(len(text)), 2.0] for text in texts]

    app = build_app(FakeEncoder())
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, 'endpoint')}
    assert routes['/health']()['status'] == 'ok'
    assert routes['/v1/models']()['data'][0]['id'] == 'local-model'
    data = routes['/v1/embeddings'](EmbeddingRequest(input=['a', 'abc'], model='local-model'))
    assert [entry['embedding'] for entry in data['data']] == [[1.0, 2.0], [3.0, 2.0]]
