"""Classic RAG construction and its MSRS long-answer readout."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ragbench.core.types import Answer


def select_model(benchmark, config):
    llm = config['llm']
    return llm['hotpotqa_model'] if benchmark == 'hotpotqa' else llm['default_model']


def configure(config, args):
    if args.embed_model:
        config['embedder']['model_name_or_path'] = args.embed_model
    if args.device:
        config['retrieval']['device'] = args.device
    if args.reranker_device:
        config['retrieval']['reranker_device'] = args.reranker_device


def prepare_shared(method, sample):
    method.retriever.index_documents(sample.context_docs)


def make_run_id(method_name, benchmark, model, n_samples):
    return f'{method_name}__{benchmark}__qwen25-7b__n{n_samples}__unified'


def _redact_config(value):
    if isinstance(value, dict):
        return {key: ('***' if any(part in key.lower() for part in
                ('api_key', 'password', 'secret', 'access_token', 'auth_token'))
                else _redact_config(child)) for key, child in value.items()}
    if isinstance(value, list):
        return [_redact_config(child) for child in value]
    return value


def write_run_metadata(*, method_name, benchmark, config, experiment_path, dataset_path,
                       dataset_payload, samples, model, base_url, output, run_id):
    settings = config.get('retrieval') or {}
    logs = output / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    resolved = {
        'run_id': run_id, 'method': method_name, 'benchmark': benchmark,
        'experiment_config_path': str(experiment_path), 'dataset_config_path': str(dataset_path),
        'resolved': {'experiment': config, 'dataset': dataset_payload,
                     'run_config': {'invocation': {'command': [sys.executable, *sys.argv], 'cwd': str(Path.cwd())},
                                    'n_samples': len(samples), 'model': model, 'llm_base_url': base_url,
                                    'embedding_model': config['embedder']['model_name_or_path'],
                                    'embedding_device': settings.get('device'),
                                    'reranker_model': (config.get('reranker') or {}).get('model_name_or_path'),
                                    'reranker_device': settings.get('reranker_device'), 'output_dir': str(output)}}}
    (logs / f'{run_id}.config.json').write_text(
        json.dumps(_redact_config(resolved), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def apply_long_answer_reader(method, llm, benchmark, config):
    if benchmark != 'msrs_story':
        return method
    original_answer = method.answer
    summary_tokens = int((config.get('msrs_story') or {}).get('answer_max_tokens', 1024))
    summary_system = (
        'Write a coherent, evidence-grounded summary answering the question. '
        'Include relevant details from the supplied sources. Do not force a '
        'short entity answer. Do not invent facts. Return only the answer, '
        'without source identifiers.'
    )

    def answer_with_summary(query):
        answer, trace = original_answer(query)
        context = '\n\n'.join(f'{doc.title or doc.doc_id}\n{doc.text}' for doc in trace.retrieved_docs)
        response = llm.complete(f'Context:\n{context}\nQuestion: {query.question}',
                                system=summary_system, max_tokens=summary_tokens, temperature=0.0)
        trace.extra.update(intermediate_answer=answer.text, final_reader='shared-summary-reader')
        trace.raw_completion = response.text
        trace.token_usage['prompt_tokens'] = int(trace.token_usage.get('prompt_tokens', 0)) + response.prompt_tokens
        trace.token_usage['completion_tokens'] = int(trace.token_usage.get('completion_tokens', 0)) + response.completion_tokens
        return Answer(response.text), trace

    method.answer = answer_with_summary
    return method
