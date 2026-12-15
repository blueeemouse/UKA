"""Original InstructRAG ICL prompt formatting with HotpotQA/API adapters."""
from __future__ import annotations
import copy, hashlib, importlib.util, inspect, json, re, sys, time
from dataclasses import dataclass
from pathlib import Path
import bm25s
from openai import OpenAI
from transformers import AutoTokenizer
from ragbench.core.method import RAGMethod
from ragbench.core.types import Answer, Trace


FINAL_ANSWER_INSTRUCTION = (
    "\n\nAfter your brief explanation, end with exactly one line in this format:\n"
    "Final answer: <short answer>\n"
    "The short answer must contain only the answer entity, date, number, or a concise phrase, "
    "without explanation or restating the question. For yes/no questions, use only yes or no. "
    "Do not write anything after this final line."
)


def extract_final_answer(output):
    match = re.search(r"(?:^|\s)(?:\*\*)?Final answer:(?:\*\*)?[ \t]*(\S.*)\Z", output.strip(), re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    # Some responses use an explicit short-answer label before their explanation.
    match = re.search(r"(?:^|\n)[ \t]*(?:The )?short answer is:[ \t]*(\S[^\r\n]*)", output, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def source_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    previous=sys.dont_write_bytecode
    sys.dont_write_bytecode=True
    try:spec.loader.exec_module(module)
    finally:sys.dont_write_bytecode=previous
    return module


LONG_INSTRUCTION = '\n\nAfter your brief explanation, end with one line beginning Final answer: followed by a coherent, evidence-grounded answer covering the relevant details. For a summary or synthesis question, give one compact paragraph. Do not write anything after this final answer.'


def normalized(query):
    return ' '.join(query.casefold().split())


@dataclass
class ReaderView:
    prompt: str
    evidence: list[dict]
    truncation: dict


class InstructRAGICL(RAGMethod):
    """InstructRAG-ICL baseline with the main-table reader and index cache."""
    name = 'instructrag_icl'
    requires_corpus_index = False

    def __init__(self,repo,demos_path,base_url,model,answer_format="final", *, long=False, tokenizer_model=None):
        if answer_format not in {"raw", "final"}:raise ValueError(answer_format)
        self.answer_format=answer_format
        self.repo=Path(repo).resolve()
        src=self.repo/'src'
        # Load the author's prompt code and helpers without importing vLLM/training.
        source_module('log_utils',src/'log_utils.py')
        source_module('common_utils',src/'common_utils.py')
        self.data_utils=source_module('_instructrag_data_utils',src/'data_utils.py')
        self.native_metrics=source_module('_instructrag_metrics',src/'metrics.py')
        self.prompt_dict=json.loads((src/'rag.json').read_text())
        self.demos=json.loads(Path(demos_path).read_text())
        if not self.demos or any(not d.get('rationale') for d in self.demos):
            raise ValueError('Original rationale demonstrations are required')
        self.tokenizer=AutoTokenizer.from_pretrained(tokenizer_model or model,local_files_only=True)
        self.tokenizer.model_max_length=4096
        # Adapt chat delimiters; optional final-answer formatting leaves demonstrations intact.
        self.prompt_dict['user_prefix']='<|im_start|>user\n'
        self.prompt_dict['assistant_prefix']='<|im_end|>\n<|im_start|>assistant\n'
        if answer_format == 'final':
            self.prompt_dict['query_prompt'] += FINAL_ANSWER_INSTRUCTION
        self.client=OpenAI(base_url=base_url,api_key='local',timeout=180,max_retries=0)
        self.model=model
        self.provenance=dict(repo=str(self.repo),variant='InstructRAG-ICL',
            source_sha256={str(p.relative_to(self.repo)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [src/'data_utils.py',src/'rag.json',src/'inference.py',src/'metrics.py']},
            demos_path=str(Path(demos_path).resolve()),demos_sha256=hashlib.sha256(Path(demos_path).read_bytes()).hexdigest(),
            demos_source='author dataset/2WikiMultiHopQA/demos.json',demo_count=len(self.demos),
            base_url=base_url,model=model,tokenizer_model=tokenizer_model or model,n_docs=5,temperature=0,seed=42,
            max_model_len=4096,max_generation_tokens=4096,
            retrieval='question-local BM25S 0.2.0 defaults; original 2Wiki uses BM25',
            adaptations=['HotpotQA distractor contexts','cross-dataset original 2Wiki demos',
                         'Qwen model/chat delimiters instead of Llama3','vLLM completion endpoint'],
            prediction_format='raw rationale; no answer extraction')
        if answer_format == 'final':
            self.provenance.update(prediction_format='final answer line; full rationale in trace',
                answer_format_instruction=FINAL_ANSWER_INSTRUCTION,answer_parser='explicit final Final answer: field; optional markdown/inline marker; full suffix, no semantic rewriting')
            self.provenance['adaptations'].append('user-authorized final short-answer format')
        code = inspect.getsource(self.data_utils.format_prompt)
        assert 'prefix_len = len(prefix_tokenized_id)' in code
        code = code.replace('prefix_len = len(prefix_tokenized_id)',
                            'prefix_len = prefix_tokenized_id.shape[-1]')
        exec(compile(code, __file__, 'exec'), self.data_utils.__dict__)
        self.provenance['adaptations'].append('correct prefix token count for original 4096-token truncation budget')
        if long:
            self.prompt_dict['query_prompt'] = self.prompt_dict['query_prompt'].replace(FINAL_ANSWER_INSTRUCTION, LONG_INSTRUCTION)
            self.provenance['answer_format_instruction'] = LONG_INSTRUCTION
        self.cache = {}
        self.events = []

    def format_reader_prompt(self):
        return self.data_utils.format_prompt_with_data_list(
            data_list=[copy.deepcopy(self.example)],dataset_name='2WikiMultiHopQA',
            prompt_dict=self.prompt_dict,tokenizer=self.tokenizer,n_docs=5,
            demos=self.demos,do_rationale_generation=False)[0]

    def generate_from_prompt(self,query,prompt):
        prompt_tokens=len(self.tokenizer.encode(prompt,add_special_tokens=False))
        # Match the original 4096 total context budget; never silently drop demos.
        if prompt_tokens>=4096:raise ValueError(f'Original formatted prompt exceeds 4096-token context: {prompt_tokens}')
        response=self.client.completions.create(model=self.model,prompt=prompt,temperature=0,
            seed=42,max_tokens=min(4096,4096-prompt_tokens),
            extra_body={'stop_token_ids':[self.tokenizer.eos_token_id]})
        output=response.choices[0].text
        if not output.strip():raise RuntimeError('Empty InstructRAG rationale')
        self.last_native_record={'question':query.question,'answers':self.sample.answers,
            'qa_pairs':None,'rationale':output,'prompt':prompt,
            'ctxs':self.example['ctxs'][::-1] if self.example['ctxs'][0]['score']>self.example['ctxs'][1]['score'] else self.example['ctxs']}
        prediction=extract_final_answer(output) if self.answer_format == 'final' else output
        return Answer(prediction),Trace(retrieved_docs=self.selected,prompt=prompt,raw_completion=output,
            token_usage=response.usage.model_dump(),latency_ms=(time.perf_counter()-self.started)*1000,
            extra=dict(provenance=self.provenance,answer_format=self.answer_format,
                       answer_parse_ok=bool(prediction.strip()),final_answer=prediction if self.answer_format == 'final' else None,finish_reason=response.choices[0].finish_reason,
                       rendered_contexts=self.last_native_record['ctxs'],prompt_token_count=prompt_tokens,
                       native_answer_presence=self.native_metrics.exact_presence(self.sample.answers,output)))

    def prepare_sample(self, sample):
        self.started = time.perf_counter()
        self.sample = sample
        self.events = []
        if normalized(sample.question) in {normalized(d['question']) for d in self.demos}:
            raise ValueError('Demo overlaps evaluation')
        docs = sample.context_docs
        if len(docs) < 2 or len({d.doc_id for d in docs}) != len(docs):
            raise ValueError('Expected at least two documents with unique IDs')
        key = sample.metadata.get('corpus_hash')
        if key is None:
            corpus = [(d.doc_id, d.title, d.text) for d in docs]
            key = hashlib.sha256(json.dumps(corpus, ensure_ascii=False).encode()).hexdigest()
        started = time.perf_counter()
        hit = key in self.cache
        if not hit:
            retriever = bm25s.BM25()
            retriever.index(bm25s.tokenize([(d.title or d.doc_id)+' '+d.text for d in docs], show_progress=False), show_progress=False)
            self.cache[key] = retriever
        self.retriever = self.cache[key]
        if len(self.cache) > 12:
            self.cache = {key: self.retriever}
        self.events.append(dict(stage='index', cache_hit=hit, latency_ms=(time.perf_counter()-started)*1000))
        self.search_cache = {}
        self.provenance.update(retrieval_scope=sample.metadata.get('corpus_scope', 'sample'),
                               retrieval='BM25S 0.2.0 defaults; reusable index per corpus')

    def search(self, query):
        start = time.perf_counter()
        key = normalized(query)
        cached = key in self.search_cache
        if not cached:
            indices, scores = self.retriever.retrieve(bm25s.tokenize([query], show_progress=False), k=min(5, len(self.sample.context_docs)), show_progress=False)
            self.search_cache[key] = [(self.sample.context_docs[int(i)], float(score)) for i, score in zip(indices[0], scores[0])]
        hits = self.search_cache[key]
        self.events.append(dict(stage='retrieval', query=query, cache_hit=cached,
                               hits=[dict(doc_id=d.doc_id, score=s) for d, s in hits],
                               latency_ms=(time.perf_counter()-start)*1000))
        return dict(query=query, hits=hits)

    def set_hits(self, hits):
        self.selected = [d for d, _ in hits]
        self.example = dict(question=self.sample.question, ctxs=[dict(title=d.title or d.doc_id, text=d.text, score=s) for d, s in hits])

    def build_reader_view(self):
        # Capture the original formatter's tokenization; no changes to its prompt.
        tokenizer = self.tokenizer
        captures = []
        class Capture:
            model_max_length = tokenizer.model_max_length
            def __call__(self, text, **kwargs):
                result = tokenizer(text, **kwargs)
                captures.append((text, result.input_ids))
                return result
            def decode(self, *a, **kw):
                return tokenizer.decode(*a, **kw)
        prompt = self.data_utils.format_prompt_with_data_list(
            data_list=[copy.deepcopy(self.example)], dataset_name='2WikiMultiHopQA',
            prompt_dict=self.prompt_dict, tokenizer=Capture(), n_docs=5,
            demos=self.demos, do_rationale_generation=False)[0]
        (prefix, prefix_ids), (body, body_ids) = captures
        cut = max(0, body_ids.shape[-1] - (4096-prefix_ids.shape[-1]))
        offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
        start_char = offsets[cut][0] if cut < len(offsets) else len(body)
        contexts = self.example['ctxs']
        selected = self.selected
        if contexts[0]['score'] > contexts[1]['score']:
            contexts, selected = contexts[::-1], selected[::-1]
        evidence, pos = [], 0
        for i, (ctx, doc) in enumerate(zip(contexts, selected), 1):
            block = f"Document {i} (Title: {ctx['title']}): {ctx['text']}"
            assert body[pos:pos+len(block)] == block
            fragment = body[max(pos, start_char):pos+len(block)] if pos+len(block) > start_char else ''
            # Token cuts inside a multibyte character can leave a replacement character.
            # Expose only exact text demonstrably present in the actual reader prompt.
            while fragment and fragment not in prompt:
                fragment = fragment[1:]
            if fragment:
                evidence.append(dict(id=f'D{i}', doc_id=doc.doc_id, text=fragment))
            pos += len(block)+2
        return ReaderView(prompt, evidence, dict(dropped_body_tokens=cut, prefix_tokens=prefix_ids.shape[-1]))

    def finish(self, query, view):
        event = dict(stage='reader', prompt=view.prompt, usage=None)
        self.events.append(event)
        # Record the actual response usage even when downstream parsing/validation fails.
        original_client = self.client
        owner = self
        class RecordedCompletions:
            def create(self, **kwargs):
                event['generation'] = {k:v for k,v in kwargs.items() if k != 'prompt'}
                response = original_client.completions.create(**kwargs)
                event['usage'] = response.usage.model_dump() if response.usage else None
                event['paired_cache_hit'] = getattr(response, '_paired_cache_hit', False)
                event['raw'] = response.choices[0].text
                return response
        class Client:
            completions = RecordedCompletions()
        self.client = Client()
        try:
            answer, trace = self.generate_from_prompt(query, view.prompt)
        finally:
            self.client = original_client
        prediction = (extract_final_answer(trace.raw_completion) or trace.raw_completion.strip()) if self.answer_format == 'final' else trace.raw_completion
        answer.text = prediction
        trace.extra.update(final_answer=prediction, answer_parse_ok=True, parser_revision=2,
                           parser_full_response_fallback=self.answer_format == 'final' and not bool(extract_final_answer(trace.raw_completion)),
                           visible_evidence=view.evidence, truncation=view.truncation,
                           events=copy.deepcopy(self.events))
        trace.token_usage = {k:sum((e.get('usage') or {}).get(k, 0) for e in self.events)
                             for k in ['prompt_tokens','completion_tokens','total_tokens']}
        trace.extra['usage_unknown_calls'] = sum(e.get('usage') is None for e in self.events if e['stage'] in {'reader','controller'})
        trace.latency_ms = (time.perf_counter()-self.started)*1000
        return answer, trace

    def answer(self, query):
        self.set_hits(self.search(query.question)['hits'])
        return self.finish(query, self.build_reader_view())
