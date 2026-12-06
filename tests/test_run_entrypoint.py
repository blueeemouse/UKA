import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run([sys.executable, str(ROOT / 'run.py'), *args], text=True, capture_output=True)


def test_dry_run_routes_ssr_and_preserves_options():
    result = run_cli('--method', 'ssr', '--benchmark', 'locomo', '--dry-run', '--n-samples', '3')
    assert result.returncode == 0
    assert 'run_memorybank_score_pruning_locomo.py' in result.stdout
    assert 'memorybank_score_pruning_locomo.yaml' in result.stdout
    assert '--n-samples 3' in result.stdout


def test_document_qa_routes_to_shared_runner():
    result = run_cli('--method', 'memorybank', '--benchmark', 'hotpotqa', '--dry-run')
    assert result.returncode == 0
    assert 'run_document_qa_memory.py' in result.stdout
    assert 'memorybank_docqa_hotpotqa.yaml' in result.stdout


def test_unsupported_combination_fails():
    result = run_cli('--method', 'ssr', '--benchmark', 'not_a_benchmark', '--dry-run')
    assert result.returncode != 0
    assert 'unsupported method/benchmark combination' in result.stderr


def test_all_paper_benchmarks_route_to_the_expected_configs():
    import runpy
    import yaml

    registry = runpy.run_path(str(ROOT / 'run.py'))['RUNS']
    benchmarks = {
        'locomo', 'mab_lme', 'hotpotqa', 'nq_rear',
        'twowikimultihopqa', 'graphrag_bench_medical',
        'graphrag_bench_novel', 'msrs_story',
    }
    for method in ('amem', 'memochat', 'memoryos', 'mem0_g', 'zep', 'mem0', 'memorybank', 'ssr'):
        assert {bench for name, bench in registry if name == method} == benchmarks
        for benchmark in benchmarks:
            script, filename = registry[(method, benchmark)]
            assert (ROOT / 'scripts' / script).is_file()
            experiment = yaml.safe_load((ROOT / 'configs' / 'experiments' / filename).read_text())
            method_ref = experiment['method']['ref']
            dataset_ref = experiment['dataset']['ref']
            assert (ROOT / method_ref).is_file()
            assert (ROOT / dataset_ref).is_file()
            assert Path(dataset_ref).stem == benchmark
            if benchmark not in ('locomo', 'mab_lme'):
                assert script == ('run_zep_document_qa.py' if method == 'zep' else 'run_document_qa_memory.py')
                expected = {'ssr': 'memorybank_score_pruning_docqa', 'mem0_g': 'mem0_g_docqa_neo4j'}.get(method, method + '_docqa')
                assert Path(method_ref).stem == expected
            else:
                expected = {'ssr': 'memorybank_score_pruning', 'mem0_g': 'mem0_g_neo4j' if benchmark == 'mab_lme' else 'mem0_g'}.get(method, method)
                assert Path(method_ref).stem == expected


def test_instance_routes_keep_method_classes_and_dataset_configs():
    import runpy
    import yaml

    registry = runpy.run_path(str(ROOT / 'run.py'))['RUNS']
    benchmarks = ('locomo', 'mab_lme', 'hotpotqa', 'nq_rear', 'twowikimultihopqa',
                  'graphrag_bench_medical', 'graphrag_bench_novel', 'msrs_story')
    expected_classes = {
        ('rsr', True): 'ragbench.methods.memory.mem0_rerank:Mem0RerankMemoryMethod',
        ('rsr', False): 'ragbench.methods.memory.mem0_rerank_document_qa:Mem0RerankDocumentQAMethod',
        ('tcr', True): 'ragbench.methods.memory.amem_temporal:AMemTemporalMethod',
        ('tcr', False): 'ragbench.methods.memory.amem_temporal:AMemTemporalDocumentQAMethod',
    }
    for method in ('rsr', 'tcr'):
        for benchmark in benchmarks:
            runner, config = registry[method, benchmark]
            experiment = yaml.safe_load((ROOT / 'configs/experiments' / config).read_text())
            method_config = yaml.safe_load((ROOT / experiment['method']['ref']).read_text())
            assert Path(experiment['dataset']['ref']).stem == benchmark
            is_conversation = benchmark in ('locomo', 'mab_lme')
            assert method_config['class'] == expected_classes[method, is_conversation]
            if is_conversation:
                assert runner == f"run_{'mem0' if method == 'rsr' else 'amem'}_{'locomo' if benchmark == 'locomo' else 'longmemeval'}.py"
            else:
                assert runner == 'run_document_qa_memory.py'


def test_instructrag_routes_select_one_method_and_complete_benchmark():
    import runpy
    module = runpy.run_path(str(ROOT / 'run.py'))
    registry = module['RUNS']
    for method, variant in module['INSTRUCTRAG_VARIANTS'].items():
        for benchmark, dataset in module['INSTRUCTRAG_BENCHMARKS'].items():
            runner, _ = registry[method, benchmark]
            assert runner == 'run_instructrag_instances.py'
            result = run_cli('--method', method, '--benchmark', benchmark,
                             '--config', str(ROOT / 'configs/experiments/instructrag_suite.example.yaml'),
                             '--dry-run')
            assert result.returncode == 0
            assert f'--datasets {dataset} --instances {variant}' in result.stdout
            assert ' --n ' not in result.stdout


def test_instructrag_requires_config_and_does_not_allow_other_variants():
    result = run_cli('--method', 'efs', '--benchmark', 'locomo', '--dry-run')
    assert result.returncode != 0 and 'requires --config' in result.stderr
    result = run_cli('--method', 'efs', '--benchmark', 'locomo', '--config',
                     str(ROOT / 'configs/experiments/instructrag_suite.example.yaml'),
                     '--dry-run', '--instances', 'baseline')
    assert result.returncode != 0 and 'select one' in result.stderr


def test_instructrag_sample_override_is_forwarded():
    result = run_cli('--method', 'ir_fr', '--benchmark', 'mab_lme', '--config',
                     str(ROOT / 'configs/experiments/instructrag_suite.example.yaml'),
                     '--dry-run', '--n-samples', '2', '--output-dir', '/tmp/test-ir')
    assert result.returncode == 0
    assert '--datasets mab-lme --instances i06 --n 2 --output-dir /tmp/test-ir' in result.stdout


def test_memgpt_uses_formal_agentloop_configs_and_queue_scopes():
    import runpy
    import yaml

    module = runpy.run_path(str(ROOT / 'run.py'))
    registry = module['RUNS']
    expected = {
        'locomo': ('run_memgpt_letta_locomo.py', 'memgpt_agentloop_locomo_qwen35_27b.yaml'),
        'mab_lme': ('run_memgpt_letta_longmemeval.py', 'memgpt_agentloop_mab_lme_qwen35_27b.yaml'),
        'hotpotqa': ('run_document_qa_memory.py', 'memgpt_agentloop_hotpotqa_qwen35_27b.yaml'),
        'nq_rear': ('run_document_qa_memory.py', 'memgpt_agentloop_nq_rear_qwen35_27b.yaml'),
        'twowikimultihopqa': ('run_document_qa_memory.py', 'memgpt_agentloop_2wiki_qwen35_27b.yaml'),
        'graphrag_bench_medical': ('run_document_qa_memory.py', 'memgpt_agentloop_graphrag_bench_medical_qwen35_27b.yaml'),
        'graphrag_bench_novel': ('run_document_qa_memory.py', 'memgpt_agentloop_graphrag_bench_novel_qwen35_27b.yaml'),
        'msrs_story': ('run_document_qa_memory.py', 'memgpt_agentloop_msrs_story_qwen35_27b.yaml'),
    }
    assert {benchmark: registry['memgpt', benchmark] for benchmark in expected} == expected
    for benchmark, (_runner, config) in expected.items():
        experiment = yaml.safe_load((ROOT / 'configs/experiments' / config).read_text())
        method_path = ROOT / experiment['method']['ref']
        method = yaml.safe_load(method_path.read_text())
        assert experiment['method']['overrides'].get('answer_mode', method['config'].get('answer_mode')) == 'agent_loop'


def test_memgpt_scope_and_sample_defaults_live_in_experiment_configs():
    import yaml

    result = run_cli('--method', 'memgpt', '--benchmark', 'graphrag_bench_medical', '--dry-run')
    assert result.returncode == 0
    assert 'memgpt_agentloop_graphrag_bench_medical_qwen35_27b.yaml' in result.stdout
    assert '--disable-thinking' not in result.stdout
    assert '--scope' not in result.stdout and '--n-samples' not in result.stdout
    medical = yaml.safe_load((ROOT / 'configs/experiments/memgpt_agentloop_graphrag_bench_medical_qwen35_27b.yaml').read_text())
    assert medical['dataset']['overrides']['corpus_scope'] == 'subset'
    msrs = yaml.safe_load((ROOT / 'configs/experiments/memgpt_agentloop_msrs_story_qwen35_27b.yaml').read_text())
    assert msrs['dataset']['overrides']['n_samples'] == 260
    result = run_cli('--method', 'memgpt', '--benchmark', 'nq_rear', '--dry-run')
    assert result.returncode == 0
    nq = yaml.safe_load((ROOT / 'configs/datasets/nq_rear.yaml').read_text())
    assert nq['config']['n_samples'] == 1000


def test_tcr_prompt_and_rsr_truncate_variants_are_registered():
    import runpy

    registry = runpy.run_path(str(ROOT / 'run.py'))['RUNS']
    assert set(benchmark for method, benchmark in registry if method == 'tcr_amem_prompt') == {'locomo', 'mab_lme'}
    all_benchmarks = {'locomo', 'mab_lme', 'hotpotqa', 'nq_rear', 'twowikimultihopqa',
                      'graphrag_bench_medical', 'graphrag_bench_novel', 'msrs_story'}
    assert {benchmark for method, benchmark in registry if method == 'tcr_no_link'} == all_benchmarks
    assert {benchmark for method, benchmark in registry if method == 'tcr_no_link_per_query'} == {'locomo', 'mab_lme'}
    expected = {'locomo', 'mab_lme', 'hotpotqa', 'nq_rear', 'twowikimultihopqa',
                'graphrag_bench_medical', 'graphrag_bench_novel', 'msrs_story'}
    assert {benchmark for method, benchmark in registry if method == 'rsr_truncate'} == expected
    for method in ('tcr_amem_prompt', 'rsr_truncate'):
        for benchmark in (benchmark for name, benchmark in registry if name == method):
            runner, config = registry[method, benchmark]
            assert (ROOT / 'scripts' / runner).is_file()
            assert (ROOT / 'configs/experiments' / config).is_file()


def test_fresh_memory_overrides_saved_state_modes():
    result = run_cli('--method', 'rsr_truncate', '--benchmark', 'hotpotqa',
                     '--fresh-memory', '--dry-run')
    assert result.returncode == 0
    assert 'rsr_truncate_hotpotqa_fresh_' in result.stdout
    result = run_cli('--method', 'tcr', '--benchmark', 'locomo',
                     '--fresh-memory', '--dry-run')
    assert result.returncode == 0
    assert 'tcr_locomo_fresh_' in result.stdout
