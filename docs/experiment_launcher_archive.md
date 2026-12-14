# Historical Experiment Launcher Commands

> 历史命令存档：其中 `run_graphrag_bench.py` 和 `run_frames_bench.py` 已从当前整合版移除。

These are archived source copies of experiment-specific shell launchers that were removed from `scripts/`. They document prior runs; use the current `run.py` entry point for new experiments. Machine-specific paths and ports are preserved as historical settings. The hard-coded local Neo4j password in one archived command is replaced with `<NEO4J_PASSWORD>`.

## `eval_magma_qwen35_27b_reuse7b_simplify_8005.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
URL=http://127.0.0.1:8005/v1
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
LOCOMO=magma__locomo__qwen35-27b__reuse-7b-async-20261119
MAB=magma__mab_lme__qwen35-27b__reuse-7b-async-20261119

curl -fsS "${URL}/models" >/dev/null

bash scripts/eval_memory_predictions.sh \
  --benchmark locomo --categories 1,2,3,4 \
  --predictions "${RESULTS}/predictions/${LOCOMO}.jsonl" \
  --output-dir "${RESULTS}" --simplify \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}" &&
bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "${RESULTS}/predictions/${MAB}.jsonl" \
  --output-dir "${RESULTS}" --simplify \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}"

````

## `eval_memory_r2_simplified_serial.sh`

````bash
#!/usr/bin/env bash
# Post-hoc lexical evaluation with Qwen2.5-7B-Instruct answer simplification.
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON="${ROOT}/.venv-eval/bin/python"
SIMPLIFY_URL=http://localhost:8009/v1
SIMPLIFY_MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct

cd "${ROOT}"
export PYTHONUNBUFFERED=1
export NLTK_DATA="${RESULTS}/resources/nltk_data"

run_eval() {
  local benchmark="$1"
  local run_id="$2"
  "${PYTHON}" -u scripts/eval_memory_predictions.py \
    --benchmark "${benchmark}" \
    --predictions "${RESULTS}/predictions/${run_id}.jsonl" \
    --output-dir "${RESULTS}" \
    --no-semantic \
    --simplify \
    --simplify-base-url "${SIMPLIFY_URL}" \
    --simplify-model "${SIMPLIFY_MODEL}" \
    2>&1 | tee "${RESULTS}/logs/${run_id}.simplified_eval_8009.log"
}

run_eval locomo memory_r2__locomo__answer-agent__full__seed42__top10__formal_cachebuild_v1
run_eval mab_lme memory_r2__mab_lme__answer-agent__full__seed42__top10__formal_cachebuild_v1

````

## `eval_qwen35_amem_locomo_mab_snapshot_simplify_8008.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

# Standard existing simplified EM/F1 evaluation for the two conversation
# benchmarks. This is intentionally not the post-hoc LLM-judge pipeline.
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=''

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
URL=http://127.0.0.1:8008/v1
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
LOCOMO=amem__locomo__qwen35-27b__baseline-7b-snapshot-load__8013__20261008-remaining-7b-snapshot-load
MAB=amem__mab_lme__qwen35-27b__baseline-7b-snapshot-load__8013__20261008-remaining-7b-snapshot-load

curl -fsS "${URL}/models" >/dev/null
echo "AMEM_7B_SIMPLIFY_MODEL_READY=1"

bash scripts/eval_memory_predictions.sh \
  --benchmark locomo --categories 1,2,3,4 \
  --predictions "${RESULTS}/predictions/${LOCOMO}.jsonl" \
  --output-dir "${RESULTS}" --simplify \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}"

bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "${RESULTS}/predictions/${MAB}.jsonl" \
  --output-dir "${RESULTS}" --simplify \
  --simplify-base-url "${URL}" --simplify-model "${MODEL}"

echo "AMEM_7B_SIMPLIFY_QUEUE_EXIT=0"

````

## `monitor_search_r1_serial.sh`

````bash
#!/usr/bin/env bash
set -u

logs=(
  /tmp/search-r1-mab-lme-20260918.log
  /tmp/search-r1-2wiki-20260918.log
  /tmp/search-r1-nq-rear-20260918.log
)

while true; do
  clear
  echo "Search-R1 serial monitor"
  date
  echo
  if pgrep -f '[r]un_search_r1_memory.py.*search_r1_mab_lme' >/dev/null; then
    echo "[RUNNING] MAB-LME"
    tail -20 "${logs[0]}"
  elif pgrep -f '[r]un_document_qa_memory.py.*search_r1_docqa_2wikimultihopqa' >/dev/null; then
    echo "[RUNNING] 2WikiMultihopQA-dev"
    tail -20 "${logs[1]}"
  elif pgrep -f '[r]un_document_qa_memory.py.*search_r1_docqa_nq_rear' >/dev/null; then
    echo "[RUNNING] NQ-REAR"
    tail -20 "${logs[2]}"
  else
    echo "[NO ACTIVE STAGE]"
    for log_path in "${logs[@]}"; do
      echo
      echo "--- ${log_path} ---"
      tail -5 "$log_path" 2>/dev/null || true
    done
  fi
  sleep 5
done

````

## `queue_post_graphrag_unified_20260929.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

wait_pid="${1:?usage: $0 CURRENT_GRAPHRAG_JUDGE_PID}"
while kill -0 "$wait_pid" 2>/dev/null; do
  sleep 30
done

base_url="http://127.0.0.1:8014/v1"
model="qwen25-32b-judge"
output_root="results/llm_judge/post_graphrag_unified_qwen25_32b_20260929"
artifact_root="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
methods='Naive RAG,Adaptive-RAG,SubQuery RAG,ReasonRAG,DRAG,RAPTOR,Rerank RAG,GraphRAG,InstructRAG-ICL,Search-R1,RAT,StepSearch,Mem0,Mem0_g,MemGPT,MemoChat,Zep,MemoryBank,MemoryOS,A-Mem'

run_artifact_suite() {
  local benchmark="$1"
  local index="$2"
  local out_dir="$3"
  .venv/bin/python scripts/run_llm_judge_suite.py \
    --artifact-index "$index" \
    --benchmark "$benchmark" \
    --methods "$methods" \
    --judge-protocol unified_llm_score \
    --base-url "$base_url" \
    --model "$model" \
    --output-dir "$out_dir" \
    --workers 4 \
    --timeout 180 \
    --retries 2 \
    --max-tokens 512 \
    --resume
}

echo "Current GraphRAG-Bench judge exited; starting NQ-REAR" >&2
run_artifact_suite \
  nq_rear \
  "$artifact_root/nq_rear_7b_artifacts.md" \
  "$output_root/nq_rear"

echo "NQ-REAR finished; starting MSRS-Story" >&2
run_artifact_suite \
  msrs_story \
  "$artifact_root/msrs_story_7b_artifacts.md" \
  "$output_root/msrs_story"

echo "MSRS-Story finished; building simplified LoCoMo/MAB manifest" >&2
.venv/bin/python scripts/build_simplified_llm_judge_manifest.py \
  --output "$output_root/simplified_manifest.json"

echo "Starting LoCoMo and MAB-LME on existing simplified predictions" >&2
.venv/bin/python scripts/run_llm_judge_suite.py \
  --manifest "$output_root/simplified_manifest.json" \
  --benchmark locomo,mab_lme \
  --base-url "$base_url" \
  --model "$model" \
  --output-dir "$output_root/simplified" \
  --workers 4 \
  --timeout 180 \
  --retries 2 \
  --max-tokens 512 \
  --resume

echo "Post-GraphRAG unified judge queue finished" >&2

````

## `resume_mem0_prepare_only_8005_20261116.sh`

````bash
#!/usr/bin/env bash
# Resume only the Mem0 prepare-only tasks that were incomplete after the
# 2026-11-14 server power loss. New run IDs keep the interrupted Novel runtime
# separate from this retry.
set -uo pipefail

ROOT="/home/lhz/code/LLM-KnowledgeArena"
RESULTS="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
STAMP="20261116_restart1"
LOG_DIR="/tmp/mem0_prepare_only_8005_20261116"
mkdir -p "$LOG_DIR"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=6 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

FAILED=()
run_one() {
  local name="$1"; shift
  echo "===== START $name $(date -Is) ====="
  "$@" 2>&1 | tee "$LOG_DIR/${name}.log"
  local rc=${PIPESTATUS[0]}
  echo "===== END $name rc=$rc $(date -Is) ====="
  if (( rc != 0 )); then FAILED+=("$name:$rc"); fi
}

DOCQA=scripts/run_document_qa_memory.py
API=(--output-dir "$RESULTS" --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only)

run_one mem0_graphrag_novel .venv-mem0/bin/python -u "$DOCQA" --config configs/experiments/mem0_docqa_graphrag_bench_novel.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "mem0_docqa__graphrag_bench_novel__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_locomo .venv-mem0/bin/python -u scripts/run_mem0_locomo.py --config configs/experiments/mem0_locomo.yaml --output-dir "$RESULTS" --run-id "mem0__locomo__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only
run_one mem0_mab_lme .venv-mem0/bin/python -u scripts/run_mem0_longmemeval.py --config configs/experiments/mem0_mab_lme.yaml --output-dir "$RESULTS" --run-id "mem0__mab_lme__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only

printf 'FAILED_RUNS=%s\n' "${FAILED[*]:-none}"

````

## `run_amem_7b_artifact_build_parallel.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

# Five independent 7B A-MEM prepare-only workers.  Each gets one of the five
# MAB-LME conversations plus a disjoint 200-sample range from each DocQA set.
# Artifact names are sample/fingerprint based, so workers safely share each
# dataset's snapshot directory.
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
PORTS=(8006 8007 8008 8009 8012)
RUN_TAG="${1:-$(date +%Y%m%d-%H%M%S)}"

run_worker() {
  local worker="$1" port="$2" start=$((worker * 200)) end=$(((worker + 1) * 200))
  local url="http://127.0.0.1:${port}/v1"
  local prefix="amem_snapshot_build__qwen25-7b__${RUN_TAG}__worker${worker}__port${port}"

  curl -fsS "${url}/models" >/dev/null
  echo "AMEM_ARTIFACT_WORKER_READY worker=${worker} port=${port} range=[${start},${end})"

  "${PYTHON}" -u scripts/run_amem_longmemeval.py \
    --config configs/experiments/amem_snapshot_build_mab_lme_7b_baseline.yaml \
    --output-dir "${RESULTS}" --prepare-only \
    --sample-start "${worker}" --sample-end "$((worker + 1))" \
    --llm-model "${MODEL}" --llm-base-url "${url}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${url}" \
    --disable-thinking --run-id "${prefix}__mab_lme"

  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config configs/experiments/amem_docqa_snapshot_build_hotpotqa_7b_baseline.yaml \
    --output-dir "${RESULTS}" --prepare-only \
    --sample-start "${start}" --sample-end "${end}" \
    --llm-model "${MODEL}" --llm-base-url "${url}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${url}" \
    --disable-thinking --run-id "${prefix}__hotpotqa"

  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config configs/experiments/amem_docqa_snapshot_build_twowikimultihopqa_7b_baseline.yaml \
    --output-dir "${RESULTS}" --prepare-only \
    --sample-start "${start}" --sample-end "${end}" \
    --llm-model "${MODEL}" --llm-base-url "${url}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${url}" \
    --disable-thinking --run-id "${prefix}__twowikimultihopqa"

  echo "AMEM_ARTIFACT_WORKER_EXIT=0 worker=${worker} port=${port}"
}

for worker in "${!PORTS[@]}"; do
  port="${PORTS[$worker]}"
  run_worker "${worker}" "${port}" >"/tmp/amem-7b-artifact-build-${RUN_TAG}-port${port}.log" 2>&1 &
done

wait
echo "AMEM_ARTIFACT_BUILD_PARALLEL_EXIT=0 tag=${RUN_TAG}"

````

## `run_amem_no_link_temporal_docqa_8008.sh`

````bash
#!/usr/bin/env bash

set -u

ROOT=/home/lhz/code/LLM-KnowledgeArena
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON="$ROOT/.venv-amem/bin/python"
LLM_BASE_URL=http://127.0.0.1:8008/v1
RUN_DATE=20261009

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

run_one() {
  local dataset="$1"
  local config="$2"
  local run_id="$3"

  echo "[amem-no-link-temporal] START ${dataset} ${run_id}"
  "$PYTHON" -u "$ROOT/scripts/run_document_qa_memory.py" \
    --config "$ROOT/$config" \
    --output-dir "$RESULTS" \
    --run-id "$run_id" \
    --llm-base-url "$LLM_BASE_URL" \
    --memory-llm-base-url "$LLM_BASE_URL"
  local status=$?
  if [ "$status" -eq 0 ]; then
    echo "[amem-no-link-temporal] DONE ${dataset}"
  else
    echo "[amem-no-link-temporal] FAILED ${dataset} status=${status}"
  fi
  return "$status"
}

failed=0
run_one hotpotqa \
  configs/experiments/amem_no_link_temporal_docqa_hotpotqa.yaml \
  amem_no_link_temporal_docqa__hotpotqa__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one 2wikimultihopqa \
  configs/experiments/amem_no_link_temporal_docqa_twowikimultihopqa.yaml \
  amem_no_link_temporal_docqa__2wikimultihopqa-dev__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one graphrag_bench_medical \
  configs/experiments/amem_no_link_temporal_docqa_graphrag_bench_medical.yaml \
  amem_no_link_temporal_docqa__graphrag_bench_medical__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one graphrag_bench_novel \
  configs/experiments/amem_no_link_temporal_docqa_graphrag_bench_novel.yaml \
  amem_no_link_temporal_docqa__graphrag_bench_novel__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one msrs_story \
  configs/experiments/amem_no_link_temporal_docqa_msrs_story.yaml \
  amem_no_link_temporal_docqa__msrs_story__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one nq_rear \
  configs/experiments/amem_no_link_temporal_docqa_nq_rear.yaml \
  amem_no_link_temporal_docqa__nq_rear__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1

exit "$failed"

````

## `run_amem_temporal_docqa_8008.sh`

````bash
#!/usr/bin/env bash

set -u

ROOT=/home/lhz/code/LLM-KnowledgeArena
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON="$ROOT/.venv-amem/bin/python"
LLM_BASE_URL=http://127.0.0.1:8008/v1
RUN_DATE=20261013

export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

run_one() {
  local dataset="$1"
  local config="$2"
  local run_id="$3"

  echo "[amem-temporal] START ${dataset} ${run_id}"
  "$PYTHON" -u "$ROOT/scripts/run_document_qa_memory.py" \
    --config "$ROOT/$config" \
    --output-dir "$RESULTS" \
    --run-id "$run_id" \
    --llm-base-url "$LLM_BASE_URL" \
    --memory-llm-base-url "$LLM_BASE_URL"
  local status=$?
  if [ "$status" -eq 0 ]; then
    echo "[amem-temporal] DONE ${dataset}"
  else
    echo "[amem-temporal] FAILED ${dataset} status=${status}"
  fi
  return "$status"
}

failed=0
run_one hotpotqa \
  configs/experiments/amem_temporal_docqa_hotpotqa.yaml \
  amem_temporal_docqa__hotpotqa__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one 2wikimultihopqa \
  configs/experiments/amem_temporal_docqa_twowikimultihopqa.yaml \
  amem_temporal_docqa__2wikimultihopqa-dev__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one graphrag_bench_medical \
  configs/experiments/amem_temporal_docqa_graphrag_bench_medical.yaml \
  amem_temporal_docqa__graphrag_bench_medical__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one graphrag_bench_novel \
  configs/experiments/amem_temporal_docqa_graphrag_bench_novel.yaml \
  amem_temporal_docqa__graphrag_bench_novel__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one msrs_story \
  configs/experiments/amem_temporal_docqa_msrs_story.yaml \
  amem_temporal_docqa__msrs_story__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1
run_one nq_rear \
  configs/experiments/amem_temporal_docqa_nq_rear.yaml \
  amem_temporal_docqa__nq_rear__qwen25-7b__llm8008__seed42__top5__${RUN_DATE} || failed=1

exit "$failed"

````

## `run_llama70b_eval_20260808.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

ROOT="/raid5/zhiyangli/LLM-KnowledgeArena"
OUT="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
LOG_DIR="/tmp/llama70b_eval_20260808"
PY="/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python"
GPH_PY="/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python"
MODEL="/raid5/zhiyangli/model/Meta-Llama-3-70B-Instruct"
MODEL_SLUG="meta-llama-3-70b-instruct"
BASE_URL="http://127.0.0.1:8010/v1"
EMBED_URL="http://127.0.0.1:8003/v1"
DATE_TAG="20260808"
RETRIEVER_DEVICE="cpu"

FRAMES_ROOT="/raid5/zhiyangli/benchmark/frames-benchmark"
FRAMES_CACHE="${FRAMES_ROOT}/wiki_articles.local_qa_parquet.jsonl"
TWOWIKI_ROOT="/raid5/zhiyangli/benchmark/2WikiMultihopQA"
HOTPOT_PARQUET="/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet"
TRIVIA_PARQUET="/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet"

mkdir -p "$LOG_DIR"
cd "$ROOT"

endpoint_model_json="$(curl -s "${BASE_URL}/models" || true)"
if [[ "$endpoint_model_json" != *"Meta-Llama-3-70B-Instruct"* ]]; then
  echo "ERROR: ${BASE_URL}/models is not serving Meta-Llama-3-70B-Instruct."
  echo "Observed: ${endpoint_model_json}"
  exit 2
fi

run_eval() {
  local run_id="$1"
  shift
  local metric="$OUT/metrics/${run_id}.json"
  local log="$LOG_DIR/${run_id}.log"
  if [[ -s "$metric" ]]; then
    echo "[$(date -Is)] SKIP existing $run_id"
    return 0
  fi
  echo "[$(date -Is)] START $run_id"
  "$@" >"$log" 2>&1
  echo "[$(date -Is)] DONE  $run_id"
}

run_short_dataset() {
  local dataset="$1"
  local suffix="$2"
  local parquet="$3"
  local ds_arg="$4"

  run_eval "naive_rag__${suffix}__${MODEL_SLUG}__n1000__top5__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_naive_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "naive_rag__${suffix}__${MODEL_SLUG}__n1000__top5__8010__${DATE_TAG}" --no-traces

  run_eval "rerank_rag__${suffix}__${MODEL_SLUG}__n1000__top10to5__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_rerank_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --retrieve-top-k 10 --rerank-top-k 5 \
      --device "$RETRIEVER_DEVICE" --rerank-device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rerank_rag__${suffix}__${MODEL_SLUG}__n1000__top10to5__8010__${DATE_TAG}" --no-traces

  run_eval "subquery_rag__${suffix}__${MODEL_SLUG}__n1000__top5__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_subquery_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "subquery_rag__${suffix}__${MODEL_SLUG}__n1000__top5__8010__${DATE_TAG}" --no-traces

  run_eval "adaptive_rag__${suffix}__${MODEL_SLUG}__n1000__top5_steps2__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_adaptive_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "adaptive_rag__${suffix}__${MODEL_SLUG}__n1000__top5_steps2__8010__${DATE_TAG}" --no-traces

  run_eval "raptor__${suffix}__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset "$ds_arg" --parquet "$parquet" --n 1000 \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 192 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__${suffix}__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__${suffix}__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset "$ds_arg" --parquet "$parquet" --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_llama70b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__${suffix}__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --embed-device cpu --no-sync-ms-input --no-traces

  run_eval "react__${suffix}__${MODEL_SLUG}__n1000__steps6__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_react_${dataset}" \
      --parquet "$parquet" --n 1000 --max-steps 6 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "react__${suffix}__${MODEL_SLUG}__n1000__steps6__8010__${DATE_TAG}" --no-traces

  run_eval "rat__${suffix}__${MODEL_SLUG}__n1000__top3_steps4__8010__${DATE_TAG}" \
    "$PY" -m "scripts.run_rat_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 3 --max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rat__${suffix}__${MODEL_SLUG}__n1000__top3_steps4__8010__${DATE_TAG}" --no-traces
}

run_graphrag_bench_dense_agentic() {
  local subset="$1"
  for method in naive_rag rerank_rag subquery_rag adaptive_rag react rat; do
    local cfg="top5"
    local extra=()
    if [[ "$method" == "rerank_rag" ]]; then
      cfg="top10to5"
      extra=(--retrieve-top-k 10 --rerank-top-k 5 --rerank-device "$RETRIEVER_DEVICE")
    elif [[ "$method" == "adaptive_rag" ]]; then
      cfg="top5_steps2"
      extra=(--multi-step-max-steps 2)
    elif [[ "$method" == "react" ]]; then
      cfg="steps3"
      extra=(--react-max-steps 3)
    elif [[ "$method" == "rat" ]]; then
      cfg="top5_steps2"
      extra=(--rat-max-steps 2)
    fi
    run_eval "${method}__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__${cfg}__8010__${DATE_TAG}" \
      "$PY" -m scripts.run_graphrag_bench \
        --subset "$subset" --method "$method" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__${cfg}__8010__${DATE_TAG}" --no-traces
  done
}

run_graphrag_bench_graph_methods() {
  local subset="$1"
  run_eval "raptor__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset "graphrag-bench-${subset}" --n 1000 \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 192 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset "graphrag-bench-${subset}" --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_llama70b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__graphrag-bench-${subset}__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --embed-device cpu --no-sync-ms-input --no-traces
}

run_frames_dense_agentic() {
  for method in naive_rag rerank_rag subquery_rag adaptive_rag react rat; do
    local cfg="top5"
    local extra=()
    if [[ "$method" == "rerank_rag" ]]; then
      cfg="top10to5"
      extra=(--retrieve-top-k 10 --rerank-top-k 5 --rerank-device "$RETRIEVER_DEVICE")
    elif [[ "$method" == "adaptive_rag" ]]; then
      cfg="top5_steps2"
      extra=(--multi-step-max-steps 2)
    elif [[ "$method" == "react" ]]; then
      cfg="steps6"
      extra=(--react-max-steps 6)
    elif [[ "$method" == "rat" ]]; then
      cfg="top5_steps4"
      extra=(--rat-max-steps 4)
    fi
    run_eval "${method}__frames_localwiki__${MODEL_SLUG}__n172__${cfg}__8010__${DATE_TAG}" \
      "$PY" -m scripts.run_frames_bench \
        --method "$method" --n -1 --skip-missing-articles \
        --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
        --top-k 5 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__frames_localwiki__${MODEL_SLUG}__n172__${cfg}__8010__${DATE_TAG}" --no-traces
  done
}

run_frames_graph_methods() {
  run_eval "raptor__frames_localwiki__${MODEL_SLUG}__n172__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset frames --n -1 --skip-missing-articles \
      --frames-root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 128 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__frames_localwiki__${MODEL_SLUG}__n172__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__frames_localwiki__${MODEL_SLUG}__n172__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset frames --n -1 --skip-missing-articles \
      --frames-root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 128 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_llama70b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__frames_localwiki__${MODEL_SLUG}__n172__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --embed-device cpu --no-sync-ms-input --no-traces
}

run_2wiki_dense_agentic() {
  for method in naive_rag rerank_rag subquery_rag adaptive_rag react rat; do
    local cfg="top5"
    local extra=()
    if [[ "$method" == "rerank_rag" ]]; then
      cfg="top10to5"
      extra=(--retrieve-top-k 10 --rerank-top-k 5 --rerank-device "$RETRIEVER_DEVICE")
    elif [[ "$method" == "adaptive_rag" ]]; then
      cfg="top5_steps2"
      extra=(--multi-step-max-steps 2)
    elif [[ "$method" == "react" ]]; then
      cfg="steps6"
      extra=(--react-max-steps 6)
    elif [[ "$method" == "rat" ]]; then
      cfg="top5_steps4"
      extra=(--rat-max-steps 4)
    fi
    run_eval "${method}__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__${cfg}__8010__${DATE_TAG}" \
      "$PY" -m scripts.run_graphrag_bench \
        --subset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev \
        --method "$method" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__${cfg}__8010__${DATE_TAG}" --no-traces
  done
}

run_2wiki_graph_methods() {
  run_eval "raptor__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev --n 1000 \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 192 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_llama70b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__2wikimultihopqa-dev__${MODEL_SLUG}__n1000__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --embed-device cpu --no-sync-ms-input --no-traces
}

run_short_dataset "hotpotqa" "hotpotqa-distractor" "$HOTPOT_PARQUET" "hotpotqa"
run_short_dataset "triviaqa" "triviaqa" "$TRIVIA_PARQUET" "triviaqa"

for subset in medical novel; do
  run_graphrag_bench_dense_agentic "$subset"
  run_graphrag_bench_graph_methods "$subset"
done

run_frames_dense_agentic
run_frames_graph_methods
run_2wiki_dense_agentic
run_2wiki_graph_methods

echo "[$(date -Is)] ALL DONE"

````

## `run_mab_lme_speed_serial.sh`

````bash
#!/usr/bin/env bash
set -u

ROOT="/home/lhz/code/LLM-KnowledgeArena"
OUT="/raid5/zhiyangli/benchmark/MemoryAgentBench/results/mab-lme-speed-8007"
DATA="/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl"
MODEL="/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
EMBED="/raid5/zhiyangli/model/all-MiniLM-L6-v2"
BASE_URL="http://localhost:8007/v1"
TIMEOUT_SECONDS="${MAB_METHOD_TIMEOUT:-3600}"

mkdir -p "$OUT/logs"
cd "$ROOT"

run_one() {
    local method="$1"
    local venv="$2"
    echo "===== START ${method} $(date -Is) =====" | tee "$OUT/logs/${method}.log"
    timeout --signal=TERM "$TIMEOUT_SECONDS" \
        "$venv/bin/python" scripts/run_memoryagentbench_lme_speed_smoke.py \
        --method "$method" \
        --data-path "$DATA" \
        --context-index 0 \
        --llm-model "$MODEL" \
        --llm-base-url "$BASE_URL" \
        --embed-model "$EMBED" \
        --output-dir "$OUT/runtime" \
        2>&1 | tee -a "$OUT/logs/${method}.log"
    local status=${PIPESTATUS[0]}
    echo "===== END ${method} status=${status} $(date -Is) =====" | tee -a "$OUT/logs/${method}.log"
}

# Deliberately serial: all methods use the same local 7B endpoint on port 8007.
run_one mem0 .venv-mem0
run_one mem0_g .venv-mem0_g
run_one amem .venv-amem
run_one raptor .venv-raptor

echo "===== ALL METHODS FINISHED $(date -Is) ====="

````

## `run_magma_qwen35_27b_reuse7b_async.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
PY=/raid5/lhz/venvs/LLM-KnowledgeArena/.venv-amem/bin/python
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results

# MAGMA's local MiniLM query encoder is CPU-only in .venv-amem today. If this
# environment gains CUDA support, constrain its embedding work to GPU 0.
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_hotpotqa_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__hotpotqa__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_nq_rear_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__nq_rear__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_twowikimultihopqa_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__twowikimultihopqa__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_graphrag_bench_medical_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__graphrag_bench_medical__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_graphrag_bench_novel_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__graphrag_bench_novel__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_document_qa_memory.py \
  --config configs/experiments/magma_docqa_msrs_story_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma_docqa__msrs_story__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_magma_locomo.py \
  --config configs/experiments/magma_locomo_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma__locomo__qwen35-27b__reuse-7b-async-20261119

"$PY" scripts/run_magma_mab_lme.py \
  --config configs/experiments/magma_mab_lme_qwen35_27b_reuse7b_async.yaml \
  --output-dir "$RESULTS" \
  --run-id magma__mab_lme__qwen35-27b__reuse-7b-async-20261119

````

## `run_mem0_g_2wiki_then_simplify_27b.sh`

````bash
#!/usr/bin/env bash
# Run the final Mem0-G 27B inference, then simplify the two completed memory benchmarks.
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM_27B=http://127.0.0.1:8013/v1
SIMPLIFIER=http://127.0.0.1:8010/v1
SIMPLIFIER_MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
GRAPH_STATE="$ROOT/graph_states/mem0_g__2wikimultihopqa-dev__qwen25-7b__graph-parallel-8010-8011__20261012-v3.json"
RUN_ID=mem0_g_docqa__2wikimultihopqa-dev__qwen35-27b__reuse-7bgraph-27bvector__8013__20261013

.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_g_docqa_twowikimultihopqa_qwen35_27b_reuse_7717.yaml \
  --n-samples 1000 --scope sample --output-dir "$ROOT" --run-id "$RUN_ID" \
  --llm-base-url "$LLM_27B" --memory-llm-base-url "$LLM_27B" \
  --disable-thinking --load-graph-state "$GRAPH_STATE"

CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh \
  --benchmark locomo \
  --predictions "$ROOT/predictions/mem0_g__locomo__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011.jsonl" \
  --output-dir "$ROOT" --simplify \
  --simplify-base-url "$SIMPLIFIER" --simplify-model "$SIMPLIFIER_MODEL"

CUDA_VISIBLE_DEVICES='' bash scripts/eval_memory_predictions.sh \
  --benchmark mab_lme \
  --predictions "$ROOT/predictions/mem0_g__mab_lme__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011.jsonl" \
  --output-dir "$ROOT" --simplify \
  --simplify-base-url "$SIMPLIFIER" --simplify-model "$SIMPLIFIER_MODEL"

````

## `run_mem0_g_nq_rear_prepare_only_20261117.sh`

````bash
#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
ROOT=/raid5/lhz/neo4j/mem0g-prepare-only-20261117/nq_rear
CONTAINER=neo4j-mem0g-prep-nq_rear-20261117
RUN_ID=mem0_g_docqa__nq_rear__qwen25-7b__prepare-only__8005__20261117
LOG="$RESULTS/logs/mem0_g_prepare_only_20261117/nq_rear.log"

mkdir -p "$ROOT/data" "$ROOT/logs" "$ROOT/plugins" "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

if docker inspect "$CONTAINER" >/dev/null 2>&1; then
  echo "Refusing to reuse existing container $CONTAINER" >&2
  exit 1
fi

docker run -d --name "$CONTAINER" \
  -p 7702:7687 -p 7502:7474 \
  -v "$ROOT/data:/data" -v "$ROOT/logs:/logs" -v "$ROOT/plugins:/plugins" \
  -e NEO4J_AUTH=neo4j/neo4jneo4j \
  -e NEO4J_dbms_transaction_timeout=300s \
  -e NEO4J_db_transaction_timeout=300s \
  -e 'NEO4J_PLUGINS=["apoc"]' neo4j:5

ready=0
for _ in $(seq 1 90); do
  if docker exec "$CONTAINER" cypher-shell -u neo4j -p neo4jneo4j 'RETURN 1' >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "Neo4j did not become ready: $CONTAINER" >&2
  exit 1
fi
echo "Fresh Neo4j ready at bolt://localhost:7702; data=$ROOT/data"

export CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
.venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/mem0_g_docqa_nq_rear_8007.yaml \
  --n-samples 1000 --scope shared \
  --output-dir "$RESULTS" --run-id "$RUN_ID" \
  --llm-base-url http://localhost:8005/v1 \
  --memory-llm-base-url http://localhost:8005/v1 \
  --neo4j-url bolt://localhost:7702 \
  --prepare-only

````

## `run_mem0_g_prepare_only_lanes_20261117.sh`

````bash
#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

LANE="${1:?usage: $0 lane_a|lane_b|lane_c}"
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
NEO4J_ROOT=/raid5/lhz/neo4j/mem0g-prepare-only-20261117
LOG_ROOT="$RESULTS/logs/mem0_g_prepare_only_20261117"
PASSWORD=<NEO4J_PASSWORD>

mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/${LANE}.log") 2>&1

start_neo4j() {
  local bench="$1" bolt_port="$2" http_port="$3"
  local name="neo4j-mem0g-prep-${bench}-lane2-20261117"
  local root="$NEO4J_ROOT/${bench}_lane2"
  if docker inspect "$name" >/dev/null 2>&1; then
    echo "Refusing to reuse existing container $name" >&2
    return 1
  fi
  mkdir -p "$root/data" "$root/logs" "$root/plugins"
  docker run -d --name "$name" \
    -p "${bolt_port}:7687" -p "${http_port}:7474" \
    -v "$root/data:/data" -v "$root/logs:/logs" -v "$root/plugins:/plugins" \
    -e "NEO4J_AUTH=neo4j/${PASSWORD}" \
    -e NEO4J_dbms_transaction_timeout=300s \
    -e NEO4J_db_transaction_timeout=300s \
    -e 'NEO4J_PLUGINS=["apoc"]' neo4j:5
  local ready=0
  for _ in $(seq 1 90); do
    if docker exec "$name" cypher-shell -u neo4j -p "$PASSWORD" 'RETURN 1' >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "$ready" != 1 ]]; then
    echo "Neo4j did not become ready: $name" >&2
    return 1
  fi
  echo "Fresh Neo4j ready: $name bolt://localhost:${bolt_port} data=$root/data"
}

stop_neo4j() {
  local bench="$1"
  docker stop "neo4j-mem0g-prep-${bench}-lane2-20261117" >/dev/null
  echo "Stopped and retained Neo4j data for $bench"
}

run_docqa() {
  local bench="$1" port="$2" bolt="$3" config="$4" n="$5" scope="$6"
  local run_id="mem0_g_docqa__${bench}__qwen25-7b__prepare-only__${port}__20261117"
  echo "START $bench $(date -Is) endpoint=$port run_id=$run_id"
  CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
    .venv-mem0_g/bin/python -u scripts/run_document_qa_memory.py \
      --config "$config" --n-samples "$n" --scope "$scope" \
      --output-dir "$RESULTS" --run-id "$run_id" \
      --llm-base-url "http://localhost:${port}/v1" \
      --memory-llm-base-url "http://localhost:${port}/v1" \
      --neo4j-url "bolt://localhost:${bolt}" --prepare-only \
      >"$LOG_ROOT/${bench}_lane2.log" 2>&1
  echo "DONE $bench $(date -Is)"
}

run_conversation() {
  local bench="$1" port="$2" bolt="$3" config="$4" runner="$5"
  local run_id="mem0_g__${bench}__qwen25-7b__prepare-only__${port}__20261117"
  echo "START $bench $(date -Is) endpoint=$port run_id=$run_id"
  CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 \
    .venv-mem0_g/bin/python -u "$runner" --config "$config" \
      --output-dir "$RESULTS" --run-id "$run_id" \
      --llm-base-url "http://localhost:${port}/v1" \
      --memory-llm-base-url "http://localhost:${port}/v1" --prepare-only \
      >"$LOG_ROOT/${bench}_lane2.log" 2>&1
  echo "DONE $bench $(date -Is)"
}

case "$LANE" in
  lane_a)
    start_neo4j graphrag_novel 7701 7501
    run_docqa graphrag_bench_novel 8006 7701 configs/experiments/mem0_g_docqa_graphrag_bench_novel_8011.yaml 1000 subset
    stop_neo4j graphrag_novel
    start_neo4j twowiki 7704 7504
    run_docqa 2wikimultihopqa 8006 7704 configs/experiments/mem0_g_docqa_neo4j_twowikimultihopqa.yaml 1000 sample
    stop_neo4j twowiki
    ;;
  lane_b)
    start_neo4j graphrag_medical 7700 7500
    run_docqa graphrag_bench_medical 8007 7700 configs/experiments/mem0_g_docqa_graphrag_bench_medical_8011.yaml 1000 subset
    stop_neo4j graphrag_medical
    start_neo4j mab_lme_lane2 7694 7494
    run_conversation mab_lme 8007 7694 configs/experiments/mem0_g_neo4j_mab_lme_rerun.yaml scripts/run_mem0_g_longmemeval.py
    stop_neo4j mab_lme_lane2
    start_neo4j locomo_lane2 7693 7493
    run_conversation locomo 8007 7693 configs/experiments/mem0_g_neo4j_locomo_rerun.yaml scripts/run_mem0_g_locomo.py
    stop_neo4j locomo_lane2
    ;;
  lane_c)
    start_neo4j msrs_story 7703 7503
    run_docqa msrs_story 8008 7703 configs/experiments/mem0_g_docqa_msrs_story_8007.yaml 260 shared
    stop_neo4j msrs_story
    start_neo4j hotpotqa_lane2 7705 7505
    run_docqa hotpotqa 8008 7705 configs/experiments/mem0_g_docqa_neo4j_hotpotqa.yaml 1000 sample
    stop_neo4j hotpotqa_lane2
    ;;
  *)
    echo "Unknown lane: $LANE" >&2
    exit 2
    ;;
esac

echo "${LANE} finished $(date -Is)"

````

## `run_mem0_g_qwen35_27b_reuse_remaining_docqa.sh`

````bash
#!/usr/bin/env bash
# Continue the Qwen3.5-27B Mem0-G answer queue after the 2Wiki graph is rebuilt.
# Excludes completed LoCoMo/MAB-LME/HotpotQA and the currently incomplete 2Wiki graph.
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM=http://127.0.0.1:8013/v1
PY=.venv-mem0_g/bin/python

$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_nq_rear_qwen35_27b_reuse.yaml --n-samples 1000 --scope shared --output-dir "$ROOT" --run-id mem0_g_docqa__nq_rear__qwen35-27b__reuse-7bgraph-27bvector__8013__20261012 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/lhz/neo4j/mem0g/nq-rear/qwen25-7b-8007/graph_state.json --allow-partial-graph-state
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_msrs_story_qwen35_27b_reuse.yaml --n-samples 260 --scope shared --output-dir "$ROOT" --run-id mem0_g_docqa__msrs_story__qwen35-27b__reuse-7bgraph-27bvector__8013__20261012 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/lhz/neo4j/mem0g/msrs-story/qwen25-7b-8007/graph_state.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_graphrag_bench_medical_qwen35_27b_reuse.yaml --n-samples 1000 --scope subset --output-dir "$ROOT" --run-id mem0_g_docqa__graphrag_bench_medical__qwen35-27b__reuse-7bgraph-27bvector__8013__20261012 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__graphrag_bench_medical__qwen25-7b__n1000__8011__isolated_20260918.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_graphrag_bench_novel_qwen35_27b_reuse.yaml --n-samples 1000 --scope subset --output-dir "$ROOT" --run-id mem0_g_docqa__graphrag_bench_novel__qwen35-27b__reuse-7bgraph-27bvector__8013__20261012 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__graphrag_bench_novel__qwen25-7b__n1000__8011__isolated_20260919.json

````

## `run_mem0_g_qwen35_27b_reuse_serial.sh`

````bash
#!/usr/bin/env bash
# Qwen3.5-27B answer-only Mem0-G queue: reuse 7B Neo4j graphs and 27B Mem0 vectors.
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export CUDA_VISIBLE_DEVICES=4 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM=http://127.0.0.1:8013/v1
PY=.venv-mem0_g/bin/python

$PY -u scripts/run_mem0_g_locomo.py \
  --config configs/experiments/mem0_g_locomo_qwen35_27b_reuse.yaml \
  --output-dir "$ROOT" --run-id mem0_g__locomo__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 \
  --llm-base-url "$LLM" --memory-llm-base-url "$LLM" \
  --load-graph-state /raid5/lhz/neo4j/mem0g/locomo/qwen25-7b-8012/graph_state.json \
  --allow-partial-graph-state

$PY -u scripts/run_mem0_g_longmemeval.py \
  --config configs/experiments/mem0_g_mab_lme_qwen35_27b_reuse.yaml \
  --output-dir "$ROOT" --run-id mem0_g__mab_lme__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 \
  --llm-base-url "$LLM" --memory-llm-base-url "$LLM" \
  --load-graph-state /raid5/lhz/neo4j/mem0g/mab_lme/qwen25-7b-parallel-8007-8012/graph_state_reuse_partial_all.json \
  --allow-partial-graph-state

$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_hotpotqa_qwen35_27b_reuse.yaml --n-samples 1000 --scope sample --output-dir "$ROOT" --run-id mem0_g_docqa__hotpotqa__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__hotpotqa__qwen25-7b__n1000__8012__isolated_gpu7_v2.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_twowikimultihopqa_qwen35_27b_reuse.yaml --n-samples 1000 --scope sample --output-dir "$ROOT" --run-id mem0_g_docqa__2wikimultihopqa-dev__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__2wikimultihopqa-dev__qwen25-7b__n1000__8012__isolated_gpu7_v2.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_nq_rear_qwen35_27b_reuse.yaml --n-samples 1000 --scope shared --output-dir "$ROOT" --run-id mem0_g_docqa__nq_rear__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/lhz/neo4j/mem0g/nq-rear/qwen25-7b-8007/graph_state.json --allow-partial-graph-state
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_msrs_story_qwen35_27b_reuse.yaml --n-samples 260 --scope shared --output-dir "$ROOT" --run-id mem0_g_docqa__msrs_story__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/lhz/neo4j/mem0g/msrs-story/qwen25-7b-8007/graph_state.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_graphrag_bench_medical_qwen35_27b_reuse.yaml --n-samples 1000 --scope subset --output-dir "$ROOT" --run-id mem0_g_docqa__graphrag_bench_medical__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__graphrag_bench_medical__qwen25-7b__n1000__8011__isolated_20260918.json
$PY -u scripts/run_document_qa_memory.py --config configs/experiments/mem0_g_docqa_graphrag_bench_novel_qwen35_27b_reuse.yaml --n-samples 1000 --scope subset --output-dir "$ROOT" --run-id mem0_g_docqa__graphrag_bench_novel__qwen35-27b__reuse-7bgraph-27bvector__8013__20261011 --llm-base-url "$LLM" --memory-llm-base-url "$LLM" --disable-thinking --load-graph-state /raid5/zhiyangli/LLM-KnowledgeArena-Results/graph_states/mem0_g_docqa_neo4j__graphrag_bench_novel__qwen25-7b__n1000__8011__isolated_20260919.json

````

## `run_mem0_qwen25_snapshot_load_8008.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PY=.venv-mem0/bin/python
MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct
BASE=http://localhost:8008/v1

run_load() {
  local config=$1
  local n_samples=$2
  local scope=$3
  local run_id=$4
  "$PY" -u scripts/run_document_qa_memory.py \
    --config "$config" \
    --n-samples "$n_samples" \
    --scope "$scope" \
    --output-dir "$R" \
    --run-id "$run_id" \
    --llm-base-url "$BASE" \
    --llm-model "$MODEL" \
    --memory-llm-base-url "$BASE" \
    --memory-llm-model "$MODEL" \
    --disable-thinking
}

run_load configs/experiments/mem0_docqa_nq_rear_qwen35_27b_snapshot_load.yaml \
  1000 shared mem0_docqa__nq_rear__qwen25-7b__snapshot-load__8008__20261005
run_load configs/experiments/mem0_docqa_msrs_story_qwen35_27b_snapshot_load.yaml \
  260 shared mem0_docqa__msrs_story__qwen25-7b__snapshot-load__8008__20261005
run_load configs/experiments/mem0_docqa_graphrag_bench_medical_qwen35_27b_snapshot_load.yaml \
  1000 subset mem0_docqa__graphrag_bench_medical__qwen25-7b__snapshot-load__8008__20261005
run_load configs/experiments/mem0_docqa_graphrag_bench_novel_qwen35_27b_snapshot_load.yaml \
  1000 subset mem0_docqa__graphrag_bench_novel__qwen25-7b__snapshot-load__8008__20261005

echo MEM0_QWEN25_SNAPSHOT_LOAD_DONE

````

## `run_memgpt_qwen35_27b_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-letta/bin/python
URL=http://127.0.0.1:8013/v1
MODEL=qwen35-27b
MEMORY_MODEL=/raid5/zhiyangli/model/Qwen3.5-27B
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="$(date +%Y%m%d-%H%M%S)"

curl -fsS "${URL}/models" >/dev/null
curl -fsS http://127.0.0.1:8283/v1/health >/dev/null
curl -fsS http://127.0.0.1:7999/health >/dev/null
echo "MEMGPT_QWEN35_MODEL_READY=1"
echo "MEMGPT_LETTA_8283_READY=1"
echo "MEMGPT_EMBEDDING_7999_READY=1"
echo "MEMGPT_ANSWER_MODE=agent_loop"

run_conversation() {
  local dataset="$1" config="$2" runner="$3"
  "${PYTHON}" -u "${runner}" \
    --config "${config}" --output-dir "${RESULTS}" \
    --answer-mode agent_loop \
    --memory-llm-model "${MEMORY_MODEL}" --memory-llm-base-url "${URL}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --run-id "memgpt_agentloop__${dataset}__${MODEL}__8013__${RUN_TAG}"
}

run_docqa() {
  local dataset="$1" config="$2"
  shift 2
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" --output-dir "${RESULTS}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --memory-llm-model "${MEMORY_MODEL}" --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "memgpt_agentloop__${dataset}__${MODEL}__8013__${RUN_TAG}" "$@"
}

echo "MEMGPT_QWEN35_QUEUE_START=$(date -Is)"
run_conversation locomo configs/experiments/memgpt_agentloop_locomo_qwen35_27b.yaml scripts/run_memgpt_letta_locomo.py
run_conversation mab_lme configs/experiments/memgpt_agentloop_mab_lme_qwen35_27b.yaml scripts/run_memgpt_letta_longmemeval.py
run_docqa 2wikimultihopqa-dev configs/experiments/memgpt_agentloop_2wiki_qwen35_27b.yaml
run_docqa hotpotqa configs/experiments/memgpt_agentloop_hotpotqa_qwen35_27b.yaml
run_docqa graphrag_bench_medical configs/experiments/memgpt_agentloop_graphrag_bench_medical_qwen35_27b.yaml --scope subset
run_docqa graphrag_bench_novel configs/experiments/memgpt_agentloop_graphrag_bench_novel_qwen35_27b.yaml --scope subset
run_docqa nq_rear configs/experiments/memgpt_agentloop_nq_rear_qwen35_27b.yaml --scope shared --n-samples 1000
run_docqa msrs_story configs/experiments/memgpt_agentloop_msrs_story_qwen35_27b.yaml --scope shared --n-samples 260
echo "MEMGPT_QWEN35_QUEUE_EXIT=0"

````

## `run_memory_r2_formal_build_serial.sh`

````bash
#!/usr/bin/env bash
# First-pass Memory-R2 cache build queue. Runs serially because both stages
# share the two served vLLM models.
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
CACHE_ROOT="${OUTPUT_DIR}/cache/memory-r2"
PYTHON="${ROOT}/.venv/bin/python"
RUN_TAG="${RUN_TAG:-formal_cachebuild_v1}"
ANSWER_MODEL=/raid5/lhz/models/Memory-R2-answer-agent
ANSWER_BASE_URL=http://localhost:8009/v1
MANAGER_MODEL=/raid5/lhz/models/Memory-R2
MANAGER_BASE_URL=http://localhost:8008/v1

cd "${ROOT}"
export PYTHONUNBUFFERED=1
# The served agents use their configured endpoints; place the local MiniLM
# embedding model in the runner process on GPU 7.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
mkdir -p "${OUTPUT_DIR}/logs" "${CACHE_ROOT}"

run_docqa() {
  local benchmark="$1"
  local config="$2"
  local run_id="memory_r2_docqa__${benchmark}__answer-agent__n1000__seed42__top5__${RUN_TAG}"
  local cache_dir="${CACHE_ROOT}/${benchmark}"

  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-id "${run_id}" \
    --llm-model "${ANSWER_MODEL}" \
    --llm-base-url "${ANSWER_BASE_URL}" \
    --manager-llm-model "${MANAGER_MODEL}" \
    --manager-llm-base-url "${MANAGER_BASE_URL}" \
    --memory-snapshot-mode save \
    --memory-snapshot-dir "${cache_dir}" \
    2>&1 | tee "${OUTPUT_DIR}/logs/${run_id}.console.log"
}

run_docqa graphrag-medical configs/experiments/memory_r2_docqa_graphrag_bench_medical.yaml
run_docqa msrs-story configs/experiments/memory_r2_docqa_msrs_story.yaml
run_docqa graphrag-novel configs/experiments/memory_r2_docqa_graphrag_bench_novel.yaml

````

## `run_memory_r2_formal_memory_build_serial.sh`

````bash
#!/usr/bin/env bash
# Second formal Memory-R2 cache-build queue: conversation-memory benchmarks.
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
CACHE_ROOT="${OUTPUT_DIR}/cache/memory-r2"
PYTHON="${ROOT}/.venv/bin/python"
RUN_TAG="${RUN_TAG:-formal_cachebuild_v1}"
ANSWER_MODEL=/raid5/lhz/models/Memory-R2-answer-agent
ANSWER_BASE_URL=http://localhost:8009/v1
MANAGER_MODEL=/raid5/lhz/models/Memory-R2
MANAGER_BASE_URL=http://localhost:8008/v1

cd "${ROOT}"
export PYTHONUNBUFFERED=1
# Run the in-process MiniLM embedder on GPU 7; manager and answer requests use
# the separately served vLLM endpoints above.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
mkdir -p "${OUTPUT_DIR}/logs" "${CACHE_ROOT}"

"${PYTHON}" -u scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2__locomo__answer-agent__full__seed42__top10__${RUN_TAG}" \
  --llm-model "${ANSWER_MODEL}" \
  --llm-base-url "${ANSWER_BASE_URL}" \
  --manager-llm-model "${MANAGER_MODEL}" \
  --manager-llm-base-url "${MANAGER_BASE_URL}" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "${CACHE_ROOT}/locomo" \
  2>&1 | tee "${OUTPUT_DIR}/logs/memory_r2__locomo__answer-agent__full__seed42__top10__${RUN_TAG}.console.log"

"${PYTHON}" -u scripts/run_memory_r2_mab_lme.py \
  --config configs/experiments/memory_r2_mab_lme.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2__mab_lme__answer-agent__full__seed42__top10__${RUN_TAG}" \
  --llm-model "${ANSWER_MODEL}" \
  --llm-base-url "${ANSWER_BASE_URL}" \
  --manager-llm-model "${MANAGER_MODEL}" \
  --manager-llm-base-url "${MANAGER_BASE_URL}" \
  --memory-snapshot-mode save \
  --memory-snapshot-dir "${CACHE_ROOT}/mab-lme" \
  2>&1 | tee "${OUTPUT_DIR}/logs/memory_r2__mab_lme__answer-agent__full__seed42__top10__${RUN_TAG}.console.log"

````

## `run_memory_r2_locomo_hotpot_nq_msrs_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON="${ROOT}/.venv/bin/python"

cd "${ROOT}"
export PYTHONUNBUFFERED=1
# The vLLM server is on physical GPU 1; keep the in-process embedding model on GPU 0.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON}" -u scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2__locomo__memory-r2-7b__full__seed42__top10__ctxunit20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_hotpotqa.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__hotpotqa__memory-r2-7b__n1000__seed42__top5__ctxunit20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_nq_rear.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__nq_rear__memory-r2-7b__n1000__seed42__top5__ctxunit20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_msrs_story.yaml \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__msrs_story__memory-r2-7b__full__seed42__top5__ctxunit20261022

````

## `run_memory_r2_locomo_nq_msrs_ctxguard_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
BASE_URL=http://localhost:8015/v1
PYTHON="${ROOT}/.venv/bin/python"

cd "${ROOT}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON}" -u scripts/run_memory_r2_locomo.py \
  --config configs/experiments/memory_r2_locomo.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2__locomo__memory-r2-7b__full__seed42__top10__ctxexact20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_nq_rear.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__nq_rear__memory-r2-7b__n1000__seed42__top5__ctxexact20261022

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_msrs_story.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id memory_r2_docqa__msrs_story__memory-r2-7b__full__seed42__top5__ctxexact20261022

````

## `run_memory_r2_mab_graphrag_2wiki_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
BASE_URL=http://localhost:8010/v1
PYTHON="${ROOT}/.venv/bin/python"
RUN_TAG="${RUN_TAG:-ctxunit20261022}"

cd "${ROOT}"
export PYTHONUNBUFFERED=1
# Keep the in-process embedding model on GPU 0. This queue uses port 8010 and
# runs independently from the other serial queue on port 8015.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

"${PYTHON}" -u scripts/run_memory_r2_mab_lme.py \
  --config configs/experiments/memory_r2_mab_lme.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2__mab_lme__memory-r2-7b__full__seed42__top10__${RUN_TAG}"

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_medical.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2_docqa__graphrag_bench_medical__memory-r2-7b__n1000__seed42__top5__${RUN_TAG}"

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_graphrag_bench_novel.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2_docqa__graphrag_bench_novel__memory-r2-7b__n1000__seed42__top5__${RUN_TAG}"

"${PYTHON}" -u scripts/run_document_qa_memory.py \
  --config configs/experiments/memory_r2_docqa_twowikimultihopqa.yaml \
  --llm-base-url "${BASE_URL}" \
  --manager-llm-base-url "${BASE_URL}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-id "memory_r2_docqa__twowikimultihopqa__memory-r2-7b__n1000__seed42__top5__${RUN_TAG}"

````

## `run_memory_r2_remaining_docqa_serial.sh`

````bash
#!/usr/bin/env bash
# Remaining formal Memory-R2 DocQA cache-build queue.
set -euo pipefail

ROOT=/home/lhz/code/LLM-KnowledgeArena
OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
CACHE_ROOT="${OUTPUT_DIR}/cache/memory-r2"
PYTHON="${ROOT}/.venv/bin/python"
RUN_TAG="${RUN_TAG:-formal_cachebuild_v1}"
ANSWER_MODEL=/raid5/lhz/models/Memory-R2-answer-agent
ANSWER_BASE_URL=http://localhost:8009/v1
MANAGER_MODEL=/raid5/lhz/models/Memory-R2
MANAGER_BASE_URL=http://localhost:8008/v1

cd "${ROOT}"
export PYTHONUNBUFFERED=1
# Keep the in-process MiniLM embedder on GPU 7; vLLM serves the agents on 8008/8009.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
mkdir -p "${OUTPUT_DIR}/logs" "${CACHE_ROOT}"

run_docqa() {
  local benchmark="$1"
  local config="$2"
  local run_id="memory_r2_docqa__${benchmark}__answer-agent__n1000__seed42__top5__${RUN_TAG}"

  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${OUTPUT_DIR}" \
    --run-id "${run_id}" \
    --llm-model "${ANSWER_MODEL}" \
    --llm-base-url "${ANSWER_BASE_URL}" \
    --manager-llm-model "${MANAGER_MODEL}" \
    --manager-llm-base-url "${MANAGER_BASE_URL}" \
    --memory-snapshot-mode save \
    --memory-snapshot-dir "${CACHE_ROOT}/${benchmark}" \
    2>&1 | tee "${OUTPUT_DIR}/logs/${run_id}.console.log"
}

run_docqa hotpotqa configs/experiments/memory_r2_docqa_hotpotqa.yaml
run_docqa nq-rear configs/experiments/memory_r2_docqa_nq_rear.yaml
run_docqa twowikimultihopqa configs/experiments/memory_r2_docqa_twowikimultihopqa.yaml

````

## `run_memorybank_prepare_only_8005.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

# Prepare-only accounting runs for MemoryBank on the currently available 7B
# endpoint.  No answer generation, predictions, or QA traces are produced.
ROOT="/home/lhz/code/LLM-KnowledgeArena"
RESULTS="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
PYTHON="${ROOT}/.venv-mem0/bin/python"
MODEL="/raid5/zhiyangli/model/Qwen2.5-7B-Instruct"
URL="http://127.0.0.1:8005/v1"
STAMP="20261111"

run_prepare() {
  local config="$1"
  local run_id="$2"
  "${PYTHON}" -u "${ROOT}/scripts/run_document_qa_memory.py" \
    --config "${ROOT}/${config}" \
    --prepare-only \
    --output-dir "${RESULTS}" \
    --run-id "${run_id}" \
    --llm-base-url "${URL}" \
    --memory-llm-base-url "${URL}" \
    --memory-llm-model "${MODEL}"
}

# Shared-corpus NQ is the serial bottleneck, so start it first.
run_prepare configs/experiments/memorybank_docqa_nq_rear.yaml \
  "memorybank_docqa__nq_rear__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_graphrag_bench_novel.yaml \
  "memorybank_docqa__graphrag_bench_novel__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_hotpotqa.yaml \
  "memorybank_docqa__hotpotqa__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_twowikimultihopqa.yaml \
  "memorybank_docqa__2wikimultihopqa-dev__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_graphrag_bench_medical.yaml \
  "memorybank_docqa__graphrag_bench_medical__qwen25-7b__prepare-only__8005__${STAMP}"
run_prepare configs/experiments/memorybank_docqa_msrs_story.yaml \
  "memorybank_docqa__msrs_story__qwen25-7b__prepare-only__8005__${STAMP}"

````

## `run_memorybank_qwen35_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON_MB=.venv-mem0/bin/python
PYTHON_DOCQA=.venv-amem/bin/python
LLM_URL=http://localhost:8013/v1

run_mab_lme() {
  "$PYTHON_MB" -u scripts/run_memorybank_longmemeval.py \
    --config configs/experiments/memorybank_mab_lme_qwen35_27b.yaml \
    --output-dir "$RESULTS" \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL"
}

run_docqa() {
  "$PYTHON_DOCQA" -u scripts/run_document_qa_memory.py \
    --config "$1" \
    --output-dir "$RESULTS" \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL" \
    "${@:2}"
}

# Keep the historical order and dataset-specific scope/sample settings.
run_mab_lme
run_docqa configs/experiments/memorybank_docqa_twowikimultihopqa_qwen35_27b.yaml
run_docqa configs/experiments/memorybank_docqa_hotpotqa_qwen35_27b.yaml
run_docqa configs/experiments/memorybank_docqa_graphrag_bench_medical_qwen35_27b.yaml --scope subset
run_docqa configs/experiments/memorybank_docqa_graphrag_bench_novel_qwen35_27b.yaml --scope subset
run_docqa configs/experiments/memorybank_docqa_nq_rear_qwen35_27b.yaml --n-samples 1000 --scope shared
run_docqa configs/experiments/memorybank_docqa_msrs_story_qwen35_27b.yaml --n-samples 260 --scope shared

echo "SERIAL_QUEUE_EXIT=0"

````

## `run_memorybank_score_pruning_remaining_8011.sh`

````bash
#!/usr/bin/env bash
# Run the remaining MB-SR benchmarks serially so their answer-stage latency
# measurements do not contend for the same local vLLM server.  Select the
# server with MB_SR_LLM_PORT (defaults to 8011).

set -u

cd /home/lhz/code/LLM-KnowledgeArena
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=4

RESULT_ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM_PORT="${MB_SR_LLM_PORT:-8011}"
LLM_URL="http://127.0.0.1:${LLM_PORT}/v1"
PYTHON_BIN=.venv-mem0/bin/python
overall_status=0

run_docqa() {
  local benchmark="$1"
  local config="$2"
  local artifact_dir="$3"
  local run_id="$4"
  echo "=== START ${benchmark} ==="
  "$PYTHON_BIN" scripts/run_document_qa_memory.py \
    --config "$config" \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL" \
    --memory-snapshot-mode save \
    --memory-snapshot-dir "$artifact_dir" \
    --run-id "$run_id"
  local status=$?
  echo "=== END ${benchmark}: exit=${status} ==="
  if [ "$status" -ne 0 ]; then
    overall_status=1
  fi
}

run_longmemeval() {
  echo "=== START MAB-LME ==="
  "$PYTHON_BIN" scripts/run_memorybank_score_pruning_longmemeval.py \
    --config configs/experiments/memorybank_score_pruning_mab_lme.yaml \
    --llm-base-url "$LLM_URL" \
    --memory-llm-base-url "$LLM_URL" \
    --memory-snapshot-mode save \
    --memory-snapshot-dir "$RESULT_ROOT/artifacts/memorybank_score_pruning/mab_lme" \
    --run-id "memorybank_score_pruning__mab_lme__qwen25-7b-instruct__top10_rho85_save_${LLM_PORT}_20261010"
  local status=$?
  echo "=== END MAB-LME: exit=${status} ==="
  if [ "$status" -ne 0 ]; then
    overall_status=1
  fi
}

run_docqa \
  2WikiMultihopQA-dev \
  configs/experiments/memorybank_score_pruning_docqa_twowikimultihopqa.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/2wikimultihopqa-dev" \
  "memorybank_score_pruning_docqa__2wikimultihopqa-dev__qwen25-7b-instruct__top5_rho85_save_${LLM_PORT}_20261010"
run_docqa \
  GraphRAG-Bench-Medical \
  configs/experiments/memorybank_score_pruning_docqa_graphrag_bench_medical.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/graphrag_bench_medical" \
  "memorybank_score_pruning_docqa__graphrag_bench_medical__qwen25-7b-instruct__top5_rho85_save_${LLM_PORT}_20261010"
run_docqa \
  GraphRAG-Bench-Novel \
  configs/experiments/memorybank_score_pruning_docqa_graphrag_bench_novel.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/graphrag_bench_novel" \
  "memorybank_score_pruning_docqa__graphrag_bench_novel__qwen25-7b-instruct__top5_rho85_save_${LLM_PORT}_20261010"
run_docqa \
  MSRS-Story \
  configs/experiments/memorybank_score_pruning_docqa_msrs_story.yaml \
  "$RESULT_ROOT/artifacts/memorybank_score_pruning/msrs_story" \
  "memorybank_score_pruning_docqa__msrs_story__qwen25-7b-instruct__top5_rho85_save_${LLM_PORT}_20261010"
run_longmemeval

echo "=== ALL REMAINING MB-SR RUNS COMPLETE: exit=${overall_status} ==="
exit "$overall_status"

````

## `run_memoryos_mem0_prepare_only_8005.sh`

````bash
#!/usr/bin/env bash
# Serial prepare-only token/latency collection for missing MemoryOS and Mem0
# benchmarks. MemoryOS uses its documented .venv-amem CPU embedding setup;
# Mem0 uses .venv-mem0 with local embeddings bound to GPU6.
set -uo pipefail

ROOT="/home/lhz/code/LLM-KnowledgeArena"
RESULTS="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
STAMP="20261113_8005_prepare_only"
LOG_DIR="/tmp/memoryos_mem0_prepare_only_8005"
mkdir -p "$LOG_DIR"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=""
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

FAILED=()
run_one() {
  local name="$1"; shift
  echo "===== START $name $(date -Is) ====="
  "$@" 2>&1 | tee "$LOG_DIR/${name}.log"
  local rc=${PIPESTATUS[0]}
  echo "===== END $name rc=$rc $(date -Is) ====="
  if (( rc != 0 )); then FAILED+=("$name:$rc"); fi
}

DOCQA=(scripts/run_document_qa_memory.py)
API=(--output-dir "$RESULTS" --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only)

if [[ "${SKIP_MEMORYOS_MEDICAL:-0}" != "1" ]]; then
  run_one memoryos_graphrag_medical .venv-amem/bin/python -u "${DOCQA[@]}" --config configs/experiments/memoryos_docqa_graphrag_bench_medical.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "memoryos_docqa__graphrag_bench_medical__qwen25-7b__prepare-only__${STAMP}"
fi
run_one memoryos_graphrag_novel .venv-amem/bin/python -u "${DOCQA[@]}" --config configs/experiments/memoryos_docqa_graphrag_bench_novel.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "memoryos_docqa__graphrag_bench_novel__qwen25-7b__prepare-only__${STAMP}"
run_one memoryos_locomo .venv-amem/bin/python -u scripts/run_memoryos_locomo.py --config configs/experiments/memoryos_locomo.yaml --output-dir "$RESULTS" --run-id "memoryos__locomo__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://localhost:8005/v1 --prepare-only
run_one memoryos_mab_lme .venv-amem/bin/python -u scripts/run_memoryos_longmemeval.py --config configs/experiments/memoryos_mab_lme.yaml --output-dir "$RESULTS" --run-id "memoryos__mab_lme__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --memory-llm-base-url http://localhost:8005/v1 --prepare-only

run_one mem0_hotpotqa env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u "${DOCQA[@]}" --config configs/experiments/mem0_docqa_hotpotqa.yaml --n-samples 1000 --scope sample "${API[@]}" --run-id "mem0_docqa__hotpotqa__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_2wiki env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u "${DOCQA[@]}" --config configs/experiments/mem0_docqa_twowikimultihopqa.yaml --n-samples 1000 --scope sample "${API[@]}" --run-id "mem0_docqa__2wikimultihopqa-dev__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_graphrag_medical env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u "${DOCQA[@]}" --config configs/experiments/mem0_docqa_graphrag_bench_medical.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "mem0_docqa__graphrag_bench_medical__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_graphrag_novel env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u "${DOCQA[@]}" --config configs/experiments/mem0_docqa_graphrag_bench_novel.yaml --n-samples 1000 --scope subset "${API[@]}" --run-id "mem0_docqa__graphrag_bench_novel__qwen25-7b__prepare-only__${STAMP}"
run_one mem0_locomo env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u scripts/run_mem0_locomo.py --config configs/experiments/mem0_locomo.yaml --output-dir "$RESULTS" --run-id "mem0__locomo__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only
run_one mem0_mab_lme env CUDA_VISIBLE_DEVICES=6 .venv-mem0/bin/python -u scripts/run_mem0_longmemeval.py --config configs/experiments/mem0_mab_lme.yaml --output-dir "$RESULTS" --run-id "mem0__mab_lme__qwen25-7b__prepare-only__${STAMP}" --llm-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct --llm-base-url http://localhost:8005/v1 --memory-llm-base-url http://localhost:8005/v1 --prepare-only

printf 'FAILED_RUNS=%s\n' "${FAILED[*]:-none}"

````

## `run_qwen14b_frames_2wiki_20260721.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

ROOT="/raid5/zhiyangli/LLM-KnowledgeArena"
OUT="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
LOG_DIR="/tmp/qwen14b_frames_2wiki_20260721"
PY="/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python"
GPH_PY="/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python"
MODEL="/raid5/zhiyangli/model/Qwen2.5-14B-Instruct"
BASE_URL="http://127.0.0.1:8010/v1"
EMBED_URL="http://127.0.0.1:8003/v1"
DATE_TAG="20260721"
FRAMES_ROOT="/raid5/zhiyangli/benchmark/frames-benchmark"
FRAMES_CACHE="${FRAMES_ROOT}/wiki_articles.local_qa_parquet.jsonl"
TWOWIKI_ROOT="/raid5/zhiyangli/benchmark/2WikiMultihopQA"
RETRIEVER_DEVICE="cpu"

mkdir -p "$LOG_DIR"
cd "$ROOT"

run_eval() {
  local run_id="$1"
  shift
  local metric="$OUT/metrics/${run_id}.json"
  local log="$LOG_DIR/${run_id}.log"
  if [[ -s "$metric" ]]; then
    echo "[$(date -Is)] SKIP existing $run_id"
    return 0
  fi
  echo "[$(date -Is)] START $run_id"
  "$@" >"$log" 2>&1
  echo "[$(date -Is)] DONE  $run_id"
}

run_frames_dense_agentic() {
  run_eval "naive_rag__frames_localwiki__qwen25-14b-instruct__n172__top5__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method naive_rag --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "naive_rag__frames_localwiki__qwen25-14b-instruct__n172__top5__8010__${DATE_TAG}" --no-traces

  run_eval "rerank_rag__frames_localwiki__qwen25-14b-instruct__n172__top10to5__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method rerank_rag --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --retrieve-top-k 10 --rerank-top-k 5 --device "$RETRIEVER_DEVICE" --rerank-device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rerank_rag__frames_localwiki__qwen25-14b-instruct__n172__top10to5__8010__${DATE_TAG}" --no-traces

  run_eval "subquery_rag__frames_localwiki__qwen25-14b-instruct__n172__top5__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method subquery_rag --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "subquery_rag__frames_localwiki__qwen25-14b-instruct__n172__top5__8010__${DATE_TAG}" --no-traces

  run_eval "adaptive_rag__frames_localwiki__qwen25-14b-instruct__n172__top5_steps2__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method adaptive_rag --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --multi-step-max-steps 2 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "adaptive_rag__frames_localwiki__qwen25-14b-instruct__n172__top5_steps2__8010__${DATE_TAG}" --no-traces

  run_eval "react__frames_localwiki__qwen25-14b-instruct__n172__steps6__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method react --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --react-max-steps 6 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "react__frames_localwiki__qwen25-14b-instruct__n172__steps6__8010__${DATE_TAG}" --no-traces

  run_eval "rat__frames_localwiki__qwen25-14b-instruct__n172__top5_steps4__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_frames_bench \
      --method rat --n -1 --skip-missing-articles \
      --root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --top-k 5 --rat-max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rat__frames_localwiki__qwen25-14b-instruct__n172__top5_steps4__8010__${DATE_TAG}" --no-traces
}

run_2wiki_dense_agentic() {
  for method in naive_rag rerank_rag subquery_rag adaptive_rag react rat; do
    local cfg="top5"
    local extra=()
    if [[ "$method" == "rerank_rag" ]]; then
      cfg="top10to5"
      extra=(--retrieve-top-k 10 --rerank-top-k 5 --rerank-device "$RETRIEVER_DEVICE")
    elif [[ "$method" == "adaptive_rag" ]]; then
      cfg="top5_steps2"
      extra=(--multi-step-max-steps 2)
    elif [[ "$method" == "react" ]]; then
      cfg="steps6"
      extra=(--react-max-steps 6)
    elif [[ "$method" == "rat" ]]; then
      cfg="top5_steps4"
      extra=(--rat-max-steps 4)
    fi
    run_eval "${method}__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__${cfg}__8010__${DATE_TAG}" \
      "$PY" -m scripts.run_graphrag_bench \
        --subset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev \
        --method "$method" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__${cfg}__8010__${DATE_TAG}" --no-traces
  done
}

run_frames_graph_methods() {
  run_eval "raptor__frames_localwiki__qwen25-14b-instruct__n172__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset frames --n -1 --skip-missing-articles \
      --frames-root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 128 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__frames_localwiki__qwen25-14b-instruct__n172__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__frames_localwiki__qwen25-14b-instruct__n172__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset frames --n -1 --skip-missing-articles \
      --frames-root "$FRAMES_ROOT" --frames-article-cache "$FRAMES_CACHE" \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 128 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_qwen14b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__frames_localwiki__qwen25-14b-instruct__n172__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --no-sync-ms-input --no-traces
}

run_2wiki_graph_methods() {
  run_eval "raptor__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__top5_pre8_leaf__8010__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev --n 1000 \
      --preselect-top-docs 8 --top-k 5 --answer-max-tokens 192 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__top5_pre8_leaf__8010__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__fast_skipreports__8010__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset 2wikimultihopqa --two-wiki-root "$TWOWIKI_ROOT" --split dev --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_qwen14b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__2wikimultihopqa-dev__qwen25-14b-instruct__n1000__fast_skipreports__8010__${DATE_TAG}" \
      --start-embedding-server --embedding-server-port 8003 --no-sync-ms-input --no-traces
}

run_frames_dense_agentic
run_frames_graph_methods
run_2wiki_dense_agentic
run_2wiki_graph_methods

echo "[$(date -Is)] ALL DONE"

````

## `run_qwen14b_full_eval_20260623.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

ROOT="/raid5/zhiyangli/LLM-KnowledgeArena"
OUT="/raid5/zhiyangli/LLM-KnowledgeArena-Results"
LOG_DIR="/tmp/qwen14b_full_eval_20260623"
PY="/raid5/zhiyangli/anaconda3/envs/adaptiverag/bin/python"
GPH_PY="/raid5/zhiyangli/anaconda3/envs/graphrag/bin/python"
MODEL="/raid5/zhiyangli/model/Qwen2.5-14B-Instruct"
BASE_URL="http://localhost:8004/v1"
EMBED_URL="http://localhost:8003/v1"
DATE_TAG="20260623"
RETRIEVER_DEVICE="cuda:0"

mkdir -p "$LOG_DIR"
cd "$ROOT"

run_eval() {
  local run_id="$1"
  shift
  local metric="$OUT/metrics/${run_id}.json"
  local log="$LOG_DIR/${run_id}.log"
  if [[ -s "$metric" ]]; then
    echo "[$(date -Is)] SKIP existing $run_id"
    return 0
  fi
  echo "[$(date -Is)] START $run_id"
  "$@" >"$log" 2>&1
  echo "[$(date -Is)] DONE  $run_id"
}

run_short_dataset() {
  local dataset="$1"
  local suffix="$2"
  local parquet="$3"
  local ds_arg="$4"

  run_eval "naive_rag__${suffix}__qwen25-14b-instruct__n1000__top5__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_naive_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "naive_rag__${suffix}__qwen25-14b-instruct__n1000__top5__8004__${DATE_TAG}" --no-traces

  run_eval "rerank_rag__${suffix}__qwen25-14b-instruct__n1000__top10to5__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_rerank_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --retrieve-top-k 10 --rerank-top-k 5 \
      --device "$RETRIEVER_DEVICE" --rerank-device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rerank_rag__${suffix}__qwen25-14b-instruct__n1000__top10to5__8004__${DATE_TAG}" --no-traces

  run_eval "subquery_rag__${suffix}__qwen25-14b-instruct__n1000__top5__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_subquery_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "subquery_rag__${suffix}__qwen25-14b-instruct__n1000__top5__8004__${DATE_TAG}" --no-traces

  run_eval "adaptive_rag__${suffix}__qwen25-14b-instruct__n1000__top5__iterative_multistep__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_adaptive_rag_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 5 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "adaptive_rag__${suffix}__qwen25-14b-instruct__n1000__top5__iterative_multistep__8004__${DATE_TAG}" --no-traces

  run_eval "raptor__${suffix}__qwen25-14b-instruct__n1000__top5_leaf_gpu0__8004__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset "$ds_arg" --parquet "$parquet" --n 1000 --top-k 5 --leaf-only --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__${suffix}__qwen25-14b-instruct__n1000__top5_leaf_gpu0__8004__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__${ds_arg}__qwen25-14b-instruct__n1000__fast_skipreports__8004__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset "$ds_arg" --parquet "$parquet" --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 128 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_qwen14b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__${ds_arg}__qwen25-14b-instruct__n1000__fast_skipreports__8004__${DATE_TAG}" --no-traces

  run_eval "react__${suffix}__qwen25-14b-instruct__n1000__steps6__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_react_${dataset}" \
      --parquet "$parquet" --n 1000 --max-steps 6 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "react__${suffix}__qwen25-14b-instruct__n1000__steps6__8004__${DATE_TAG}" --no-traces

  run_eval "rat__${suffix}__qwen25-14b-instruct__n1000__top3_steps4__8004__${DATE_TAG}" \
    "$PY" -m "scripts.run_rat_${dataset}" \
      --parquet "$parquet" --n 1000 --top-k 3 --max-steps 4 --device "$RETRIEVER_DEVICE" \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "rat__${suffix}__qwen25-14b-instruct__n1000__top3_steps4__8004__${DATE_TAG}" --no-traces
}

run_graphrag_bench_dense() {
  local subset="$1"
  for method in naive_rag rerank_rag subquery_rag adaptive_rag react rat; do
    local cfg="top5"
    local extra=()
    if [[ "$method" == "rerank_rag" ]]; then
      cfg="top10to5"
      extra=(--retrieve-top-k 10 --rerank-top-k 5 --rerank-device "$RETRIEVER_DEVICE")
    elif [[ "$method" == "adaptive_rag" ]]; then
      cfg="top5_steps2"
      extra=(--multi-step-max-steps 2)
    elif [[ "$method" == "react" ]]; then
      cfg="steps3"
      extra=(--react-max-steps 3)
    elif [[ "$method" == "rat" ]]; then
      cfg="top5_steps2"
      extra=(--rat-max-steps 2)
    fi
    run_eval "${method}__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__${cfg}__8004__${DATE_TAG}" \
      "$PY" -m scripts.run_graphrag_bench \
        --subset "$subset" --method "$method" --n 1000 --device "$RETRIEVER_DEVICE" \
        --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
        "${extra[@]}" \
        --run-id "${method}__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__${cfg}__8004__${DATE_TAG}" --no-traces
  done
}

run_graphrag_bench_graph_methods() {
  local subset="$1"
  run_eval "raptor__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__top5_pre8_leaf__8004__${DATE_TAG}" \
    "$PY" -m scripts.run_raptor_eval \
      --dataset "graphrag-bench-${subset}" --n 1000 --preselect-top-docs 8 --top-k 5 \
      --answer-max-tokens 192 --leaf-only --device cpu \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" --output-dir "$OUT" \
      --run-id "raptor__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__top5_pre8_leaf__8004__${DATE_TAG}" --no-traces

  run_eval "graphrag_hybrid__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__fast_skipreports__8004__${DATE_TAG}" \
    "$GPH_PY" -m scripts.run_graphrag_eval \
      --dataset "graphrag-bench-${subset}" --n 1000 \
      --query-method hybrid --index-method fast --skip-community-reports \
      --chunk-size 600 --chunk-overlap 80 --llm-max-tokens 192 \
      --llm-base-url "$BASE_URL" --llm-model "$MODEL" \
      --embed-base-url "$EMBED_URL" \
      --workspace-dir "$ROOT/workspaces/graphrag_qwen14b" \
      --output-dir "$OUT" \
      --run-id "graphrag_hybrid__graphrag-bench-${subset}__qwen25-14b-instruct__n1000__fast_skipreports__8004__${DATE_TAG}" \
      --no-sync-ms-input --no-traces
}

run_short_dataset \
  "hotpotqa" \
  "hotpotqa-distractor" \
  "/raid5/zhiyangli/benchmark/HotpotQA/distractor/validation-00000-of-00001.parquet" \
  "hotpotqa"

run_short_dataset \
  "triviaqa" \
  "triviaqa" \
  "/raid5/zhiyangli/benchmark/trivia_qa/rc/validation-00000-of-00004.parquet" \
  "triviaqa"

for subset in medical novel; do
  run_graphrag_bench_dense "$subset"
  run_graphrag_bench_graph_methods "$subset"
done

echo "[$(date -Is)] ALL DONE"

````

## `run_qwen35_amem_docqa_after_mab.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

WAIT_PID="${1:?usage: $0 CURRENT_MAB_SHELL_PID}"
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://localhost:8013/v1
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
MAB_RID=amem__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__rerun-20260930
RUN_TAG="$(date +%Y%m%d-%H%M%S)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "AMEM_DOCQA_WAIT_PID=${WAIT_PID}"
while kill -0 "${WAIT_PID}" 2>/dev/null; do
  sleep 30
done
sleep 5

MAB_METRICS="${RESULTS}/metrics/${MAB_RID}.json"
MAB_PREDICTIONS="${RESULTS}/predictions/${MAB_RID}.jsonl"
if ! test -f "${MAB_METRICS}" || ! jq -e '.prepare_errors == 0' "${MAB_METRICS}" >/dev/null; then
  echo "AMEM_DOCQA_ABORTED_MAB_NOT_SUCCESSFUL=1"
  exit 1
fi
if jq -e 'select(.error != null)' "${MAB_PREDICTIONS}" | head -1 | rg -q .; then
  echo "AMEM_DOCQA_ABORTED_MAB_HAS_PREDICTION_ERRORS=1"
  exit 1
fi
echo "AMEM_DOCQA_MAB_SUCCESS=1"

run_docqa() {
  local dataset="$1"
  local config="$2"
  shift 2
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "amem_docqa__${dataset}__qwen35-27b__amemenv__8013__seed42__top5__after-mab-${RUN_TAG}" \
    "$@"
}

run_docqa 2wikimultihopqa-dev configs/experiments/amem_docqa_twowikimultihopqa.yaml
run_docqa hotpotqa configs/experiments/amem_docqa_hotpotqa.yaml
run_docqa graphrag_bench_medical configs/experiments/amem_docqa_graphrag_bench_medical.yaml --scope subset
run_docqa graphrag_bench_novel configs/experiments/amem_docqa_graphrag_bench_novel.yaml --scope subset
run_docqa nq_rear configs/experiments/amem_docqa_nq_rear.yaml --n-samples 1000 --scope shared
run_docqa msrs_story configs/experiments/amem_docqa_msrs_story.yaml --n-samples 260 --scope shared

echo "AMEM_DOCQA_AFTER_MAB_EXIT=0"

````

## `run_qwen35_amem_remaining_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://localhost:8013/v1
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="$(date +%Y%m%d-%H%M%S)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

curl -fsS "${URL}/models" >/dev/null
echo "AMEM_RERUN_MODEL_READY=1"

run_amem_locomo_mab() {
  "${PYTHON}" -u scripts/run_amem_longmemeval.py \
    --config configs/experiments/amem_mab_lme.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "amem__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__rerun-${RUN_TAG}"
}

run_docqa() {
  local dataset="$1"
  local config="$2"
  shift 2
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "amem_docqa__${dataset}__qwen35-27b__amemenv__8013__seed42__top5__rerun-${RUN_TAG}" \
    "$@"
}

# MAB-LME had four samples fail after the model endpoint was stopped.
run_amem_locomo_mab

# 2Wiki and Hotpot previously produced only endpoint-failure errors.
run_docqa 2wikimultihopqa-dev configs/experiments/amem_docqa_twowikimultihopqa.yaml
run_docqa hotpotqa configs/experiments/amem_docqa_hotpotqa.yaml

# The remaining four A-MEM DocQA benchmarks had not completed.
run_docqa graphrag_bench_medical configs/experiments/amem_docqa_graphrag_bench_medical.yaml --scope subset
run_docqa graphrag_bench_novel configs/experiments/amem_docqa_graphrag_bench_novel.yaml --scope subset
run_docqa nq_rear configs/experiments/amem_docqa_nq_rear.yaml --n-samples 1000 --scope shared
run_docqa msrs_story configs/experiments/amem_docqa_msrs_story.yaml --n-samples 260 --scope shared

echo "AMEM_RERUN_QUEUE_EXIT=0"

````

## `run_qwen35_amem_remaining_snapshot_reuse_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

# Fixed 7B A-MEM state + Qwen3.5-27B answers.  The one 8013 server is used
# serially, preventing answer requests from competing with one another.
cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://127.0.0.1:8013/v1
MODEL=qwen35-27b
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="${1:-$(date +%Y%m%d-%H%M%S)}"

curl -fsS "${URL}/models" >/dev/null
echo "AMEM_QWEN35_REMAINING_SNAPSHOT_MODEL_READY=1"

run_memory() {
  local dataset="$1" config="$2" runner="$3"
  "${PYTHON}" -u "${runner}" --config "${config}" --output-dir "${RESULTS}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "amem__${dataset}__${MODEL}__baseline-7b-snapshot-load__8013__${RUN_TAG}"
}

run_docqa() {
  local dataset="$1" config="$2"
  "${PYTHON}" -u scripts/run_document_qa_memory.py --config "${config}" --output-dir "${RESULTS}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "amem_docqa__${dataset}__${MODEL}__baseline-7b-snapshot-load__8013__${RUN_TAG}"
}

run_memory locomo configs/experiments/amem_locomo_qwen35_27b_snapshot_load.yaml scripts/run_amem_locomo.py
run_memory mab_lme configs/experiments/amem_mab_lme_qwen35_27b_snapshot_load.yaml scripts/run_amem_longmemeval.py
run_docqa hotpotqa configs/experiments/amem_docqa_hotpotqa_qwen35_27b_snapshot_load.yaml
run_docqa 2wikimultihopqa-dev configs/experiments/amem_docqa_twowikimultihopqa_qwen35_27b_snapshot_load.yaml
echo "AMEM_QWEN35_REMAINING_SNAPSHOT_QUEUE_EXIT=0"

````

## `run_qwen35_amem_snapshot_reuse_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://127.0.0.1:8013/v1
MODEL=qwen35-27b
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="$(date +%Y%m%d-%H%M%S)"

curl -fsS "${URL}/models" >/dev/null
echo "AMEM_QWEN35_SNAPSHOT_REUSE_MODEL_READY=1"

run_docqa() {
  local dataset="$1" config="$2"
  shift 2
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" --output-dir "${RESULTS}" \
    --llm-model "${MODEL}" --llm-base-url "${URL}" \
    --memory-llm-model "${MODEL}" --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "amem_docqa__${dataset}__${MODEL}__baseline-7b-snapshot-load__8013__${RUN_TAG}" "$@"
}

run_docqa graphrag_bench_medical configs/experiments/amem_docqa_graphrag_bench_medical_qwen35_27b_snapshot_load.yaml --scope subset
run_docqa graphrag_bench_novel configs/experiments/amem_docqa_graphrag_bench_novel_qwen35_27b_snapshot_load.yaml --scope subset
run_docqa nq_rear configs/experiments/amem_docqa_nq_rear_qwen35_27b_snapshot_load.yaml --scope shared --n-samples 1000
run_docqa msrs_story configs/experiments/amem_docqa_msrs_story_qwen35_27b_snapshot_load.yaml --scope shared --n-samples 260
echo "AMEM_QWEN35_SNAPSHOT_REUSE_QUEUE_EXIT=0"

````

## `run_qwen35_memory_followup_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

WAIT_PID="${1:?usage: $0 CURRENT_SERIAL_PID}"
RESULTS=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PYTHON=.venv-amem/bin/python
URL=http://localhost:8013/v1
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
RUN_TAG="$(date +%Y%m%d-%H%M%S)"
CURRENT_LOG=/tmp/memorybank-qwen35-serial-20260925.log

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

echo "FOLLOWUP_WAIT_PID=${WAIT_PID}"
while kill -0 "${WAIT_PID}" 2>/dev/null; do
  sleep 30
done
sleep 5
if ! rg -q 'SERIAL_QUEUE_EXIT=0' "${CURRENT_LOG}"; then
  echo "FOLLOWUP_ABORTED_PREVIOUS_QUEUE_DID_NOT_REPORT_SUCCESS=1"
  exit 1
fi
echo "FOLLOWUP_PREVIOUS_QUEUE_FINISHED=1"

run_memorybank_locomo() {
  "${PYTHON}" -u scripts/run_memorybank_locomo.py \
    --config configs/experiments/memorybank_locomo_qwen35_27b.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b \
    --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b \
    --memory-llm-base-url "${URL}" \
    --run-id "memorybank__locomo__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_memorybank_mab() {
  "${PYTHON}" -u scripts/run_memorybank_longmemeval.py \
    --config configs/experiments/memorybank_mab_lme_qwen35_27b.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b \
    --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b \
    --memory-llm-base-url "${URL}" \
    --run-id "memorybank__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_memochat_locomo() {
  "${PYTHON}" -u scripts/run_memochat_locomo.py \
    --config configs/experiments/memochat_locomo.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "memochat__locomo__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_memochat_mab() {
  "${PYTHON}" -u scripts/run_memochat_longmemeval.py \
    --config configs/experiments/memochat_mab_lme.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "memochat__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_amem_locomo() {
  "${PYTHON}" -u scripts/run_amem_locomo.py \
    --config configs/experiments/amem_locomo.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "amem__locomo__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_amem_mab() {
  "${PYTHON}" -u scripts/run_amem_longmemeval.py \
    --config configs/experiments/amem_mab_lme.yaml \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --disable-thinking \
    --run-id "amem__mab_lme__qwen35-27b__amemenv__8013__seed42__top10__${RUN_TAG}"
}

run_docqa() {
  local method="$1"
  local dataset="$2"
  local config="$3"
  shift 3
  "${PYTHON}" -u scripts/run_document_qa_memory.py \
    --config "${config}" \
    --output-dir "${RESULTS}" \
    --llm-model qwen35-27b --llm-base-url "${URL}" \
    --memory-llm-model qwen35-27b --memory-llm-base-url "${URL}" \
    --ingest-tokenizer-model "${TOKENIZER}" \
    --answer-tokenizer-model "${TOKENIZER}" \
    --disable-thinking \
    --run-id "${method}__${dataset}__qwen35-27b__amemenv__8013__seed42__top5__${RUN_TAG}" \
    "$@"
}

# MemoryBank conversation benchmarks first, using the A-MEM environment.
run_memorybank_locomo
run_memorybank_mab

# MemoChat: LOCOMO, MAB-LME, then the six document-QA benchmarks.
run_memochat_locomo
run_memochat_mab
run_docqa memochat_docqa 2wikimultihopqa-dev configs/experiments/memochat_docqa_twowikimultihopqa.yaml
run_docqa memochat_docqa hotpotqa configs/experiments/memochat_docqa_hotpotqa.yaml
run_docqa memochat_docqa graphrag_bench_medical configs/experiments/memochat_docqa_graphrag_bench_medical.yaml --scope subset
run_docqa memochat_docqa graphrag_bench_novel configs/experiments/memochat_docqa_graphrag_bench_novel.yaml --scope subset
run_docqa memochat_docqa nq_rear configs/experiments/memochat_docqa_nq_rear.yaml --n-samples 1000 --scope shared
run_docqa memochat_docqa msrs_story configs/experiments/memochat_docqa_msrs_story.yaml --n-samples 260 --scope shared

# A-MEM: the same eight benchmarks and the same 27B/no-thinking settings.
run_amem_locomo
run_amem_mab
run_docqa amem_docqa 2wikimultihopqa-dev configs/experiments/amem_docqa_twowikimultihopqa.yaml
run_docqa amem_docqa hotpotqa configs/experiments/amem_docqa_hotpotqa.yaml
run_docqa amem_docqa graphrag_bench_medical configs/experiments/amem_docqa_graphrag_bench_medical.yaml --scope subset
run_docqa amem_docqa graphrag_bench_novel configs/experiments/amem_docqa_graphrag_bench_novel.yaml --scope subset
run_docqa amem_docqa nq_rear configs/experiments/amem_docqa_nq_rear.yaml --n-samples 1000 --scope shared
run_docqa amem_docqa msrs_story configs/experiments/amem_docqa_msrs_story.yaml --n-samples 260 --scope shared

echo "FOLLOWUP_QUEUE_EXIT=0"

````

## `run_qwen35_zep_graph_reuse_serial.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

R=/raid5/zhiyangli/LLM-KnowledgeArena-Results
MODEL=qwen35-27b
TOKENIZER=/raid5/zhiyangli/model/Qwen3.5-27B
LLM=http://127.0.0.1:8013/v1
EMB=http://127.0.0.1:8020/v1
STAMP=20261003
START_FROM=${START_FROM:-locomo}
RUN_ENABLED=0

should_run() {
  if [[ "$RUN_ENABLED" == 1 || "$1" == "$START_FROM" ]]; then
    RUN_ENABLED=1
    return 0
  fi
  return 1
}

run_locomo() {
  .venv-zep/bin/python -u scripts/run_zep_locomo.py \
    --config configs/experiments/zep_locomo_graph_parallel_8008_8012.yaml \
    --output-dir "$R" \
    --run-id "zep__locomo__${MODEL}__8013__graph-reuse__${STAMP}" \
    --llm-model "$MODEL" --tokenizer-model "$TOKENIZER" --llm-base-url "$LLM" --embedding-base-url "$EMB" \
    --neo4j-uri bolt://127.0.0.1:7743 --disable-thinking \
    --load-graph-state /raid5/lhz/neo4j/zep/locomo/qwen25-7b-parallel-8008-8012/graph_state.json
}

run_mab() {
  .venv-zep/bin/python -u scripts/run_zep_longmemeval.py \
    --config configs/experiments/zep_mab_lme_graph_parallel_3port.yaml \
    --output-dir "$R" \
    --run-id "zep__mab_lme__${MODEL}__8013__graph-reuse__${STAMP}" \
    --llm-model "$MODEL" --tokenizer-model "$TOKENIZER" --llm-base-url "$LLM" --embedding-base-url "$EMB" \
    --neo4j-uri bolt://127.0.0.1:7744 --disable-thinking \
    --load-graph-state /raid5/lhz/neo4j/zep/mab_lme/qwen25-7b-parallel-8006-8009-8012/graph_state.json
}

run_docqa() {
  local dataset="$1" config="$2" scope="$3" state="$4" uri="$5"
  .venv-zep/bin/python -u scripts/run_zep_document_qa.py \
    --config "$config" --scope "$scope" --output-dir "$R" \
    --run-id "zep_docqa__${dataset}__${MODEL}__8013__graph-reuse__${STAMP}" \
    --llm-model "$MODEL" --tokenizer-model "$TOKENIZER" --llm-base-url "$LLM" --embedding-base-url "$EMB" \
    --neo4j-uri "$uri" --disable-thinking --load-graph-state "$state"
}

echo "ZEP27_GRAPH_REUSE_QUEUE_START=$(date -Is)"
if should_run locomo; then run_locomo; fi
if should_run mab; then run_mab; fi
if should_run 2wiki; then
  run_docqa 2wikimultihopqa-dev configs/experiments/zep_docqa_twowikimultihopqa.yaml sample \
    /raid5/lhz/neo4j/zep/2wikimultihopqa/qwen25-7b/run-8009-20260911/graph_state.json bolt://127.0.0.1:7827
fi
if should_run hotpot; then
  run_docqa hotpotqa configs/experiments/zep_docqa_hotpotqa.yaml sample \
    /raid5/lhz/neo4j/zep/hotpotqa/qwen25-7b/graph-v3-8006/graph_state.json bolt://127.0.0.1:7725
fi
if should_run medical; then
  run_docqa graphrag_bench_medical configs/experiments/zep_docqa_graphrag_bench_medical.yaml subset \
    /raid5/lhz/neo4j/zep/graphrag-bench/medical/qwen25-7b-20260912/state/graph_state.json bolt://127.0.0.1:7804
fi
if should_run novel; then
  run_docqa graphrag_bench_novel configs/experiments/zep_docqa_graphrag_bench_novel.yaml subset \
    /raid5/lhz/neo4j/zep/graphrag-bench/novel/qwen25-7b-20260912/state/graph_state.json bolt://127.0.0.1:7805
fi
if should_run nq; then
  run_docqa nq_rear configs/experiments/zep_docqa_nq_rear.yaml shared \
    /raid5/lhz/neo4j/zep/nq-rear/qwen25-7b-8006-20260913/state/graph_state.json bolt://127.0.0.1:7728
fi
if should_run msrs; then
  run_docqa msrs_story configs/experiments/zep_docqa_msrs_story.yaml shared \
    /raid5/lhz/neo4j/zep/msrs-story/qwen25-7b-8006-20260913/state/graph_state.json bolt://127.0.0.1:7729
fi
echo "ZEP27_GRAPH_REUSE_QUEUE_EXIT=0"

````

## `run_search_r1_memory_eval_8010.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES=7
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHON_BIN=/home/lhz/code/LLM-KnowledgeArena/.venv-eval/bin/python

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
SIMPLIFY_BASE_URL=http://127.0.0.1:8010/v1
SIMPLIFY_MODEL=/raid5/zhiyangli/model/Qwen2.5-7B-Instruct

run_eval() {
  local log_path="$1"
  local benchmark="$2"
  local predictions="$3"
  echo "[$(date -Is)] START $benchmark"
  /home/lhz/code/LLM-KnowledgeArena/scripts/eval_memory_predictions.sh \
    --benchmark "$benchmark" \
    --predictions "$predictions" \
    --output-dir "$OUTPUT_DIR" \
    --simplify \
    --simplify-base-url "$SIMPLIFY_BASE_URL" \
    --simplify-model "$SIMPLIFY_MODEL" 2>&1 | tee "$log_path"
  echo "[$(date -Is)] DONE $benchmark"
}

run_eval \
  /tmp/search-r1-eval-locomo-8010-20260920.log \
  locomo \
  "$OUTPUT_DIR/predictions/search_r1__locomo__qwen25-7b-it-v0.3__cat1-4__full__20260918-r2.jsonl"

run_eval \
  /tmp/search-r1-eval-mab-lme-8010-20260920.log \
  mab_lme \
  "$OUTPUT_DIR/predictions/search_r1__mab_lme__qwen25-7b-it-v0.3__n300__seed42__top3__20260918.jsonl"

echo "Completed Search-R1 LOCOMO and MAB-LME simplification evaluation on 8010."
echo "The tmux session is being kept open."
exec bash

````

## `run_search_r1_serial_graphrag_obs500.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES=''
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM_BASE_URL=http://127.0.0.1:8007/v1

run_logged() {
  local log_path="$1"
  shift
  echo "[$(date -Is)] START $log_path"
  "$@" 2>&1 | tee "$log_path"
  echo "[$(date -Is)] DONE $log_path"
}

# Main-comparison setting: keep Search-R1's official 500-token observation
# budget and explicitly use the shared-corpus lifecycle for both GraphRAG-Bench
# subsets. The previous per-sample/obs2048 runs remain diagnostic artifacts.
run_logged /tmp/search-r1-graphrag-medical-obs500-20260920.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_graphrag_bench_medical_obs500.yaml \
  --scope shared \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__graphrag_bench_medical__qwen25-7b-it-v0.3__obs500__shared__n1000__seed42__top3__20260920

run_logged /tmp/search-r1-graphrag-novel-obs500-20260920.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_graphrag_bench_novel_obs500.yaml \
  --scope shared \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__graphrag_bench_novel__qwen25-7b-it-v0.3__obs500__shared__n1000__seed42__top3__20260920

echo "Completed Search-R1 GraphRAG-Bench obs500 shared-corpus runs: Medical -> Novel"
echo "The tmux session is being kept open."
exec bash

````

## `run_search_r1_serial_memory_qa.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES=''
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results

run_logged() {
  local log_path="$1"
  shift
  "$@" >"$log_path" 2>&1
}

run_logged /tmp/search-r1-mab-lme-20260918.log \
  .venv/bin/python -u scripts/run_search_r1_memory.py \
  --config configs/experiments/search_r1_mab_lme.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__mab_lme__qwen25-7b-it-v0.3__n300__seed42__top3__20260918

run_logged /tmp/search-r1-2wiki-20260918.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_2wikimultihopqa.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__2wikimultihopqa-dev__qwen25-7b-it-v0.3__n1000__seed42__top3__20260918

run_logged /tmp/search-r1-nq-rear-20260918.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_nq_rear.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --scope shared \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__nq_rear__qwen25-7b-it-v0.3__n1000__seed42__top3__20260918

echo "Completed Search-R1 serial run: MAB-LME -> 2Wiki -> NQ-REAR"

````

## `run_search_r1_serial_msrs_hotpot.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES=''
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results

run_logged() {
  local log_path="$1"
  shift
  "$@" 2>&1 | tee "$log_path"
}

run_logged /tmp/search-r1-msrs-story-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_msrs_story.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__msrs_story__qwen25-7b-it-v0.3__gen2048__n260__seed42__top3__20260919

run_logged /tmp/search-r1-hotpotqa-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_hotpotqa.yaml \
  --llm-base-url http://127.0.0.1:8007/v1 \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__hotpotqa__qwen25-7b-it-v0.3__n1000__seed42__top3__20260919

echo "Completed Search-R1 serial run: MSRS-Story -> HotpotQA"
echo "The tmux session is being kept open. Use Ctrl-D or exit when you are done."
exec bash

````

## `run_search_r1_serial_obs2048.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

cd /home/lhz/code/LLM-KnowledgeArena

export CUDA_VISIBLE_DEVICES=''
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

OUTPUT_DIR=/raid5/zhiyangli/LLM-KnowledgeArena-Results
LLM_BASE_URL=http://127.0.0.1:8007/v1

run_logged() {
  local log_path="$1"
  shift
  echo "[$(date -Is)] START $log_path"
  "$@" 2>&1 | tee "$log_path"
  echo "[$(date -Is)] DONE $log_path"
}

# All four runs are diagnostics. The existing 500-token main results remain
# untouched and use different run IDs.
run_logged /tmp/search-r1-mab-lme-obs2048-20260919.log \
  .venv/bin/python -u scripts/run_search_r1_memory.py \
  --config configs/experiments/search_r1_mab_lme_obs2048.yaml \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__mab_lme__qwen25-7b-it-v0.3__obs2048__n300__seed42__top3__20260919

run_logged /tmp/search-r1-graphrag-medical-obs2048-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_graphrag_bench_medical_obs2048.yaml \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__graphrag_bench_medical__qwen25-7b-it-v0.3__obs2048__n1000__seed42__top3__20260919

run_logged /tmp/search-r1-graphrag-novel-obs2048-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_graphrag_bench_novel_obs2048.yaml \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__graphrag_bench_novel__qwen25-7b-it-v0.3__obs2048__n1000__seed42__top3__20260919

run_logged /tmp/search-r1-msrs-story-obs2048-20260919.log \
  .venv/bin/python -u scripts/run_document_qa_memory.py \
  --config configs/experiments/search_r1_docqa_msrs_story_obs2048.yaml \
  --llm-base-url "$LLM_BASE_URL" \
  --output-dir "$OUTPUT_DIR" \
  --run-id search_r1__msrs_story__qwen25-7b-it-v0.3__obs2048__gen2048__n260__seed42__top3__20260919

echo "Completed Search-R1 observation diagnostic runs: MAB-LME -> GraphRAG Medical -> GraphRAG Novel -> MSRS-Story"
echo "The tmux session is being kept open."
exec bash

````

## `run_simplify_timestamped_8006.sh`

````bash
#!/usr/bin/env bash
set -euo pipefail

RESULTS_ROOT=/raid5/zhiyangli/LLM-KnowledgeArena-Results
PREDICTIONS_ROOT="$RESULTS_ROOT/predictions"
NLTK_DATA="$RESULTS_ROOT/resources/nltk_data"
export NLTK_DATA

mkdir -p "$RESULTS_ROOT/logs"
exec > >(tee -a "$RESULTS_ROOT/logs/simplify-ts-v1-8006.log") 2>&1

run_one() {
    local benchmark="$1"
    local stem="$2"
    echo "[start] $benchmark $stem"
    CUDA_VISIBLE_DEVICES="" \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    .venv/bin/python -u scripts/eval_memory_predictions.py \
        --benchmark "$benchmark" \
        --predictions "$PREDICTIONS_ROOT/$stem.jsonl" \
        --output-dir "$RESULTS_ROOT" \
        --semantic-model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
        --no-semantic \
        --simplify \
        --simplify-base-url http://127.0.0.1:8006/v1 \
        --simplify-model /raid5/zhiyangli/model/Qwen2.5-7B-Instruct
    echo "[done] $benchmark $stem"
}

run_one locomo naive_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo rerank_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo subquery_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo adaptive_rag__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo ircot__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo rat__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo raptor__locomo__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one locomo graphrag_ms__locomo__qwen25-7b__ctx-ts-v1__20260918-embed8017

run_one mab_lme naive_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme rerank_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme subquery_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme adaptive_rag__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme ircot__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme rat__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme raptor__mab_lme__qwen25-7b__ctx-ts-v1__20260917-single-gpu
run_one mab_lme graphrag_ms__mab_lme__qwen25-7b__ctx-ts-v1__20260918-embed8017

echo "[all-done]"

````
