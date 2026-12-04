# InstructRAG controlled-retrieval suite

The controlled variants use `planned` (I05 / IR-PR), `feedback` (I06 / IR-FR)
and `adaptive` (I07 / EFS) modes. `scripts/run_instructrag_instances.py` is a
small evaluation runner. Copy `configs/experiments/instructrag_suite.example.yaml`
to a local file and set its model, upstream InstructRAG checkout, demonstrations,
and dataset paths. For example:

```bash
python scripts/run_instructrag_instances.py --config /path/to/instructrag.yaml \
  --datasets hotpotqa --instances baseline i05 i06 i07 --n 3 \
  --ports 7010 --output-dir /path/to/new/output
```

The output directory must not already exist. The serial runner accepts one
local port and uses the shared `run_method` pipeline. Each selected variant is
constructed and run independently; choose only `--instances i07` to run EFS
alone. Predictions, traces and metrics are written under their standard
subdirectories, with one run ID per dataset and variant. The service at the
configured port must expose an OpenAI-compatible completion endpoint. The upstream reader,
its tokenizer, BM25S, PyYAML, PyTorch, model, datasets and demonstrations must
be installed or obtained separately. The 2Wiki demonstration file used in the
historical run has SHA-256
`368d7f165975504c10f99c4ba91a805f81c91851f5f2abda481bd30d22f3ae89`;
the original acquisition procedure is described in `docs/instructrag_hotpotqa_smoke.md`.

`src/ragbench/data/instructrag_suite.py` extracts dataset preparation from the
historical agentic suite and shared7b loader. On the original local data, the
full LoCoMo (1,540), MAB-LME (300), NQ-REAR (1,000), and HotpotQA
(1,000) samples match the historical loader in question IDs, questions, answers
and corpus hashes. The remaining datasets,
model calls and full end-to-end outputs still require equivalence checks.

This runner uses raw QA EM/F1 and executes variants independently; it is not a replacement for
the original full paired experiment runner. The historical full runner reused
identical I06/I07 model responses per question, supported resume, and tracked
logical versus physical token costs separately. Its memory evaluation used a
historical answer simplifier and set-F1. Reproducing those results requires
porting and validating that workflow, including the later unified re-scoring
protocol; do not infer the published paired results from this smoke runner.
