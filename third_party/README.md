# Third-party source snapshots

`Debate-Augmented-RAG/` is an unmodified snapshot of the tracked files from
[Huenao/Debate-Augmented-RAG](https://github.com/Huenao/Debate-Augmented-RAG)
at commit `c035ee1b7e6bc9fa67d5a104df1c2175a8300666`. This is the revision
recorded and used by the main-branch DRAG adapter. The upstream Apache-2.0
license is retained in that directory. The snapshot is checked into this
repository rather than maintained as a Git submodule.

`InstructRAG/` is a snapshot of the tracked files from
[weizhepei/InstructRAG](https://github.com/weizhepei/InstructRAG) at commit
`8147bbc6a4794b15145183cb8b26761b74efed76`, with its MIT license retained.
Its `.gitignore` is adjusted only to include the demos described below.
The historical InstructRAG-ICL experiments use the author's two 2Wiki demos,
which are not part of the source repository. They are included at
`InstructRAG/dataset/2WikiMultiHopQA/demos.json`, copied from the retrieval-
augmented dataset archive linked from `InstructRAG/dataset/README.md`. The file's SHA256 is
`368d7f165975504c10f99c4ba91a805f81c91851f5f2abda481bd30d22f3ae89`.
The source code's MIT license does not establish the dataset's redistribution
terms, which remain to be confirmed before publishing the dataset file.

DRAG uses `intfloat/e5-base-v2`. After obtaining the model locally, launch
the E5 service in an environment with PyTorch, Transformers and NumPy:

```bash
python scripts/services/serve_drag_e5.py --model /path/to/e5-base-v2 --device cuda:0
```

The default endpoint is `http://127.0.0.1:7027/encode` and the default cache is
`results/drag_e5_cache`. The service returns paths to cached arrays, so the
DRAG runner and service must share that filesystem. Both DRAG and InstructRAG
still require independently verified environment setup instructions.
