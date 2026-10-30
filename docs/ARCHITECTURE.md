# ForkLab v0.1 implementation

- `cli.py`: argparse dispatch for analyze/spec, experiment create/run, compare.
- `git_reader.py`, `analyzer.py`, `specification.py`: isolated bare Git reads, AST/keyword evidence, reviewable drafts. No external repository execution.
- `experiments.py`: strict YAML/fixture validation, exclusive ID/run output creation, immutable config/data snapshots, environment/source metadata and latest-success CSV selection.
- `retrieval.py`: rank-bm25; lazy optional sentence-transformers CPU loading from a pinned, hash-checked local model; normalized-vector cosine; equal-weight RRF.
- `evaluation.py`: graded gain `2^relevance-1`, logarithmic discount, nDCG@10 and binary Recall@100 macro means. Queries with zero ideal gain/zero positive judgments contribute zero.
- `data/sample_ir.json`: small synthetic fixture included with package; not a benchmark.

Execution writes success metadata last. Expected execution failures produce failed metrics (null quality values) and error metadata. Invalid configuration is rejected before allocating a run. Full-disk/unwritable output and process termination cannot guarantee a complete failure record. Writes use new paths/exclusive creation; ID collisions fail without overwriting existing runs.

Dense dependencies are optional and imported only for Dense/Hybrid. The CLI never provisions a model. Local-only loader, token=False, trust_remote_code=False and safetensors prevent implicit model downloads and custom model code. Model manifest authenticity depends on approved provisioning; hashes detect later file changes but are not a substitute for a signed trust system.

The source SHA256 and installed library versions make a run traceable when Git HEAD is unavailable. Dataset/qrels hash plus evaluation version gates comparisons. Cross-platform floating-point bit equality is not promised. Peak RSS is process-wide, not model-only memory.
