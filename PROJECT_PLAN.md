yubi-challenge-khushi-rawat/
├── AGENTS.md                        # Short standing rules: invariants, clocks, BLOCK_ESCALATE, cuts
├── PROJECT_PIPELINE.md              # Architecture, C1-C5, INV-01..13, 17h schedule, & submission spec
├── pyproject.toml / uv.lock / Makefile
├── bundles/                         # policy_v1.json, policy_v2.json, policy_bad_v3.json, policy_regress_v2b.json
├── assets/                          # glove_50d_trimmed.npy, vocab.json, embeddings.sha256
├── src/
│   ├── core/                        # models.py, ota_controller.py, ingestion.py
│   ├── verification/                # normalizer.py, validators.py, symbolic_engine.py, neural_scorer.py, arbiter.py
│   ├── runtime/                     # engine.py, simulator.py, benchmark.py, cli.py
└── tests/