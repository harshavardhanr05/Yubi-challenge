# illiquidiq: coding conventions

- Spec: follow the SRS sections 5–9; public names and signatures are fixed.
- Python 3.11, uv. Add dependencies only with `uv add`; never hand-edit uv.lock.
- core/ = pure functions, frozen dataclasses, float64, no pandas, no I/O, no randomness.
- No magic numbers outside configs/*.yaml. Generator parameters are read ONLY by data/generator*.py.
- Point-in-time: every time join uses merge_asof(allow_exact_matches=False) via features.common.asof_strict. Never use data dated >= as_of.
- Determinism: all randomness from utils.seeding child generators; LightGBM deterministic=True, fixed num_threads.
- Every new function gets a unit test in the matching tests/unit/<pkg>/ file in the same change.
- Every edge case ID (EC-xx) and invariant (INV-xx) is referenced in a test docstring.
- Keep files under 300 lines. Run `make lint test` before saying a task is done.
- Never weaken or delete a failing test to make it pass; report it instead.
- Record AI-introduced defects and their fixes in docs/ai_audit_log.md.
