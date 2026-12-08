---
trigger: always_on
description: Disciplined engineering workflow, scoping, testing, and verification standards for continuing development.
---

# Development Workflow Rules

1. **Inspect Existing Implementation Before Modifying It:** Always inspect existing modules (`src/`), Streamlit sections (`app.py`), tests (`tests/`), and diagnostics (`diagnostics/`) before proposing edits or writing new helpers. Do not recreate functionality that already exists cleanly.
2. **Preserve Completed Modules:** Keep established public APIs, frozen invariants, and verified audit behaviors intact across `data`, `preprocessing`, `vegetation`, `features`, `datasets`, and `scripts` unless repairing a proven bug.
3. **Work in Sequential, Scoped Tasks:** Address one authorized milestone or tightly scoped engineering unit at a time without drifting into unauthorized features, premature model training, or speculative refactors.
4. **Add or Update Tests for Code Changes:** Every behavioral change or new module must include deterministic, self-contained tests under `tests/` using synthetic arrays or `tmp_path` fixtures (never requiring local `111 GB` raw cubes to run).
5. **Run Regression Tests:** Execute the full `pytest` suite after edits and confirm zero unintended regressions before concluding a task.
6. **Review Completion Evidence:** Inspect diffs (`git status`, `git diff`), verify affected files, confirm paths/symbols/metrics against actual tool output, and update affected docs/manifests if interfaces change.
7. **Never Report Unverified Success:** Only report tests, CLI commands, Streamlit runs, or remote downloads/pushes as passing if actually executed after the final edit and observed to succeed. Clearly label anything documented-only or untested on the current environment.
8. **Do Not Start Subsequent Tasks Before Review:** Treat each task boundary (including fresh-session onboarding audits) as a deliberate review checkpoint; wait for explicit user review/approval before beginning the next major phase or heavy computation.
