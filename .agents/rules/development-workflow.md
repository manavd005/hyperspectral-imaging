---
trigger: always_on
description: Disciplined task-prompt workflow, baseline preservation, testing, and verification rules.
---

# Development Workflow Rules

1. **Inspect Existing Implementation First:** Always inspect existing modules (`src/`), scripts (`scripts/`), Streamlit sections (`app.py`), tests (`tests/`), `reports/`, and `diagnostics/` before proposing edits or writing helpers.
2. **Preserve Both Segmentation Baselines & Completed APIs:** Keep the frozen Task 7E conservative leaf mask (`src/datasets/grapevine_leaf_analysis.py`), generic morphology (`src/vegetation/masking.py`), and the Task 7E-R2 inclusive extension (`src/datasets/grapevine_inclusive_leaf_analysis.py`) cleanly separated unless a scoped task explicitly authorizes modifying one.
3. **Follow the Scoped Prompt-and-Review Loop:** Only execute work explicitly authorized by the user's current task prompt. After completing a task, present the detailed verification report and STOP so the user can review and issue `ACCEPT`, `CONDITIONAL ACCEPTANCE`, or `REJECT` before moving on.
4. **Add or Update Independent Regression Tests:** Every code change or bugfix (such as upcoming Task `7E-R2-R3` post-closing finite-pixel guarding) must include self-contained synthetic / `tmp_path` unit tests in `tests/` (never requiring raw `datasets/grapevine_poc/` or `minor project data/`).
5. **Run Full Regression Suite:** Execute `pytest -ra` (or `pytest -v`) after code modifications and report exact counts (`passed`, `failed`, `skipped`, `warnings`, runtime) from actual tool output.
6. **Review Completion Evidence & Report Honestly:** Never claim unverified success; explicitly report environment discrepancies, OS differences, and untested paths.
7. **Retain Git Control for User:** Never run `git push`, `git push --force`, `git reset --hard`, `git clean -fd`, `git rebase`, or unrequested commits when performing restoration/audit tasks; commit/push only when explicitly authorized.
