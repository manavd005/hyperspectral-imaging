# Antigravity First Session Onboarding Instructions

Use this guide when opening the `hyperspectral-imaging` repository in a fresh Antigravity workspace (macOS or Windows). The first session MUST be a **read-only onboarding audit and familiarization session**—do not edit segmentation code, download bulk archives uninvited, or train ML models.

---

## Ready-to-Paste First Prompt for a New Antigravity Conversation

```text
Perform a read-only onboarding audit and familiarization check for this HyperCrop Health Intelligence repository before we plan or execute our next scoped task.

Follow these exact steps:
1. Confirm you have read root `AGENTS.md` and the active `always_on` rules in `.agents/rules/` (`hyperspectral-science.md`, `development-workflow.md`, `data-integrity.md`).
2. Read the core handover, research, and latest audit documents:
   - `docs/ANTIGRAVITY_HANDOFF.md`
   - `docs/research/TASK_7A_DATASET_RESEARCH.md`
   - `reports/grapevine_task_7e_r2_r2_audit/TASK_7E_R2_R2_TARGETED_AUDIT.md`
   - `docs/SCIENTIFIC_METHODOLOGY.md`
   - `docs/KNOWN_LIMITATIONS.md`
3. Inspect the current codebase structure across `src/`, `tests/`, `scripts/`, `reports/`, `diagnostics/`, and `app.py` (including both `src/datasets/grapevine_leaf_analysis.py` and `src/datasets/grapevine_inclusive_leaf_analysis.py`).
4. Check `git status -sb` and `git log --oneline -n 5` to confirm branch `main` and current commit.
5. Run the automated test suite (`pytest -ra`) offline without altering source files or tests.
6. Check read-only whether `datasets/grapevine_poc/` (8 approved Specim IQ cubes, `doi:10.57745/WW7TY7`) and `minor project data/` (`$WHEAT_SEPTORIA_DATA_DIR`) exist locally and confirm both are ignored by Git (`git check-ignore`, `git ls-files datasets/`).
7. Acknowledge all active scientific constraints:
   - Both 8-cube Grapevine POC and Wheat Septoria remain strictly `NO-GO` for supervised disease ML (no pixel lesion masks, no severity scores, leaf-level diagnoses != pixel ground truth).
   - Preserve frozen conservative (`{0..4}`) and inclusive (`{0..6}`) masks separately; keep glare (`5`) and internal shadows (`6`) separate; preserve non-uniform `204`-band wavelengths (`397.32–1003.58 nm`) and reflectance `> 1.0`; keep Gao `NDWI` `UNAVAILABLE`.
   - Note the confirmed deferred defect from Task 7E-R2-R2 (`morph_closing(disk(1))` reintroducing core `NaN`/`Inf` pixels before R2 -> next **Task 7E-R2-R3**).
8. Output a concise, grounded **Onboarding Status Report** clearly separating verified runtime checks from missing local datasets or stale Task 6.x README/docs.
9. Confirm readiness for the next authorized task (e.g., Task `7E-R2-R3`) and STOP — wait for my explicit task prompt and approval before modifying any code, running heavy scripts, or committing/pushing.
```
