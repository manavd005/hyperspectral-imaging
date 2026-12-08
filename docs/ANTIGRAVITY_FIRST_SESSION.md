# Antigravity First Session Onboarding Instructions

Use this guide when opening a freshly cloned `hyperspectral-imaging` repository in a brand-new Antigravity workspace on any developer laptop. The first session MUST be a **read-only audit and familiarization session**—do not jump straight into code edits, model training, or data downloads.

---

## Ready-to-Paste First Prompt for a New Antigravity Conversation

Copy and paste the prompt block below into your first Antigravity chat in the workspace:

```text
Perform a read-only onboarding audit and familiarization check for this HyperCrop Health Intelligence repository before we plan any new edits or downloads.

Follow these exact steps:
1. Confirm you have read root `AGENTS.md` and the active workspace rules in `.agents/rules/` (`hyperspectral-science.md`, `development-workflow.md`, `data-integrity.md`).
2. Read the complete handover and governance documentation in `docs/`:
   - `docs/ANTIGRAVITY_HANDOFF.md`
   - `docs/PROJECT_HISTORY.md`
   - `docs/PROJECT_STATUS.md`
   - `docs/SCIENTIFIC_METHODOLOGY.md`
   - `docs/KNOWN_LIMITATIONS.md`
   - `docs/DATASET_RECONSTRUCTION.md`
   - `docs/NEXT_STEPS.md`
3. Inspect the actual workspace directory layout across `src/`, `tests/`, `scripts/`, `data/`, `diagnostics/`, `sample_data/`, and `app.py`.
4. Check `git status -sb` and `git log --oneline -n 5` to verify the repository state and current commit on `main`.
5. Run the automated test suite (`pytest -v`) and verify `python scripts/reconstruct_dataset.py --list` (do NOT download archives or mutate local files).
6. Inspect `data/dataset_manifest.json` and check whether `$WHEAT_SEPTORIA_DATA_DIR` / `minor project data/` currently exists on this machine; if local acquisitions exist, inspect them strictly read-only (`--verify-only --skip-binary-scan` or directory inventory).
7. Summarize and acknowledge all active scientific `NO-GO` decisions, calibration limits (`Raw DN != Reflectance`), `PARTIALLY_VERIFIED` coordinate boundaries, unverified physical leaf identity (`L1/L2/L3`), and missing lesion ground truth.
8. Produce a concise, implementation-aware **Onboarding Status Report** stating what is verified in this environment vs what raw datasets are absent locally.
9. Propose the single safest next recommended task (grounded in `docs/NEXT_STEPS.md` and our available local disk space/data).
10. Stop after the report and wait for my explicit approval before making any code changes, running dataset downloads, or starting any ML task.
```

---

## Expected Behavior During Session 1

- **No Automatic Edits:** The agent must not refactor `src/`, weaken validation tests, edit `app.py`, or touch original dataset files during onboarding.
- **No Unsolicited Downloads:** Running `scripts/reconstruct_dataset.py --list` reads `data/dataset_manifest.json` offline without triggering multi-gigabyte transfers.
- **Strict Grounding:** Any file path, symbol name, test count, or dataset readiness claim reported by the agent must match actual files and tool output observed in the fresh workspace.
