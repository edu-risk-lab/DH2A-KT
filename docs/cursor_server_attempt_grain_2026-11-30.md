# Cursor on GPU server — KC-row vs attempt package on the same eval grain (30 Nov 2026)

Paste from **You are on the GPU VPS** to the end into Cursor on the VPS after it has pulled `origin/main`.

Manuscript edits stay on the author laptop. Server work is dumps + one JSON + one TeX table. Do **not** add rows to family C. Do **not** run `scripts/67_xes_attempt_table.py`. Do **not** train new models unless a named checkpoint is missing.

---

You are on the GPU VPS for repo **edu-risk-lab/DH2A-KT**, branch **main**, remote **https://github.com/edu-risk-lab/DH2A-KT.git**.

## Goal

The manuscript reports a KC-expanded fold-0 LSTM package mean of
$+2.62\times 10^{-3}$ AUC (family C, Holm over 29) and an attempt-level
package mean of $+1.87\times 10^{-3}$ (family E-follow-up, BH over 3).
Those runs differ in the unit of the $L{=}400$ window and in multiplicity.
This job computes a **paired descriptive comparison** of the two package
effects on the **same** held-out attempts, learners, and seeds.

Collapse key: `(user_id, item_id, timestamp)`, keep the first KC-row of
each group (same proxy as the xes-attempt runs). Correctness is shared
across KC-rows of one attempt. Do not invent numbers.

Family E-follow-up only. Not Holm. Not family C.

## 0. Sync

```bash
git fetch origin
git checkout main
git pull --ff-only origin main
```

Need a ~24 GB GPU only if npz files are missing. Do **not** overwrite
`results/tables/credit_ladder_status.json`. Do **not** edit preregistration
files or tag `es-submit-2026-10-22b`.

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
ls results/checkpoints | head
```

## 1. Dumps needed (XES3G5M fold 0, ten seeds)

Seeds: `0 17 42 1234 2024 7 99 314 2718 3407`.

**A. KC-expanded models** (already dumped for the LSTM−attention CI if
those npz exist; skip when present):

- `xes3g5m_fold0_xes-ref_time-package_s{seed}.npz`
- `xes3g5m_fold0_xes-ref_no-time_s{seed}.npz`

If missing, rescore from `results/checkpoints/` with
`scripts/03_train_tier1.py ... --eval-checkpoint <pt> --dump-predictions <npz>`
using the same command construction as `scripts/61_learner_bootstrap.py`
(`_run_files` for group `xes-ref`, arms `time-package` / `no-time`).

**B. Attempt-trained models** (`xes-attempt` group; collapse already in
training). Dump analogously if npz are absent:

- `xes3g5m_fold0_xes-attempt_time-package_s{seed}.npz`
- `xes3g5m_fold0_xes-attempt_no-time_s{seed}.npz`

Each npz must contain `user_ids`, `item_ids` (or the item field used in
training), `timestamps` (or the time field used in training), `targets`,
`probs`. If a field name differs, record the mapping in the JSON; do not
guess labels.

Do **not** commit `results/predictions/` or `*.pt`.

## 2. Analysis (CPU after dumps)

For each seed, for the KC-expanded package and no-time arms:

1. Collapse scored rows by `(user, item, timestamp)`, keep the first
   KC-row, so each remaining row is one attempt.
2. Compute pooled held-out evaluation AUC on those collapsed rows
   (`dh2_kt_auc` definition: original valid∪test learners of fold 0).
3. $\Delta^{\mathrm{KC\to att}}_s = \mathrm{AUC}_{pkg}-\mathrm{AUC}_{no\text{-}time}$
   on that collapsed set.

For the attempt-trained arms, compute
$\Delta^{\mathrm{att}}_s$ on the same seed, **intersecting** the collapsed
KC-expanded attempts with the attempt-trained scored attempts (same
learners). If item/time keys cannot be aligned, stop and report which
fields are missing; do not drop keys silently.

Report, over the ten seeds:

- mean and two-sided 95% $t$ LCB of $\Delta^{\mathrm{KC\to att}}$
- mean and LCB of $\Delta^{\mathrm{att}}$ on the intersection
- mean and LCB of $\Delta^{\mathrm{KC\to att}}-\Delta^{\mathrm{att}}$
  (paired by seed)
- $n$ attempts, $n$ learners on the intersection (should be the same
  for both arms within a seed)
- per-seed values

Write `results/tables/xes_attempt_grain_compare.json` and
`paper/tables/table_attempt_grain_compare.tex`. Caption must say:
fold 0 only; $L{=}400$ still differs in unit between the two trainings;
not a family-C credit; not Holm.

If dumps fail, leave the JSON `"pending": true` and list missing files.

## 3. Commit and push (only these)

```bash
git add results/tables/xes_attempt_grain_compare.json paper/tables/table_attempt_grain_compare.tex
git status
git diff --cached
git commit -m "Compare KC-row and attempt package deltas on shared fold-0 attempts."
git pull --ff-only origin main
git push origin main
```

No `--force`, no `--amend`. Never add checkpoints, predictions, PDFs,
`paper/main.tex`, or `docs/preregistration_primary_rule.md`. If
`credit_ladder_status.json` changed, restore it.

## Done when

Reply with: (1) SKIP/rescore/MISSING counts for the 40 npz, (2) intersection
$n$ attempts and learners, (3) the three means and LCBs $\times 10^{-3}$,
(4) commit SHA after push.
