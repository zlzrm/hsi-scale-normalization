# Rerunning the experiments

Two tiers. Tier 1 needs nothing but NumPy and matplotlib; Tier 2 needs the
SiamBAG release, the HOT2020 data and a GPU (see `README.md`, "Setup").

---

## Tier 1 — regenerate every table and figure (seconds)

```bash
python config_audit.py
python repro_table.py
python report_degrade.py
python make_figures.py
```

Expected: the four outputs match the committed files byte for byte. If any
differs, the committed record and the script have drifted apart, which is a bug
worth reporting — the whole claim of the manuscript is that these numbers are
generated, not transcribed.

`git status` after a Tier-1 run should be clean. If it is not, the run wrote
something different from what is tracked.

---

## Tier 2 — rerun the scans

All three scans are driven by `run_v1.py`, which takes the geometry on the
command line (`--context`, `--instance_sz`) and evaluates one sequence at a time.
Per-sequence wall time is printed at the end of each line and is also in the
committed logs under `experiments/grid/*.log` (26–37 s per sequence per scale
on the machine that produced them).

### Orthogonal profiles — Table 8–9, Figure 3

```bash
python aligned_scan.py
```

Fixed budget: 4 sequences (`coke, car3, board, trucker`), first 100 frames each.
Only `(instance_sz − 127) % 8 == 0` steps are used, so the response map stays
aligned with the anchor grid; the earlier sweep that ignored this is kept as
`grid_scan.py` and shows why it matters (≈5 Success points of pure artefact).

* **P arm** — `rho` held at ≈1.134, target pixels varied: `ins = 231, 271, 279,
  287, 295, 303, 343` → `P = 45.9 … 95.2`.
* **rho arm** — `c = 0.5`, so `P = 63.5` throughout, search window varied:
  `ins = 215, 239, 271, 303, 343`.

Expected: P-arm range 0.6628 with the peak at `P = 66.98`; rho-arm range 0.0153
over a 2.87×–7.29× change in search area.

### Geometry-matched transfer — Figure 4

```bash
python geometry_transfer.py                # trains any missing weights, then evaluates
python geometry_transfer.py --eval_only    # evaluation only
```

Three geometries (`p63`, `p67`, `p78`; all satisfy the alignment constraint and
keep `rho` ≈ 1.134) × three weights, fine-tuned on the `train` subset with
600 iterations, lr 5e-4, batch 8, seed 0. Full fine-tuning is used rather than
LoRA because `inject_lora` only touches the backbone: the detection head has to
change too, or "matched training" cannot happen at all.

Pipeline self-check: `W63@p63` should reproduce 0.4839 on `coke` (0.6552 with the
original weights). If it does not, the training loop drifted and the matrix is
not comparable.

### Resolution degradation — Figure 5, Tables 10–12

```bash
python degradation_scan.py                 # 88 runs: 8 scales × 11 sequences
python report_degrade.py
```

The hyperspectral cube is resampled spatially by `s` and the ground-truth box
scaled with it, so `P`, `N_cell` and `instance_sz` stay fixed and only the number
of real pixels on the target changes. `s = 1.00` is the same path as the `p63`
arm of `aligned_scan.py` and is used as a bit-for-bit consistency check.

`--min_target_sz` (default 10 px) exposes the hard-coded floor in the original
implementation: below it, the predicted box is inflated and Success drops for
reasons unrelated to resolution. The paper's main curve uses 2 px; the 10 px
variant is in `degrade_report.md` under "实现下限的干扰".

---

## Per-sequence metric dumps

```bash
python eval_report.py --root $HOT2020_ROOT --subset test
```

`experiments/summary_baseline.json` is the aggregate over 35 test sequences,
16,539 frames, full length. It is the input to `repro_table.py` and the only
place the 0.6209 / 0.8693 figures come from.
