# Patient-adaptive ECG classification on an FPGA–ARM SoC

Code, locked protocol and result files for the article

> D.-T. Dao, T. V. Le, *Patient-Adaptive ECG Classification on an FPGA–ARM SoC: Record-Level Robustness and Hardware Evaluation*, Biomedical Signal Processing and Control, under review (revision 1, December 2026).
>
> The submitted version was titled *Robust and Energy-Efficient Patient-Adaptive ECG Classification Through FPGA–ARM Co-Design* (release `v1.0-bspc-submission`).

A bit-exact 8-bit dual-branch 1D-CNN accelerator runs on the programmable logic of a Kria KV260. Only its output layer
(128 int8 weights and four 32-bit biases, 144 bytes) is writable over AXI4-Lite. The ARM Cortex-A53 computes a patient-specific
update from the labelled beats of the first five minutes of each recording with one of two rules:

- **GA-R**: anchor-regularised gradient update with capped class weights, a trust region and a scale-invariant int8 mapping (updates all 144 bytes of parameters);
- **offset_int**: integer bias offset computed from beat counts with a Mitchell logarithm (changes only the four biases, 16 bytes).

All results are retrospective, on annotated PhysioNet recordings.

## Repository layout

| Folder | Content |
|---|---|
| `adaptation/` | Adaptation rules and baselines (`pa_adapt.py`, `rev4_methods.py`, `fair_methods.py`), bit-exact integer reference model (`hw_ref.py`), data loading and integer preprocessing |
| `models/` | Global model, five seeds (`global_f2/`), and the 15 fold models of the nested cross-validation on DS1 (`nested_folds/`) |
| `training/` | Training and hardware-export notebooks of the global model |
| `experiments/` | Scripts of every experiment: DS1 selection, DS2 evaluation, noise and ablation, external transfer, blind test, supplementary checks |
| `hardware/` | HLS sources, Vivado outputs (bitstream, `.hwh`, reports) and PYNQ notebooks for the KV260 |
| `protocol/` | Locked protocol, its SHA-256 file and the locked selection files |
| `results/` | CSV/JSON result files behind every table and figure |
| `paper/` | Figure script |
| `data/` | Download script for the PhysioNet databases (data are not redistributed) |
| `large_files_for_zenodo/` | Large derived files (fold data, DS2 data, integer embeddings), archived on Zenodo |

The scripts contain the absolute paths of the authors' environment; `PATHS.md` maps them to this repository.

## Checking the locked protocol (Table S12)

```bash
sha256sum protocol/protocol_bosung_20261026.md adaptation/fair_methods.py \
          protocol/locked/ds1_selected_rev5b_20261025.json protocol/locked/e13_selected.json \
          large_files_for_zenodo/D1_nested.pkl
```

| File | SHA-256 |
|---|---|
| `protocol_bosung_20261026.md` | `6cf67960bb0ae0fd96832694680faab88b279d8854e886d06731865f59462bcc` |
| `fair_methods.py` | `406117c93a742f9a34874c896542f0c18e617a806cdc31dc670f42330e0f3d54` |
| `ds1_selected_rev5b_20261025.json` | `4a5abf2e211522cafabee815b136fc25265bbde1c999a0a2218e8f6750fbdc2c` |
| `D1_nested.pkl` | `43c722a16f307a93a022fe8a3ad1a3a7f8c62d4e007cb2b461be8e0fc5ecabab` |
| `e13_selected.json` | `b340f613251c5403067ddb380b57746ad18e46f963de13abc0341d43f0d6a18b` |

`SHA256SUMS.txt` lists the digests of the files in this release. Regenerate it after adding the hardware files (`collect_from_H.ps1`).

## Where each result comes from

| Paper item | Script | Result file |
|---|---|---|
| Nested CV on DS1, fold models | `experiments/selection/nested_train.py`, `build_d1_nested.py` | `models/nested_folds/`, `results/paper_tables/nested_train_log.txt` |
| Hyperparameter selection by S_rob (Sec. 4.1) | `experiments/selection/run_ds1_select_v2.py`, `gate_compare_v2.py` | `results/paper_tables/ds1_selection_rev5b_20261025.csv`, `protocol/locked/ds1_selected_rev5b_20261025.json` |
| Fair baseline selection (Table S2) | `experiments/selection/run_grid_ds1.py`, `e13_select.py` | `results/supplementary_experiments/ds1_e13_head_scratch_fair.csv`, `protocol/locked/e13_selected.json` |
| Table 4, Fig. 4 (board, seed 3) | `hardware/pynq/session1_rev5b/`, `session2_rev5c/`, `experiments/ds2_evaluation/report_cm_rev5b.py` | `results/board/f2a_rev5b_board_20261025.json`, `f2a_rev5c_board_20261029.json`, `cm_seed3_rev5b.json` |
| Table 5, Table 6 (DS2, five seeds, Wilcoxon) | `experiments/ds2_evaluation/paper_tables_rev5b.py`, `e13_eval_ds2.py` | `results/paper_tables/main_rows.csv`, `main_summary.csv`, `wilcoxon.csv`, `results/supplementary_experiments/e13_*.csv` |
| Full-network baselines in Table 5 | `experiments/baselines_fullnet/ecg_pa_exp4_v2.ipynb` | `results/baselines_exp4/` |
| Table 7 (update energy) | `hardware/pynq/session*/` | `results/board/*.json` (key `energy`) |
| Table 8, Fig. 5 (label noise) | `experiments/ds2_evaluation/paper_tables_rev5b.py`, `e13_eval_ds2.py` | `results/paper_tables/noise.csv`, `results/supplementary_experiments/e13_noise.csv` |
| Table 9, Fig. 6 (record-level deterioration) | `experiments/ds2_evaluation/rec_delta.py`, `rec222_bosung.py`, `e14_tradeoff.py` | `results/paper_tables/e8_record_*`, `results/supplementary_experiments/e14_record_scores.csv`, `rec222.json` |
| Anchor ablation on DS2 (Sec. 5.6) | `experiments/noise_and_ablation/abl_noanchor_20261109.py` | `results/supplementary_experiments/abl_noanchor_20261109.json` |
| Fig. 7, Table 10 (Pareto, decision table) | `paper/make_figs_bspc.py` | board and DS2 result files above |
| Table 11 (INCART, SVDB) | `experiments/external/make_nb_ext_rev5c.py` → notebook | `results/external_rev5c/` |
| Table 12 (blind test, European ST-T) | `experiments/blind_edb/run_blind.py`, notebook | `results/blind_edb/` (`run_log.json` holds the run time and input digests) |
| Fig. 8 (DS1 vs DS2 grid) | `experiments/selection/e15c_grid_ds2.py`, `e15c_summary.py` | `results/supplementary_experiments/e15c_*` |
| Table S1 (inference latency/energy) | `hardware/pynq/kv260_f2a_inference_perf.ipynb` | `hardware/pynq/f2a_inference_perf.json` |
| Table S3 (GA-R vs offset_int) | `experiments/ds2_evaluation/e14_tradeoff.py` | `results/supplementary_experiments/e14_wilcoxon_GAR_vs_offset.csv` |
| Table S4 (ablation) | `experiments/ds2_evaluation/paper_tables_rev5b.py` | `results/paper_tables/ablation.csv`, `rescale.csv` |
| Table S5 (numerical stability) | `experiments/selection/numstab_rev5b.py` | `results/paper_tables/e12_numstab_rev5b_20261025.csv` |
| Table S7 (sensitivity of fixed constants) | `experiments/selection/run_grid_ds1.py` | `results/supplementary_experiments/ds1_e15b.csv` |
| Table S10 (blind test per subject, post hoc) | `experiments/blind_edb/blind_edb_subject_posthoc_20261109.py` | `results/supplementary_experiments/blind_edb_subject_posthoc_20261109.json` |
| Table S11 (anchor check on DS1) | `experiments/supplementary_checks/ds1_anchor_ablation_20261111.py` | `results/supplementary_experiments/ds1_anchor_ablation_20261111.json` |
| Causal-calibration check (Discussion) | `experiments/supplementary_checks/causal_cal_check_20261111.py` | `results/supplementary_experiments/causal_cal_check_20261111.json` |

Files with the suffixes `_nested_eta*`, `gate_compare_old` or `rev5` (without `b`) are earlier runs kept for traceability; the paper uses the `rev5b`, `e13`–`e15c` and later files.

## Running

1. `pip install -r requirements.txt`
2. `python data/download_physionet.py physionet`
3. Download the large files from Zenodo into `large_files_for_zenodo/` and check them against `SHA256SUMS.txt`.
4. Set `PYTHONPATH` to `adaptation/` and edit the paths at the top of the script you run (`PATHS.md`).

Training and the external/blind notebooks need TensorFlow; the adaptation rules and statistics need only NumPy, SciPy and pandas.
The board notebooks run on a Kria KV260 with PYNQ and the files in `hardware/vivado/`.

## License and citation

Code: MIT (see `LICENSE`). Please cite the article (see `CITATION.cff`).
The PhysioNet databases are subject to their own licences.

## Revision 1 (release `v1.1-bspc-revision1`, December 2026)

The analyses added in response to the peer review are in the folders below. They followed protocol addenda that were hashed before they were run (`protocol/revision1/`), and no configuration of the submitted version was reselected. All files of release `v1.0-bspc-submission` are unchanged.

| Paper item (revised manuscript) | Script | Result file |
|---|---|---|
| Record-wise macro-F1, harm-threshold curves (Fig. 5, Table S6), effect sizes (Table 10), direct comparisons (Table S5), harm counts GA-R vs. fair baseline (Table 12), blind test by lead group (Table 15), N/S/V (Table S10), SDs (Table 9) | `experiments/revision1_posthoc/run_rev1_posthoc.py` | `results/revision1_posthoc/out_rev1_20261217/P1`–`P9_*.csv` |
| Oracle output layer (Section 6.4, Table S17) | `run_P10_oracle.py` | `P10_oracle_*.csv` |
| Anchor resampling (Table S16) | `ds1_build.py`, `run_P11_anchor_resample.py` | `P11_anchor_resample.csv` |
| Representative records (Fig. 7) | `run_P12_records.py`, `paper/make_figs_rev1.py` | `P12_records_seed3.json` |
| Patient-level harm counts (Table 12) | `run_P14_patient_level.py`, `verify_incart_patients.py` | `P14_patient_level.csv` |
| DS1-selected residual backbone (Table 16, Table S18) | `experiments/revision1_strong_backbone/run_p13.py` | `results/revision1_strong_backbone/` |
| Board measurements of December 2026 (Table 17, Table S1) | `hardware/pynq/session3_rev1_20261217/` | `results/board/f2a_rev1_bspc_board_20261217.json` |
| Figures 4, 5 and 7 | `paper/make_figs_rev1.py` | -- |

Protocol digests (Table S21):

| File | SHA-256 |
|---|---|
| `protocol_rev1_posthoc_20261217.md` | `6a7512d644b07355a0fb456c8669a920089e7d8144a66a30cda81f92bf1f78ce` |
| `protocol_rev1_posthoc_addendum1_20261217.md` | `77c7f81aa8d1c5c352e883ad273ff9ea6400b543e0239f59d9894ed79e167772` |
| `protocol_rev1_posthoc_addendum2_20261217.md` | `9a79a95d749e308dfb0ef32d6fb791a3740acc1d730b4bbc7ac13d44e28df80c` |
| `protocol_rev1_posthoc_addendum3_20261220.md` | `3070177056205d998a3a4b158311b748cd19814b3520ba05ef2ac04db9cfa65b` |
| `protocol_P13_strong_backbone_20261217.md` | `3309ec866168739a60e4f051aafb43cf95ad2b7c21ea611f54c92b5f8e92369f` |

`SHA256SUMS_revision1.txt` lists the digests of all files added in this release. The DS1 cache used by `run_P11_anchor_resample.py` (`ds1_exp4_cache.npz`) can be rebuilt with `ds1_build.py` and is also archived on Zenodo (new version of the record).
