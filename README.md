# Leakage-Aware Fault Detection on GPVS-Faults

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23537370.svg)](https://doi.org/10.5281/zenodo.23537370)

Published work on the GPVS-Faults dataset (a grid-connected PV inverter recorded under seven fault types) often reports near-perfect fault classification. This repo checks where those scores come from. A random forest separates the runs at macro-F1 1.000 using only windows recorded before the estimated fault onset, so the model is recognizing the recording. Subtracting each run's own fault-free baseline helps across operating modes, but the shortcut stays: the same test still scores 0.897 (MPPT) and 0.961 (IPPT).

## Data
GPVS-Faults by Bakdi, Guichi, Mekhilef and Bounoua (2020), [doi:10.17632/n76t439f65.1](https://doi.org/10.17632/n76t439f65.1), CC BY 4.0. It has 16 runs (fault F0 to F7, each in MPPT and IPPT mode) with 13 signals sampled at 10 kHz. The data are not included here. Download `CSV_Files.zip` from Mendeley Data and unzip it to `data/raw/gpvs_csv/CSV_Files/`.

## Pipeline
| Script | Step |
|---|---|
| `00_explore.py`, `01_overview_plots.py` | Check sampling rate, run lengths and signals |
| `02_features.py` | Cut each run into 20 ms windows (one 50 Hz cycle), compute 52 statistical and 5 physical features |
| `03_onset.py` | Estimate when each fault starts, since the dataset does not publish onsets |
| `04_experiments.py` | Experiments E1 to E4, five seeds, five model families |
| `11_cnn.py` | 1D CNN on raw 20 ms waveforms for E2 and E3b |
| `12_detection_heldout.py` | E4 detection with thresholds set on the fault-free run from 4 to 9 s and checked from 9 s to the end |
| `07_sensitivity.py` | Sensitivity to onset error, guard band and baseline length |
| `13_checks.py`, `14_checks_summary.py` | Label shuffle, trivial baselines, raw versus referenced features, referencing on the shortcut test |
| `17_fault_time_check.py` | Repeats the onset-dependent parts with the published fault time of 7 to 8 s |
| `18_f4_window_check.py` | Tests whether the F4 alarms between 7 and 8 s stand out from fault-free data (stored scores only) |
| `19_cue_and_split_tests.py` | Permutation test of E2, E2 on one feature group at a time, E3a with whole time blocks held out |
| `05_figures.py`, `06_tables.py` | Figures and `results/tables.md` |

The added checks were planned in [docs/checks_plan_2026-11-03.md](docs/checks_plan_2026-11-03.md) before they ran, but after the main results were known. Scripts 17 to 19 follow plans frozen on 7 December 2026 before each test ran: [fault time](docs/prereg_faulttime_2026-12-07.md), [F4 windows](docs/prereg_f4_2026-12-07.md) and [cues and splits](docs/prereg_cues_2026-12-07.md). Each plan states what was already known when it was written. The main analysis was not preregistered.

## Results
Cross-mode scores below are macro-F1 over the six classes present in both modes (normal, F1, F2, F5, F6, F7). F3 has no usable MPPT windows, so the default seven-class score is not on one scale across directions. Those scores remain in `results/experiment_results.csv`.

| Test | Result |
|---|---|
| E1, every window labeled with its run's fault, random split | Random forest 0.999 to 1.000 |
| E2, pre-onset windows only, labeled by run | Random forest 1.000, CNN 0.969 to 0.998 |
| E2 with baseline-referenced features, time-blocked split, from 3 s on | Random forest 0.897 (MPPT), 0.961 (IPPT). Floor from trivial baselines 0.142 to 0.146 |
| E3b, train MPPT, test IPPT | LightGBM referenced 0.564, CNN referenced 0.486 |
| E3b, train IPPT, test MPPT | LightGBM referenced 0.524, CNN referenced 0.717 |
| E4, sliding-baseline detector | 12 of 12 locatable faults, delay up to 0.88 s, no false alarms in the held-out fault-free span |
| E4, static detector | Held-out false alarm rate 97.3% (MPPT), 79.9% (IPPT), so its crossings don't count as detections |

Referencing beat raw features for all four tree-ensemble comparisons (Holm p at most 0.0032). This test covers variation between windows only, because each class comes from one experiment per mode. Neither LightGBM nor the CNN wins in both directions.

### Checks added in version 1.2.0
| Test | Result |
|---|---|
| E2 on windows that end before 7 s (the published fault time), time-blocked split | Random forest 1.000 in both modes. Label-shuffle and dummy controls 0.13 to 0.14 |
| Same windows from 3 s on, baseline-referenced features | Random forest 0.907 (MPPT), 0.946 (IPPT) |
| E3b with every fault onset set to 8 s | Referencing beats raw features in all four tree-ensemble comparisons (Holm p at most 0.021) |
| E3b with every fault onset set to 7 s | Referencing wins in three of four. LightGBM, train IPPT, test MPPT: gain 0.038, 95% CI -0.013 to 0.088, Holm p 0.42 |
| F4L, sliding detector between 7 and 8 s | 21 of 50 windows above threshold, against at most 13 of 50 in 55 fault-free 1 s spans (Holm p 0.036). F4M: 0 of 50 |
| Permutation test of E2 (200 refits per mode) | Observed 1.000, largest permuted score 0.197 (MPPT) and 0.188 (IPPT), p 0.005, Holm p 0.010 |
| E2 raw features, one group at a time | Three DC means alone 0.961 (MPPT), 0.819 (IPPT). The 40 AC-side statistics alone 0.996, 0.999 |
| E2 referenced features from 3 s, one group at a time | AC side 0.874 (MPPT), 0.961 (IPPT), against 0.897 and 0.961 for all 52. DC side 0.533, 0.636. DC means 0.158, 0.322 |
| E3a, tree models, random windows vs whole time blocks held out | 0.97 to 1.00 random, 0.90 to 0.94 with 1 s blocks, 0.78 to 0.86 with 2 s blocks |

So the run shortcut does not depend on the estimated onsets, and the operating point is one cue but not the only one. After referencing, most of what still identifies a run sits in the AC-side signals. The F4L result is one run and is not counted as a detection: its mean PV current and DC power do not change across 7 s, and its scores are already high before 7 s.

Full tables are in `results/tables.md`, per-run outputs in `results_checks/`, `results_faulttime/` and `results_cues/`, figures in `figures/`.

## Reproduce
```bash
pip install -r requirements.txt
python code/02_features.py && python code/03_onset.py && python code/04_experiments.py
python code/12_detection_heldout.py && python code/07_sensitivity.py
python code/11_cnn.py && python code/11_cnn.py 0 1 2 3 4 5 6 7 8 9
python code/13_checks.py && python code/14_checks_summary.py
python code/17_fault_time_check.py && python code/18_f4_window_check.py && python code/19_cue_and_split_tests.py
python code/05_figures.py && python code/06_tables.py
```
On one CPU with no GPU, `13_checks.py` took 22 minutes and the two `11_cnn.py` runs took 26 minutes. `17_fault_time_check.py` took 20 minutes and `19_cue_and_split_tests.py` took 16 to 26 minutes. `13_checks.py`, `17_fault_time_check.py` and `19_cue_and_split_tests.py` take `--smoke` for a short version.

### Check the 0.897 and 0.961 figures
These come from check H4 and need version 1.1.0 or later. Version 1.0.0 does not have `13_checks.py`.
```bash
python code/02_features.py && python code/03_onset.py && python code/04_experiments.py
python code/13_checks.py && python code/14_checks_summary.py
```
In the H4 table that `14_checks_summary.py` prints, the `H4_E2_blocked` rows for `rf_delta` give 0.897 (MPPT) and 0.961 (IPPT), each the mean of five seeds. Everything above, plus `11_cnn.py`, was rerun on 12 November 2026 from a clean copy of this repo. All 260 check runs, the summary files and the CNN results matched the stored files exactly. Scripts 02 to 04, 12, 17 to 19 and 06 were rerun the same way on 14 December 2026. All 340 fault-time fits, all 184 cue-test runs and their summaries matched the stored files, apart from run IDs and timings.

## Limits
- One laboratory test rig and one dataset. The results say nothing yet about field inverters.
- Fault onsets are estimated, not ground truth. Bakdi et al. state faults start around 7 to 8 s, and 9 of the 12 locatable onsets here are later. Version 1.2.0 repeats the onset-dependent tests with the published time (table above). The shortcut result holds. The cross-mode gain from referencing holds with onsets at 8 s and in three of four comparisons at 7 s.
- F4 has no locatable onset and is left out of E3.
- Each mode has one fault-free run, and F2L alarms through its whole pre-onset part.
- The feature-group test trains on one group of features at a time. It does not say which single signal a model relies on.
- Raszka and Grycz independently reached the same core shortcut result in a [Zenodo deposit](https://doi.org/10.5281/zenodo.23646443) dated 25 October 2026.
- Public data only. No employer data, equipment or procedures were used.

Author: Khandoker Samiul Hoque (ORCID [0009-0008-0756-2395](https://orcid.org/0009-0008-0756-2395)). Code license: MIT. Manuscript in preparation.

## Versions
| Version | Date | Contents |
|---|---|---|
| 1.2.0 | 15 Dec 2026 | Scripts 17 to 19 with their frozen plans and results: the published fault time, the F4 window test, the permutation test, feature groups and block splits |
| 1.1.0 | 12 Nov 2026 | Scripts 11 to 14, held-out detection, the added checks H1 to H4. Reproduces 0.897 and 0.961 |
| 1.0.0 | 21 Oct 2026 | First release: scripts 00 to 07 only. Its README gives an older detector result, and it cannot reproduce the CNN, the held-out detection or the H4 figures |

Each version is archived on Zenodo. Version 1.2.0 is [doi:10.5281/zenodo.25218453](https://doi.org/10.5281/zenodo.25218453), version 1.1.0 is [doi:10.5281/zenodo.24170184](https://doi.org/10.5281/zenodo.24170184), and version 1.0.0 is [doi:10.5281/zenodo.23537371](https://doi.org/10.5281/zenodo.23537371). To cite the latest version, use the concept DOI [10.5281/zenodo.23537370](https://doi.org/10.5281/zenodo.23537370), which always points to the newest release. See [CHANGELOG.md](CHANGELOG.md) for details.
