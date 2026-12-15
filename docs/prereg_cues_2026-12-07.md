---
type: analysis-plan
title: "Paper B tests of three readings in the draft, analysis plan"
description: Plan for a formal test of the shortcut probe and for testing two readings the draft states without a test, the operating point as the cue and neighbouring cycles as the reason for high random-split scores. Frozen before the tests ran.
status: stable
---
# Analysis plan for the cue and split tests. Frozen on 2026-12-07, before these tests ran.

The audit of 6 December lists three statements in the draft as readings that were never tested, and the findings note
says the shortcut result has no formal test. This plan covers what the stored data can test. The third reading, that
weak transfer between modes comes from different fault signatures, cannot be tested with one experiment per fault and
mode and stays a reading.

Already seen when this was written: all main results, the checks of 3 November and of this date, the SHAP ranking for
the cross-mode model, and the mean signals of each run. Not seen: any score of the probe on a subset of features, any
score under a block split, any permutation distribution.

| Item | Value |
|---|---|
| Script | `paper_b/code/19_cue_and_split_tests.py`, output in `paper_b/results_cues/` |
| Data | `paper_b/results/windows.csv`, `onsets.csv`. Labels, onsets, guard band and baseline as in `04_experiments.py` |
| Models and settings | Those in `04_experiments.py`, unchanged |
| Metric | Macro-F1. For G3 the macro-F1 over the six classes without F3, because F3 has 45 windows and can fall on one side of a block split |
| Seeds | 0 to 4 |
| Minimum meaningful effect | 0.05 macro-F1, as before |

## Feature groups, fixed here
From the 52 window statistics (mean, standard deviation, minimum and maximum of 13 signals):
- DC means: mean PV current, mean PV voltage, mean DC-link voltage (3 features). These stand for the operating point.
- DC side: all statistics of PV current, PV voltage and DC-link voltage (12).
- AC currents: all statistics of ia, ib, ic, Iabc and If (20).
- AC voltages: all statistics of va, vb, vc, Vabc and Vf (20).
- AC side: AC currents and AC voltages together (40).

## Tests and what would count against each statement
- **G1, formal test of the shortcut probe.** E2 as in the paper (windows before the estimated onset, time-blocked
  split, random forest, seed 0), against 200 refits with the training labels permuted. One-sided
  p = (1 + number of permuted scores at least as large) / 201, Holm over the two modes. Supported if both adjusted p are
  below 0.05. The shuffled-label control of 3 November (0.112 to 0.129) makes the outcome likely, and this is said here.
- **G2, the operating point as the cue.** E2 with the time-blocked split, random forest, one feature group at a time.
  (a) The operating point is enough to identify the run if the three DC means alone reach a mean macro-F1 of at least
  0.90 in a mode. (b) The draft says the runs are identified "most likely through" the operating point. That wording
  stays only if the 40 AC-side statistics alone score below 0.50 in both modes. If they reach 0.90 or more in a mode,
  the draft must say that the AC-side signals identify the runs as well.
  (c) Descriptive: the same five groups on the delta statistics from 3 s onward, to show which signals carry what is
  left after referencing.
- **G3, neighbouring cycles.** The draft attributes the 0.98 to 1.00 of the tree models under a random window split with
  onset labels (E3a) to neighbouring cycles of the same run falling on both sides of the split. E3a is repeated for
  LightGBM and the random forest, raw and delta features, with three splits: random windows as before, and whole
  contiguous blocks of 1 s and of 2 s within each run assigned to train or test (70/30 by blocks). The attribution is
  supported for a model and feature set if the mean score with 2 s blocks is at least 0.05 below the mean score with
  the random split. If it is not supported for most of the four pairs, the sentence is reworded to say only that
  windows of the same run are on both sides of the split.
- **Two counts, no test.** (1) For the eight runs with an estimated onset later than 8 s, F2L left out, the time of the
  sliding detector's first alarm after the estimate, measured from 7 s and from 8 s. (2) The number of fault runs in
  which 60% of the record length is earlier than 7 s, and earlier than 8 s, which replaces the words "a few" for the
  late segment of Raszka and Grycz.

## Known limits, stated in advance
- G1 permutes windows, which are correlated in time. Its p says the score is not a product of the model and the split
  alone. It does not measure variation between experiments.
- G2 shows which signals are enough to identify a run. It does not show which signals a model with all 52 features
  uses, and it does not show why the runs differ.
- G3 keeps data of every run on both sides of the split, so it separates "close in time" from "same run" and nothing
  more.
- Five seeds give an indication for G2 and G3.

## Deviations after freezing (dated, with reason)
None. A one-seed smoke run with five permutations was seen before the full run, and nothing was changed after it.
