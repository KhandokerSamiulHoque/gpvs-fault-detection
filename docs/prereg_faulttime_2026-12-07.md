---
type: analysis-plan
title: "Paper B fault-time check, analysis plan"
description: Plan for repeating the parts of Paper B that lean on the estimated onsets, using the published fault time of 7 to 8 s. Frozen before the check ran.
status: stable
---
# Analysis plan for the fault-time check. Frozen on 2026-12-07, before this check ran.

Bakdi et al. write that the fault is introduced around the 7th to 8th second and that its exact time is not known.
Our estimated onsets fall inside 7 to 8 s in 2 of 12 runs and later in 9. Four statements in the draft rest on the
estimates. This plan tests them again with the published time.

Already seen when this was written: all main results, `onsets.csv`, the checks of 3 November and the stored detection
results. Not seen: any output of the script below. The main Paper B analysis is not preregistered and this plan does
not change that.

| Item | Value |
|---|---|
| Script | `paper_b/code/17_fault_time_check.py`, output in `paper_b/results_faulttime/` |
| Data | `paper_b/results/windows.csv`, `onsets.csv`, `t2_traces.json`. No raw data is read again |
| Primary metric | Macro-F1. For F3 the macro-F1 over the six classes present in both modes (normal, F1, F2, F5, F6, F7) |
| Models and settings | Those in `04_experiments.py` and `13_checks.py`, unchanged |
| Seeds | 0 to 4 |
| Alpha / correction | 0.05 / Holm over the 10 model-direction pairs, separately for each onset variant |
| Minimum meaningful effect | 0.05 macro-F1, as on 3 November |

## Window rule for F1 and F2
A window is kept if it ends at or before the smaller of 7.0 s and the estimated onset minus 0.5 s. The window end is
its centre plus 10 ms. The two fault-free runs are cut at 7.0 s as well, so every run covers the same span. Runs are
the fault-free run and the six runs with a locatable onset in each mode, as in E2.

## Hypotheses and what would falsify them
- **F1, the shortcut before 7 s.** The random forest on the 52 statistics still assigns these windows to their run,
  under the random 70/30 split and the time-blocked 70/30 split. Controls on the same splits are the same forest with
  shuffled training labels and a stratified dummy. Falsified in a mode if the time-blocked score is not at least 0.05
  above both controls in 4 of 5 seeds. The draft says 1.000. If the new mean differs at three decimals, the draft
  quotes the new value.
- **F2, referencing before 7 s.** On the same windows from 3 s onward, the forest with delta statistics still separates
  the runs under the time-blocked split. Falsified in a mode if the delta score is not at least 0.05 above the
  stratified dummy in 4 of 5 seeds. The drop from raw to delta is reported against the 0.05 minimum effect either way.
- **F3, raw versus delta under published onsets.** E3b is repeated twice, with every fault onset set to 7.0 s and then
  to 8.0 s. Baseline 3 s, guard 0.5 s on each side, F4 left out, five models, both directions. Test as in H3 of
  3 November: paired block bootstrap on the seed-0 test predictions, 1 s blocks, 5000 resamples, six-class macro-F1,
  Holm over the 10 pairs. The statement that delta beats raw for the tree ensembles is falsified for an onset variant
  if any of its four RF and LightGBM pairs has a Holm p of 0.05 or more, or a difference below zero.
- **F4, alarm times. Descriptive, no test.** For each fault run, the first time from 4 s onward that the stored
  sliding score is above its stored threshold, set beside 7 s, 8 s and the estimated onset. No model is refit.

## Known limits, stated in advance
- 7.0 s is the lower end of a range the source calls approximate. Windows before 7 s are fault-free only if that
  statement holds for every run.
- F3M ends at about 7 s, so it has no fault windows under either variant. This is already the case with the estimate.
- In F6 and F7 the visible change comes after 9 s. Labels at 7 or 8 s mark windows as faulty that show no change, so
  lower scores are expected there and say nothing about the fault.
- Five seeds give an indication, not a significance claim, for F1 and F2.
- Each class still comes from one experiment. The bootstrap covers variation between windows only.
- F3 uses seed 0 for the test, as H3 did.

## Deviations after freezing (dated, with reason)
- **2026-12-07, before the full run. A one-seed smoke test with 50 resamples had run and its output was seen.** F4 as
  frozen reports the first threshold crossing from 4 s onward. In 7 of 14 runs that crossing came before 5 s, so the
  measure says little about the fault. Added to F4, still descriptive and with no test: the share of windows above the
  threshold in three spans of each fault run, 4 to 7 s, 7 to 8 s, and 8 s to the estimated onset minus 0.5 s. The first
  crossing is still reported. F1, F2 and F3 are unchanged.
