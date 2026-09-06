# V10 Assist-as-Needed Controller Code

This repository contains the executable V10 controller implementation and its
automated tests. It intentionally excludes manuscripts, paper figures, human
participant records, generated reports, trained checkpoints, and local tool
state.

The code is organized as follows:

- `v10_independent/src`: simulation environment, patient and gaze models,
  policies, bridges, and controller contracts.
- `v10_independent/scripts`: training, evaluation, calibration, diagnostics,
  and reproducibility utilities.
- `v10_independent/tests`: unit and integration tests for the V10 code paths.
- `v10_independent/configs`: versioned runtime and training configuration.
- `run_*.cmd`: Windows entry points for the current real-robot workflow.

The Unity and robot-side integration is versioned separately in the
`URTracker_unity` repository. Its matching V10 runtime branch is
`codex/v10-runtime-sync-20260906`.
