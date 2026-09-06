# V10 Scripts

Current entry points:

- `train_v10.py`: run V10 offline SAC training.
- `eval_v10.py`: deterministic evaluation and diagnostics.
- `evaluate_pilot_v10.py`: factorized, seed-paired pilot comparison.
- `audit_ability_engagement_factorial_v10.py`: pretraining 3 x 3
  ability-engagement audit with matched four-second movement, gaze, patient
  support, and signed task-force windows.
- `aggregate_gaze_ablation_multiseed_v10.py`: aggregate matched gaze-ablation
  evaluations with the paired training seed as the independent unit.
- `scan_reward_landscape_v10.py`: factorized constant-residual reward audit.
- `audit_reward_decomposition_v10.py`: representative-action reward-component
  audit, including robot contribution and assistance matching.
- `audit_paired_v3_observation_physics_v10.py`: verify that paired V3
  multimodal/mechanical observations preserve identical physical transitions.
- `probe_policy_observation_response_v10.py`: controlled frozen-policy
  response sweeps for individual observation fields.
- `probe_policy_consistent_assistance_response_v10.py`: linked V4 sweeps that
  preserve the assistance-need/robot-support/gap identity.
- `evaluate_gaze_incremental_value_v10.py`: grouped, time-aligned test of
  whether gaze adds prediction value beyond current mechanical observations.
- `evaluate_gaze_force_incremental_value_v10.py`: grouped, time-aligned test
  of whether gaze adds prediction value for future measured interaction force
  beyond recent motion and force histories, with a shifted-gaze control.
- `evaluate_inertia_intervention_v10.py`: fixed-K/D inertia causal check.
- `calibrate_inertia_scale_v10.py`: inertia scale versus command-force budget.
- `evaluate_direction_response_v10.py`: controlled task-direction response.
- `select_checkpoint_v10.py`: protocol-based checkpoint report or selection.
- `check_parity_v10.py`: E2 train/deploy consistency check.

Scripts must import from `src/` inside this V10 directory.
Use the existing `C:\Users\123\.conda\envs\DL` Python environment for this
workspace.
