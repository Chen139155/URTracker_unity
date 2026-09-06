# V10 Environment Module

Role:

- Generate simulated human-robot interaction consequences for offline SAC training.
- Keep simulation changes independent from V9.

Implemented files:

- `env.py`: Gym-compatible environment.
- `dynamics.py`: shoulder-elbow or endpoint dynamics wrapper.
- `behavior.py`: deterministic patient participation trees for scenario coverage.
- `patient.py`: ability-bounded active/passive patient mechanics.
- `gaze_generator.py`: gaze-target deviation generator or replay adapter.
- `reward.py`: reward decomposition.
- `kinematics.py`: measured adjacent-step velocity and acceleration.

The active patient has no independent latent attention or engagement process.
Ability limits torque; a declared behavior-tree state controls voluntary motor
recruitment; measured gaze is generated and graded independently before its
visual-motor response is applied.

The K/D/M branch uses the latest valid outer-loop endpoint-acceleration
estimate. The estimate used by the current command and the new estimate
produced for the next command are logged separately.

First implementation rule:

Copy reference logic into V10 only when needed, then edit the V10 copy. Do not edit V9 files.
