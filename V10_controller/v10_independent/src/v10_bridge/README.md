# V10 Bridge Module

Role:

- Guarantee train/deploy consistency for observations and actions.
- Reject malformed runtime inputs before policy inference.

Planned files:

- `observation_contract.py`: field order, normalization, clipping, dtype, and shape.
- `action_contract.py`: residual bounds and impedance mapping.
- `replay_vectors.py`: fixed vectors for parity tests.

Acceptance:

The same fixed observation must produce the same deterministic action in training and deployment wrappers.
