# V10 Policy Module

Role:

- Train, load, export, and run the residual SAC policy.
- Preserve deterministic deployment behavior and model metadata.

Implemented files:

- `training.py`: training entry point.
- `inference.py`: deterministic policy wrapper.
- `model_metadata.py`: observation/action contract versions and config hash.
- `scenarios.py`: one-factor and full-factorial evaluation conditions.
- `paired_analysis.py`: complete-episode paired estimates and intervals.

Deployment rule:

Real-robot runtime should consume exported model metadata before accepting policy actions.
