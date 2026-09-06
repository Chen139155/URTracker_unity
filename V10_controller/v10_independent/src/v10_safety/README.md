# V10 Safety Module

Role:

- Apply independent safety processing after policy inference and before robot command application.
- Keep abnormal-force handling separate from learned policy optimization.

Planned files:

- `safety_layer.py`: clipping, rate limits, protective hold, and recovery.
- `log_schema.py`: safety-state and trigger logging.
- `state_machine.py`: normal, clipped, protect_hold, recover, model_disabled, manual_stop.

Acceptance:

Safety behavior must work when the policy model is unavailable, disabled, or producing out-of-bound actions.
