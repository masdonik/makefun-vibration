# Vibration trend classifier

`main.py` (Python 3.13, standard library only) reads each `/input/<id>.in` and writes `/output/<id>.out` with a `label` and an `onset_time`.

Steps: find the inactive floor; apply the insufficient-data rules (fewer than 15 active readings, under 14 days, a late departure of 2 to 5 readings); remove sensor glitches and restart transients; then fit one change to the baseline and choose between `no_change`, `spike_recovery`, `step_stable` and `sustained_rise`. Onset comes from the fitted change (middle of the gap for an abrupt step, the start of a ramp, the start of an elevation, the hinge of a rise).

License: MIT.
