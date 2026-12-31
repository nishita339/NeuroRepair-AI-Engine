# NeuroRepair Numeric Benchmark V2

Fresh synthetic benchmark for restricted numeric Python repair.

- 24 defective function repair tasks.
- 3 no-defect controls.
- 3 unsupported-scope controls.
- 120 visible and 120 disjoint held-out examples.

Generation may access inputs.json only.
The heldout_oracles.json file is reserved for offline scoring.
Reference patches and expected results must not enter model prompts.

The dataset manifest freezes the experimental inputs and oracles.
Do not modify them after generation begins.

This is a synthetic evaluation, not a real-world legacy
repository benchmark or proof of general patch correctness.

Behavioral checks use restricted numeric AST interpretation,
not arbitrary Python execution or Docker verification.
