# NeuroRepair Numeric Repair Pilot v1

An authored synthetic development benchmark comprising:

- 9 repair tasks across three defect categories.
- 2 no-defect controls.
- 1 unsupported-interpreter control.
- 36 visible numeric examples.
- 36 separate held-out numeric examples.

## Evaluation separation

Only inputs.json may be used to construct repair requests.

heldout_oracles.json is reserved for offline evaluation.
Neither held-out cases nor reference source code may be
included in a model prompt or repository analysis context.

The manifest records dataset fingerprints.

Run validate_dataset.py to confirm fixture consistency
using restricted AST-based numeric interpretation.

## Limitations

This is a synthetic development pilot, not an external
research benchmark or evidence of general repair accuracy.

Reference validation establishes consistency under the
supported interpreter and supplied cases only.

Do not tune repair methods on held-out results and then
report the same results as an unbiased final evaluation.

A future independently sourced test set is required
for research-scale generalization claims.
