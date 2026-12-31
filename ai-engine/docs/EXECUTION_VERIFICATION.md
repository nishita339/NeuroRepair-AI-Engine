# NeuroRepair Execution Verification

Development milestone: v0.7.0

## Features

- Docker-based Python test execution
- Baseline failure reproduction
- Patch execution on a temporary source snapshot
- Source hash and AST patch revalidation
- Test identity and count comparison
- Test modification rejection
- Execution timeout
- CPU, memory and process limits
- Non-root container execution
- Read-only source snapshot
- External network disabled
- Original repository remains unchanged

## Verification rule

A patch is marked execution-verified only when
the baseline reproduces a test failure and the
same identified test suite passes after repair.

## Limitations

This is a local prototype intended for trusted
Python repositories and standard-library unittest
test suites.

Docker isolation is not a guarantee of security
against hostile code.

In-process test results can be manipulated by
malicious code. Passing tests do not establish
complete semantic correctness.

No automatic patch application is performed.
Third-party dependencies and production multi-user
execution are not supported by this milestone.

## Commands

    python -m unittest discover -s tests -v
    python -m scripts.smoke_execution_verification
