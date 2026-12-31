# NeuroRepair Automated Repair Workflow

Development milestone: v0.8.0

## Endpoint

POST /api/repository/repair

## Workflow

1. Receive a structured bug report.
2. Analyze the configured Python repository.
3. Identify a likely faulty function.
4. Generate a constrained AI patch.
5. Validate source hashes and AST constraints.
6. Execute baseline tests in Docker.
7. Execute the same tests on a patched snapshot.
8. Return patch and verification evidence.

## Safety

- Local development token required.
- Execution is disabled by default.
- Explicit verification request required.
- Operator-configured repository only.
- No arbitrary client-provided execution commands.
- Process-local repair concurrency limit.
- Original repository is not modified.
- No automatic application of generated patches.

## Limitations

Local trusted-repository prototype only.
Python and standard-library unittest supported.
Passing existing tests does not prove semantic correctness.
Production authentication, multi-user isolation, hardened
execution infrastructure and broad research benchmarking
are future work.

## Verification commands

    python -m unittest discover -s tests -v
    python -m scripts.smoke_repair_http
