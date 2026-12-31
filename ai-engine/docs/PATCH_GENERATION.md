# NeuroRepair Patch Generation

Development milestone: v0.6.0

Implemented functionality:
- Bug localization driven target selection
- Constrained single-function body replacement
- Structured model JSON responses
- Minimal unified diff generation
- Source SHA-256 fingerprinting
- AST validation outside target function body
- Python compilation checks without execution
- Proposed patch API

Verification:
- 316 automated tests passed
- Real local AI patch proposal passed
- Original source remained unchanged
- Generated sample patch: two changed lines

Endpoint:
POST /api/repository/propose-patch

Limitations:
- Python UTF-8 LF source only
- Single function body patches
- Static validation does not establish behavioral correctness
- Execution verification is a separate development milestone
