# NeuroRepair: Independent Real-World Evaluation

## Research objective

Investigate bounded neuro-symbolic bug localization and
restricted numeric patch verification using local,
resource-efficient language models.

## Experimental design

- Dataset: BugsInPy
- Dataset revision: 11c5f1eea954a42132cfd06bf257766a7963e0fd
- Development: 20 bugs from five projects
- Independent holdout: 30 bugs from five different projects
- Strategies: 11
- Total real-world strategy evaluations: 550
- Local model: qwen2.5:7b-instruct-q4_K_M
- GPU: NVIDIA RTX 4060 8 GB
- Regression tests: 797 passed

All eligible tasks, including analysis failures, are retained
in the accuracy denominators.

## Independent holdout results

| Strategy | File Top-1 | File Top-5 | File MRR@10 | Function MRR@10 |
|---|---:|---:|---:|---:|
| Lexical | 70.00% | 96.67% | 0.8115 | N/A |
| Original NeuroRepair | 16.67% | 20.00% | 0.1778 | 0.0000 |
| Robust NeuroRepair | 50.00% | 76.67% | 0.6111 | 0.0111 |
| Hybrid RRF | 70.00% | 96.67% | 0.8278 | N/A |
| Hierarchical Robust | 50.00% | 76.67% | 0.6111 | 0.0764 |
| Hierarchical Hybrid | 70.00% | 96.67% | 0.8278 | 0.0764 |
| Test-Guided Lexical | 73.33% | 96.67% | 0.8444 | N/A |
| Test-Guided Robust | 66.67% | 73.33% | 0.6889 | 0.1040 |
| Test-Guided Hybrid | 73.33% | 93.33% | 0.8389 | 0.1023 |
| LLM File Reranking | 60.00% | 93.33% | 0.7400 | N/A |
| LLM Function Reranking | 73.33% | 93.33% | 0.8389 | 0.0995 |

## Statistical analysis

Task-level paired bootstrap with 100,000 resamples,
95% percentile confidence intervals, and seed 20270102.

| File MRR@10 comparison | Difference | 95% confidence interval |
|---|---:|---|
| Original to robust | +0.4333 | [0.2778, 0.5889] |
| Original to hybrid | +0.6611 | [0.4944, 0.8111] |
| Lexical to hybrid | +0.0274 | [-0.0844, 0.1419] |
| Test-guided lexical to hybrid | -0.0056 | [-0.0167, 0.0000] |
| Hybrid to LLM file reranking | -0.0989 | [-0.2189, 0.0167] |

Exact paired McNemar analysis of file Top-1 results:

- Original versus proposed hybrid: 18 gains, one loss,
  unadjusted p = 0.0000763.
- Lexical versus proposed hybrid: four gains, three losses,
  unadjusted p = 1.0.

Task-level intervals do not account fully for project-level
dependence. The small number of projects limits generalization.

## Robustness

Original symbolic localization completed seven of 30 tasks.
Robust symbolic localization completed 24 of 30.

The hybrid pipeline preserves available lexical rankings
when symbolic admission fails. Its completion rate therefore
does not represent full symbolic analysis coverage.

## LLM evaluation

- Development model requests: 37
- Holdout model requests: 48
- Holdout input tokens: 28,820
- Holdout output tokens: 1,152
- Combined holdout request wall time: 48.61 seconds

The evidence does not establish a consistent benefit from
LLM reranking. It remains experimental.

## Limitations

- Function localization accuracy remains limited.
- Six Ansible tasks exceeded frozen symbolic resource limits.
- Test-guided lexical retrieval achieved the best file MRR@10.
- The benchmark is limited to selected Python projects.
- Developer-patch locations are proxy ground-truth labels,
  not proof of the underlying root cause.
- Real-world localization is not real-world repair validation.
- No arbitrary third-party source execution was performed.
- Model pretraining contamination has not been ruled out.

## Reproducibility artifacts

This directory provides the frozen protocol, selection
metadata, input fingerprints, holdout harness and evaluation
summaries, together with sanitized per-task results.

The preparation scripts preserve the original experiment's
local directory conventions. They require a separately
prepared BugsInPy dataset and isolated oracle metadata.

Third-party source snapshots, fixed commit content, raw
oracle labels, and local Git caches are not distributed in
this package. Full fresh-machine reproduction of the
real-world experiment has not yet been validated.

## Conclusion

The proposed framework substantially improves the original
NeuroRepair implementation on the selected benchmark.
However, superiority over strong lexical retrieval has not
been established. The findings motivate static-first
localization, bounded symbolic reasoning and optional neural
reranking.
