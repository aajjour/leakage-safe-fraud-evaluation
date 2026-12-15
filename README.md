# Temporal Fraud Evaluation — Reproducibility Materials

## Current release: R2 (v2.0.0)

Companion to **A Reproducible Computational Framework for Auditing Temporal Evaluation, Calibration, and Decision Support in Credit Card Fraud Detection**.

Authors: Ali Al Mazari; Ahmed Bani-Mustafa; Mohammad Hayel Al-Refai; Hassan Al Sukhni.

The complete, verified R2 supplementary archive is [`supplementary_material/R2/Supplementary_Material_S1_R2.zip`](supplementary_material/R2/Supplementary_Material_S1_R2.zip). It contains corrected Sparkov point-in-time results, IEEE-CIS fixed-specification re-execution and capacity results, entity and label-age diagnostics, calibration comparisons, source code, verification scripts and the unchanged original evidence archive.

SHA-256: `9f0cfe6de46a3459ceb84f5b07e38397ee0789708cfad80774ab618125805071`.

Extract the R2 ZIP, read its README and `docs/EVIDENCE_STATUS.md` and `docs/METHOD_TO_OUTPUT_MAP.md`, and verify its internal `SHA256_MANIFEST.txt` before use. The verification scripts operate on aggregate evidence without refitting models. Third-party raw transactions, transaction-level predictions and reviewer reports are not distributed. Prospective label admissibility is not established for the empirical benchmarks; historical re-execution limitations are documented.

The enclosed manuscript source is an archival pre-deposit snapshot; the final submitted manuscript will cite the actual R2 archival DOI after it is assigned.

## Historical releases

The existing root `code/`, `results/`, `tables/`, `docs/`, `environment/`, `execution_logs/` and historical supplementary directories retain the R1 evidence. They are not substitutes for the R2 archive. Earlier releases [v1.0.0](https://github.com/aajjour/leakage-safe-fraud-evaluation/releases/tag/v1.0.0) and [v1.0.1](https://github.com/aajjour/leakage-safe-fraud-evaluation/releases/tag/v1.0.1) remain unchanged. Original archival DOI: [10.5281/zenodo.22311831](https://doi.org/10.5281/zenodo.22311831) (R1 only).

## Citation and integrity

Cite the version-specific R2 DOI when available from Zenodo, or the fixed [v2.0.0 GitHub release](https://github.com/aajjour/leakage-safe-fraud-evaluation/releases/tag/v2.0.0). Do not cite the R1 DOI as the R2 archive. The root SHA-256 manifest covers tracked repository files other than the manifest itself.
