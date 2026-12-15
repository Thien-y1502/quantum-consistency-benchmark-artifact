# Beyond Trajectory Accuracy: Consistency-Aware Evaluation of Learned Quantum Dynamics Surrogates

**Public Reproducibility Code, Benchmark Data, and Publication Figure Artifact (`v1.0.0`)**

Reproducibility code, benchmark data, and vector figures for consistency-aware evaluation of learned quantum dynamics surrogates.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

To train and audit a lightweight CPU-only `scikit-learn` quantum-channel trajectory surrogate (`Unconstrained-MLP`, `Free-Linear-Ridge`, and `Covariant-CPTP-Ridge` with Stiefel-QR CPTP projection) across all five physical-consistency axes (trajectory discrepancy, state admissibility, mixture linearity + Theorem M1, tomographic Choi positivity + Theorem M2, and $SO(3)$ local-frame covariance) and verify all archived benchmark statistics without installing PyTorch:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

Verified summary JSON and diagnostic figures are written to `outputs_cpu/`. The original PyTorch benchmark script (`reproducibility/p6bench_R09.py`) and archived data remain intact for provenance.

## Repository Structure

- `experiments/` — Executable simulation, statistical analysis, and verification scripts along with exact CSV/JSON result tables.
- `reproducibility/` — Archived baseline verification scripts and preserved benchmark data records (when applicable).
- `figures_studio/` — Standalone LaTeX/TikZ (`.tikz.tex`) and Python/Matplotlib (`script.py`, `q1_figure_kit.py`) figure generators with traceable `plot_data.csv`, `provenance.json`, PDF, SVG, and 600 DPI PNG outputs.
- `requirements.txt` — Python dependencies required to execute reproducibility and plotting scripts.
- `SHA256SUMS.txt` — Cryptographic integrity manifest for all archived files.
- `CITATION.cff` & `.zenodo.json` — Structured citation and Zenodo archival metadata.

## License & Scope

Released under the [MIT License](LICENSE). This repository contains strictly the standalone academic code, benchmark data, and figure-generation pipelines required to reproduce the published manuscript results.
