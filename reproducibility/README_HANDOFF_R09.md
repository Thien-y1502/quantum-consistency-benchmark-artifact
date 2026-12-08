# HANDOFF — Paper "Physical-consistency evaluation of neural surrogates for open quantum dynamics" (programme paper P6, benchmark / evaluation protocol)

Prepared 2026-10-26 for the writing agent. Every statement below is backed by a file in this package; paths are
relative to this package. Read sections 0-6 before choosing claims; section 8 lists what may and may not be claimed.
House writing rules: AGENTS.md (included). Target venue type: datasets-and-benchmarks track or Scientific-Data-type
journal (evaluation contribution, not a new model).

FINAL NUMBERS = results3000/p6_results.json (Paper 2 artefacts are the final equal-budget 3000-step models).
results/p6_results.json = identical benchmark on the superseded 800-step Paper 2 models; use only as a sensitivity
check (sections 5.6).

---------------------------------------------------------------------------------------------------------------
## 0. One-paragraph summary
Neural surrogates of open quantum dynamics are almost always scored by trajectory error or fidelity on one initial
state. This paper evaluates frozen surrogates from four source studies (programme papers P1-P4; no retraining) under
one consistency-aware protocol that adds complete positivity (Choi negativity), linearity in the initial state
(linearity defect), local-gauge equivariance error, invalid-state fraction and a trivial-predictor control
(transient skill against persistence and the exact steady state). Two metric-validity propositions turn binary
flags into certified lower bounds: the linearity defect lower-bounds the distance of a surrogate to every linear
(physical) dynamics (M1), and Choi negativity lower-bounds the distance to every CP map (M2); both bounds hold on
all real model outputs (0 / 77,184 and 0 / 19,296 checks). Findings: (RQ1) consistency-aware ranking changes the
top-ranked model in 1 of 6 tasks and strongly reorders a second (Kendall tau 0.21 and 0.33), with no change in the
4 tasks where all models are valid; (RQ2) consistency metrics measured on the standard protocol predict failure
under shifted protocols (linearity defect vs unseen-initial-state excess error, Spearman 0.97; equivariance error
vs gauge-shift degradation 0.91; invalid fraction vs control exploitation gap 0.88), but invalid fraction does not
predict out-of-distribution coupling error; (RQ3) the exact steady-state predictor matches the best learned model
on fidelity-type scores (late-time fidelity 0.9996; extrapolation error 0.0277 vs 0.0270 on an XXZ ring) while its
transient skill is 0, so fidelity-only evaluation cannot separate dynamical learning from relaxation.

---------------------------------------------------------------------------------------------------------------
## 1. Problem, gap, positioning (notes/01_direction_novelty_theory.md, notes/02_theory_metrics_novelty.md;
ledgers/novelty_ledger.json, literature_ledger.json)
Gap (typed): evaluation blind spot. No benchmark for neural surrogates of open quantum dynamics measures complete
positivity, linearity in the initial state, gauge/symmetry equivariance, trivial-predictor controls and protocol
shifts under one protocol. Closest works (verify metadata before citing):
* Ahmed, "When does dissipation help neural surrogates learn open quantum dynamics?", arXiv 2606.23894 (2026; abstract
  read): benchmark-style study on XYZ chains with static/trivial baselines; fidelity-type scores; source of the
  "steady-state trivialisation" concern that RQ3 operationalises.
* Sentz et al., "Learning thermodynamic master equations for open quantum systems", Quantum (2026), arXiv 2506.01882
  (full text read): PSD and trace checks, CP not tested separately.
* QDataSet, Perrier, Youssry, Ferrie, Sci. Data 9, 582 (2022): 52 one/two-qubit datasets; no consistency metrics.
* QD3SET-1, Ullah, Dral et al., Front. Phys. (2023): HEOM data; no consistency metrics; one initial state.
* MLQD / su(n) trace-exact learning (Ullah & Dral; arXiv 2502.15141): trace only.
* Adjacent fields: PDEBench (Takamoto et al., NeurIPS D&B 2022) with conserved-quantity metrics; REALM (arXiv
  2512.18595): nominal accuracy vs physical trustworthiness gap.
Novelty decision: SURVIVES_DOCUMENTED_SEARCH_BOUNDARY (2 rounds). The individual metrics are not new (min eigenvalue,
Choi positivity, equivariance error are standard); the contribution is (i) the unified protocol over four task
families, (ii) the certified-bound reading of M1/M2, (iii) the empirical tests RQ1-RQ3 showing when the metrics
change conclusions and when they do not.

---------------------------------------------------------------------------------------------------------------
## 2. Tasks and frozen artefacts (no retraining; splits inherited from the source papers)
| task | source | system / data | models (seeds) | standard protocol | shifted protocol | independent unit |
|---|---|---|---|---|---|---|
| T1-spin | P1 (merged into P1+P3 package) | dissipative XXZ ring, exact Lindblad, E1 | 12 learned (QIN family, MPNN, MPNN-proj, NODE-MPNN, GRU-MPNN, Transformer, LocalKraus) x 5 seeds + MeanField, Persistence | test trajectories | extrapolation horizon | test trajectory |
| T1-device | P1 | IBM Lagos noise-model circuits, E2 | same family | test circuits | extrapolation | test circuit |
| T2a | P2 (final 3000-step) | spin-boson HEOM, D2 multi-initial-state, R2 models | CPTP-ME, GRU-AR, Banchi-RNN, AIQD-su(2) x 3 | 4 tomographic inputs | 2 unseen initial states | parameter set |
| T2b | P2 (final 3000-step) | QD3SET-1 test, R1 models | CPTP-ME, Markov, Semi-Markov, Embedding, Free-linear, GRU-AR, Banchi-RNN, AIQD-su(2) x 3 | ID test | OOD coupling lambda in {0.9,1.0} | parameter set |
| T3 | P3 | gauge-covariant open spin rings with local frames | GQIN, GQIN-noT, QIN-noneq, CanonGNN, MPNN x 3, MeanField | canonical frames | random local gauges ("testg") | system |
| T4 | P4 | controlled spin-boson (robust X gate) | CPTP-ME and GRU control surrogates x 3 | surrogate test error | exploitation gap G = |F_hat - F_HEOM| of pulses optimised through the surrogate | (model, seed) |
Artefact paths are read by code/p6bench.py from the source-paper folders (P6_ROOT env var; P6_P2RUN selects the
Paper 2 run). The Colab bundles parts/p6_*.zip (full package only) contain exactly these frozen artefacts.

---------------------------------------------------------------------------------------------------------------
## 3. Protocol and metrics (code/p6bench.py; ledgers/metric_registry.json; ledgers/experiment_contract.json)
* Trajectory error: mean trace distance per independent unit (seed-averaged).
* Consistency penalty per model (task-specific, defined before evaluation): T2a invalid fraction + 0.5 x max
  linearity defect; T2b invalid fraction + 0.5 x linearity defect (measured on D2) + Choi negativity; T3 invalid
  fraction + max equivariance error; T1 invalid fraction (+ extrapolation-specific checks in the code).
* Composite score = trajectory error + w x penalty, w in {0.5, 1, 2} (sensitivity grid, not tuned).
* RQ1 ranking change: Kendall tau between the trajectory-error ranking and the composite ranking; bootstrap over
  test units (2000 resamples); top-1 change indicator.
* RQ2: Spearman correlation over (model, seed) units between a standard-protocol consistency metric and the
  shifted-protocol excess error; bootstrap CI (4000 resamples over units).
* RQ3 transient skill S = 1 - E_model / E_ref on the transient window (t <= 10 for spin-boson), E_ref = min(error
  of persistence, error of the exact steady-state predictor) per unit; S <= 0 flags steady-state trivialisation.
  Also fidelity over all t and late t (t > 15).
* RQ4 bounds: M1 checked on {rho4, rho5, 0.3 rho4 + 0.7 rho5} of D2 for every T2a model/seed/set/time (77,184 checks);
  M2 checked on the Free-linear maps vs exact HEOM maps (19,296 checks).
* Contract rules (ledgers/experiment_contract.json): no retraining; all tasks reported incl. no-change tasks; the
  Paper 1 task included only after the frozen P1 run (done).

---------------------------------------------------------------------------------------------------------------
## 4. Theory (notes/02_theory_metrics_novelty.md section 2; code/redteam_metrics.py, redteam_metrics.json)
D = trace distance; mix = p rho1 + (1-p) rho2; delta(f) = D(f(mix), p f(rho1) + (1-p) f(rho2)).
M1 (tight): for every linear map L, max_{x in {rho1, rho2, mix}} D(f(x), L(x)) >= delta(f)/2. Hence any exact reduced
dynamics with a factorised initial state differs from f by at least delta/2 on one of three inputs. Proof by
triangle inequality + convexity of the trace norm; tightness by explicit construction.
M2 (tight): for linear Lambda with Choi matrix J = J_+ - J_- (reconstructed exactly from 4 tomographic images), every
CP map with Choi P >= 0 satisfies ||J - P||_1 >= ||J_-||_1, with equality at P = J_+. Choi negativity is therefore a
certified distance to the set of physical processes, not only a binary flag.
M3: Monte Carlo equivariance error over Haar-random local gauges is unbiased with Hoeffding concentration
(640 samples -> 95% half-width <= 0.054).
M4: transient skill (definition).
Red-team (redteam_metrics.json): M1 0 / 20,000 violations (min worst/bound ratio 1.50), M2 0 / 20,000 (tightness gap
9e-16), M3 miss rate 0. These are measurement-validity statements, not method novelty; credit standard
trace-norm facts.

---------------------------------------------------------------------------------------------------------------
## 5. Results — FINAL (results3000/p6_results.json)
### 5.1 RQ1 ranking change
| task | Kendall tau (w = 0.5 / 1 / 2) | top-1 changed | best by trajectory error -> by composite |
|---|---|---|---|
| T2b (P2 single-state) | 0.21 / 0.21 / 0.21 (CI 0.21-0.29) | yes | Free-linear -> CPTP-ME |
| T3 (gauge rings) | 0.33 / 0.33 / 0.33 | no | GQIN -> GQIN |
| T2a (P2 multi-state) | 1.0 | no | CPTP-ME |
| T1-spin | 1.0 / 1.0 / 0.97 (CI >= 0.94) | no | Transformer |
| T1-device | 1.0 (CI >= 0.93) | no | NODE-MPNN |
| T4 (control) | (2 models; covered by RQ2) | - | - |
Reading: the protocol changes conclusions only where some competitive models are invalid or non-equivariant; where
all models are valid (T1, T2a) rankings are unchanged. Report both.
### 5.2 RQ2 metric predicts shifted-protocol failure (Spearman, 95% bootstrap CI, n units)
| standard-protocol metric | shifted failure | rho | CI | n |
|---|---|---|---|---|
| linearity defect (T2a) | unseen-initial-state excess error | 0.97 | 0.78-1.00 | 12 |
| max equivariance error (T3) | gauge-shift degradation | 0.91 | 0.63-0.99 | 16 |
| invalid fraction (T4) | control exploitation gap | 0.88 | 0.49-1.00 | 6 |
| invalid fraction (T2b) | OOD coupling excess error | -0.51 | -0.84 to 0.003 | 24 |
Caveats that must appear in the paper: correlations are across (model, seed) units and largely between model
classes (T2a: 4 models x 3 seeds; T4: 2 models x 3 seeds); in T4 the surrogate test error also correlates with the
gap (0.89, CI 0-1.0), so invalid fraction is not shown to add information beyond accuracy there. The T2b null /
negative association is a material negative result (invalid-state models did not degrade more under OOD coupling).
T4 units: CPTP-ME test error 0.0068-0.0101, invalid 0, gap 0.008-0.013; GRU test error 0.036-0.038, invalid 6.3%,
gap 0.086-0.108 (predicted fidelities above 1 in P4).
### 5.3 RQ3 trivial predictors
Spin-boson (QD3SET-1 test, transient window t <= 10): exact steady state fidelity_all 0.968, late 0.9996, transient
skill 0; persistence skill -4.39; CPTP-ME 0.975, GRU-AR 0.961, Markov 0.899 (3000-step models).
XXZ ring (T1-spin, extrapolation window): exact steady state error 0.0277 vs best learned (Transformer) 0.0270, MPNN
0.0273, QIN 0.0421; transient skill: steady state 0, learned 0.08 (LocalKraus) to 0.65 (MPNN), QIN 0.46.
Device circuits (T1-device): steady state extrapolation error 0.0717 vs learned 0.055-0.101 (QIN 0.067); transient
skill learned 0.62-0.95. Mean field (T1-spin): fidelity 0.885, skill -1.40.
### 5.4 RQ4 metric-validity bounds on real outputs
M1: 0 / 77,184 violations, median worst-case / bound ratio 8.4 (valid but loose). M2: 0 / 19,296, maximum Choi
negativity 0.20 (Free-linear).
### 5.5 What the metrics add (interpretation allowed with the numbers above)
Consistency metrics matter for decisions that leave the training protocol: applying a surrogate to new initial
states, to transformed frames, or inside an optimiser. They do not predict OOD-parameter error and do not change
rankings among valid models.
### 5.6 Sensitivity: 800-step Paper 2 models (results/p6_results.json)
Same conclusions; T2b tau 0.43-0.50 (top-1 changed), linearity-defect rho 0.95 (0.76-1.00), invalid vs OOD -0.20
(-0.60 to 0.29), spin-boson transient skill 0.81-0.89, M2 max negativity 0.17, M1 ratio 12.6. All other tasks identical.

---------------------------------------------------------------------------------------------------------------
## 6. History (ledgers; PROGRAM_STATUS.md)
Contract frozen 2026-10-25 before any P6 evaluation; first evaluation on Colab with the 800-step P2 artefacts;
2026-10-26 re-run with the final 3000-step P2 artefacts after P2 iteration IT4 (only T2a/T2b/T2_rq3 inputs changed;
code change: P6_P2RUN env var, CPU execution in the VM). No metric weights or penalty definitions were changed.

---------------------------------------------------------------------------------------------------------------
## 7. Figures and tables suggested
Figure 1: protocol schematic (source artefact -> standard protocol metrics + consistency metrics -> composite
ranking; shifted protocols as separate arms; trivial predictors as controls). Table: task suite (section 2).
Bump chart or paired rank plot for T2b and T3 (trajectory vs composite ranking). Scatter plots with CI for the four
RQ2 associations (including the null T2b). Bar chart of transient skill vs fidelity for RQ3 (shows the steady-state
predictor's high fidelity and zero skill). Small table for M1/M2 bound checks.

---------------------------------------------------------------------------------------------------------------
## 8. Claims (ledgers/claim_ledger.json is authoritative; validator PASS)
C1 PARTIALLY_SUPPORTED: ranking change in 1/6 tasks (top-1) + reorder in a 2nd; no change in 4.
C2 SUPPORTED: three positive associations + one null/negative (must be reported together).
C3 SUPPORTED: fidelity-only cannot separate dynamical learning from steady-state relaxation.
C4 SUPPORTED: M1/M2 bounds hold on all real outputs; loose (ratio 8.4).
Prohibited: "consistency metrics always change rankings"; "metrics predict all failures"; "fidelity is useless";
"bounds are tight in practice"; "comprehensive benchmark" (4 source studies, all by the same programme: state as a
limitation); causal language for the RQ2 correlations; "first benchmark" beyond the documented search boundary.
Limitations to state: models and tasks come from the same research programme (external baselines are
re-implementations of Ullah-Dral, Banchi, MPNN/Transformer families); small n for cross-model correlations
(6-24 units, few model classes); qubit / small spin systems only; simulated data (HEOM, Lindblad, IBM noise model),
no hardware runs; composite weights are a sensitivity grid, not a validated utility.
Release state: CONDITIONALLY_READY for writing (evaluation contribution; strength rests on RQ2 + RQ3 + M1/M2).

---------------------------------------------------------------------------------------------------------------
## 9. Reproduce (Colab)
Upload parts/p6_a..e.zip (frozen artefacts of P1-P4) and parts/p6_f.zip + p6_g.zip (final P2 3000-step run: models,
trajectory errors, eval rows; plus the current p6bench.py) to /content/p6 and run code/run_colab_p6_3000.sh (sets
P6_P2RUN to the 3000-step run and CUDA_VISIBLE_DEVICES= so that the evaluation runs on CPU inside the VM).
code/run_colab_p6.sh is the original 800-step invocation.
Red-team: python code/redteam_metrics.py. Results: results3000/p6_results.json, results3000/p6r.log.

---------------------------------------------------------------------------------------------------------------
## 10. Package index
README_HANDOFF.md | AGENTS.md | PROGRAM_STATUS.md | programme/
code/ (p6bench.py, redteam_metrics.py/.json, run_colab_p6.sh, run_colab_p6_3000.sh)
ledgers/ (experiment contract, claim ledger + make_claims.py, assumption, novelty, literature, metric registry,
formula-code map, data audit)
notes/ (01 direction/novelty/theory, 02 round-2 novelty + metric-validity proofs + reviewer attacks)
results3000/ (FINAL p6_results.json, run log) | results/ (800-step sensitivity)
parts/ (full package only: frozen artefacts used on Colab; p6_f/g = final P2 run)
