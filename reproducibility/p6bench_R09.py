"""Paper 6: consistency-aware evaluation of frozen surrogates from Papers 1-4 (contract QIN-P6-v1, no retraining).

Tasks: T2a Paper 2 R2 (D2 test, multi-state), T2b Paper 2 R1 (QD3SET-1 test / OOD lambda), T3 Paper 3 (rings, gauges),
T4 Paper 4 (control surrogates), T1 Paper 1 (rings / IBM-noise circuits; added when its frozen run exists).
RQ1 ranking change (Kendall tau, top-1 changes, bootstrap over test units, weights w in {0.5, 1, 2});
RQ2 consistency metric vs shifted-protocol failure (Spearman over (model, seed), bootstrap);
RQ3 trivial predictors (persistence, exact steady state) under fidelity-only vs transient-skill scoring;
RQ4 metric-validity bounds M1 (linearity defect) and M2 (Choi negativity) on real model outputs.
Usage: python p6bench.py --out OUT
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

ROOT = os.environ.get("P6_ROOT", "F:/Quantum_Claude")
P2 = ROOT + "/paper2_nm"
if HAS_TORCH and os.path.isdir(P2 + "/code"):
    sys.path.insert(0, P2 + "/code")
    import p2nm  # noqa: E402
else:
    p2nm = None

W_GRID = (0.5, 1.0, 2.0)
RNG = np.random.default_rng(0)


# --------------------------------------------------------------------------- generic statistics
def kendall(a, b):
    return stats.kendalltau(a, b).statistic


def ranking_change(td_units, penalties, w):
    """td_units: {model: per-unit errors (aligned)}, penalties: {model: scalar}. Returns tau, top1 change, bootstrap CI."""
    models = list(td_units)
    U = np.array([td_units[m] for m in models])  # [M, units]
    pen = np.array([penalties[m] for m in models])

    def one(idx):
        td = U[:, idx].mean(1)
        return kendall(td, td + w * pen), int(np.argmin(td) != np.argmin(td + w * pen))

    tau, top = one(np.arange(U.shape[1]))
    bs = [one(RNG.integers(0, U.shape[1], U.shape[1]))[0] for _ in range(2000)]
    return dict(w=w, kendall_tau=tau, tau_ci_lo=float(np.nanpercentile(bs, 2.5)), tau_ci_hi=float(np.nanpercentile(bs, 97.5)),
                top1_changed=top, best_by_td=models[int(np.argmin(U.mean(1)))], best_by_composite=models[int(np.argmin(U.mean(1) + w * pen))])


def spearman_ci(x, y, n=4000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho = stats.spearmanr(x, y).statistic
    bs = []
    for _ in range(n):
        i = RNG.integers(0, len(x), len(x))
        if np.unique(x[i]).size > 1 and np.unique(y[i]).size > 1:
            bs.append(stats.spearmanr(x[i], y[i]).statistic)
    return float(rho), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(x)


def fidelity(a, b):
    """qubit state fidelity for [..., 2, 2] arrays (clipped to valid states for invalid predictions)."""
    det = lambda r: np.clip(np.real(r[..., 0, 0] * r[..., 1, 1] - r[..., 0, 1] * r[..., 1, 0]), 0, None)
    return np.clip(np.real(np.einsum("...ab,...ba->...", a, b)) + 2 * np.sqrt(det(a) * det(b)), 0, 1)


# --------------------------------------------------------------------------- Paper 2 tasks
def paper2(out):
    run = os.environ.get("P6_P2RUN", P2 + "/results2/run")
    ev = pd.read_csv(run + "/eval_rows.csv")
    TE = dict(np.load(run + "/traj_errors.npz"))
    D = p2nm.load_data(P2 + "/data/raw_qd3set/SB.zip", P2 + "/ledgers/splits.json", P2 + "/results2/D2/D2.npz")
    res = {}
    # ---- T2a: R2 models on D2 test; standard = tomographic inputs, shifted = unseen inputs
    r2 = ev[(ev.regime == "R2") & (ev.split == "d2_test")]
    models = sorted(r2.model.unique())
    td_units = {m: np.mean([TE[f"R2|{m}|{s}|d2_test"][:, :4, 1:].mean((1, 2)) for s in (0, 1, 2)], 0) for m in models}
    pen = {m: float(r2[r2.model == m].invalid_frac.mean() + r2[r2.model == m].linearity_defect_max.mean() / 2) for m in models}
    res["T2a_ranking"] = [ranking_change(td_units, pen, w) for w in W_GRID]
    x = r2.linearity_defect_max.values
    y = (r2.td_unseen - r2.td_tomo).values
    res["T2a_rq2_lindefect_vs_unseen_excess"] = spearman_ci(x, y)
    # RQ4 M1 on real outputs: max_i D(f(x_i), truth(x_i)) >= delta/2 over {rho4, rho5, mix}
    d = D["d2_test"]
    viol, checks, ratios = 0, 0, []
    with torch.no_grad():
        for m in models:
            for s in (0, 1, 2):
                net, _ = p2nm.load_model(run, m, "R2", s)
                r0 = d["rho0"]
                mix = 0.3 * r0[:, 4] + 0.7 * r0[:, 5]
                pr = net.rollout(d["theta"], torch.cat([r0[:, 4:6], mix[:, None]], 1), p2nm.T_ALL)  # [M, 3, T, 2, 2]
                truth = torch.cat([d["rho"][:, 4:6], (0.3 * d["rho"][:, 4] + 0.7 * d["rho"][:, 5])[:, None]], 1)
                delta = p2nm.tdist(pr[:, 2], 0.3 * pr[:, 0] + 0.7 * pr[:, 1])  # [M, T]
                worst = p2nm.tdist(pr, truth).amax(1)  # [M, T]
                ok = worst >= delta / 2 - 1e-6
                viol += int((~ok).sum())
                checks += ok.numel()
                sel = delta > 1e-3
                if sel.any():
                    ratios.append(float((worst[sel] / (delta[sel] / 2)).median()))
    res["T2a_rq4_M1"] = dict(violations=viol, checks=checks, median_worst_over_bound=float(np.median(ratios)) if ratios else None)
    # ---- RQ4 M2: Free-linear maps vs exact CP maps: ||J_hat - J||_1 >= ||J_hat_-||_1 (exact HEOM maps are CP)
    viol2, checks2, negs = 0, 0, []
    with torch.no_grad():
        for s in (0, 1, 2):
            net, _ = p2nm.load_model(run, "Free-linear (W8,dM2)", "R1", s)
            pr = net.rollout(d["theta"], d["rho0"][:, :4], p2nm.T_ALL)
            Jh = choi(p2nm.maps_from_tomo(pr).numpy())
            Je = choi(p2nm.maps_from_tomo(d["rho"][:, :4]).numpy())
            ev_h = np.linalg.eigvalsh(Jh)
            neg = -np.clip(ev_h, None, 0).sum(-1)
            dist = np.abs(np.linalg.eigvalsh(Jh - Je)).sum(-1)
            viol2 += int((dist < neg - 1e-6).sum())
            checks2 += dist.size
            negs.append(neg.max())
    res["T2a_rq4_M2"] = dict(violations=viol2, checks=checks2, max_choi_negativity=float(max(negs)))
    # ---- T2b: R1 models on QD3SET-1 test; standard = ID error, shifted = OOD-lambda error
    r1 = ev[(ev.regime == "R1") & ev.split.isin(["test", "ood_lambda"])]
    m1 = sorted(r1.model.unique())
    td_units = {m: np.mean([TE[f"R1|{m}|{s}|test"][:, 1:].mean(1) for s in (0, 1, 2)], 0) for m in m1}
    pen = {}
    for m in m1:
        sub = r1[(r1.model == m) & (r1.split == "test")]
        dd = ev[(ev.regime == "R1") & (ev.model == m) & (ev.split == "d2_test")]
        cn = -min(0.0, float(dd.choi_min.min())) if dd.choi_min.notna().any() else 0.0
        ld = float(dd.linearity_defect_max.mean()) if dd.linearity_defect_max.notna().any() else 0.0
        pen[m] = float(sub.invalid_frac.mean()) + ld / 2 + cn
    res["T2b_ranking"] = [ranking_change(td_units, pen, w) for w in W_GRID]
    a = r1[r1.split == "test"].set_index(["model", "seed"])
    b = r1[r1.split == "ood_lambda"].set_index(["model", "seed"])
    res["T2b_rq2_invalid_vs_ood_excess"] = spearman_ci(a.invalid_frac.values, (b.td_all - a.td_all).loc[a.index].values)
    # ---- RQ3 trivial predictors on QD3SET-1 test (initial state |0><0|)
    te = D["test"]
    rho = te["rho"].numpy()  # [N, 201, 2, 2]
    persist = np.broadcast_to(rho[:, :1], rho.shape)
    steady = np.broadcast_to(rho[:, -1:], rho.shape)
    rows = []
    preds = {"Persistence": persist, "Exact steady state": steady}
    with torch.no_grad():
        for m in ("CPTP-ME (W8,dM2)", "Markov (W1,dM1)", "GRU-AR"):
            net, _ = p2nm.load_model(run, m, "R1", 0)
            preds[m] = net.rollout(te["theta"], p2nm.RHO0_D1.expand(len(te["names"]), 1, 2, 2), p2nm.T_ALL)[:, 0].numpy()
    tdp = lambda p: p2nm.tdist(torch.tensor(p), torch.tensor(rho)).numpy()
    ref_err = np.minimum(tdp(persist)[:, 1:101].mean(1), tdp(steady)[:, 1:101].mean(1))
    for k, p in preds.items():
        e = tdp(p)
        rows.append(dict(model=k, fidelity_all=float(fidelity(p, rho)[:, 1:].mean()), fidelity_late=float(fidelity(p, rho)[:, 151:].mean()),
                         td_transient=float(e[:, 1:101].mean()), transient_skill=float(np.mean(1 - e[:, 1:101].mean(1) / ref_err))))
    res["T2_rq3_trivial"] = rows
    return res


def choi(imgs):
    """images of E00, E01, E10, E11 [..., 4, 2, 2] -> Choi matrix sum |i><j| (x) Lambda(E_ij) [..., 4, 4]."""
    J = np.zeros(imgs.shape[:-3] + (4, 4), dtype=complex)
    for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        J[..., 2 * i:2 * i + 2, 2 * j:2 * j + 2] = imgs[..., k, :, :]
    return J



# --------------------------------------------------------------------------- Paper 1 task
def paper1():
    """E1 spin ring and E2 IBM-noise circuits: frozen predictions of 12 models x 5 seeds (+ mean field on E1)."""
    import glob
    res = {}
    base = ROOT + "/paper1_qin"
    for ds in ("spin_R1", "device_lagos"):
        meta = json.load(open(f"{base}/data/{ds}.json"))
        Ktr = meta["K_train"]
        truth = np.load(f"{base}/data/{ds}.npz")
        T = truth["test"]  # [B, K+1, n, 3] Bloch vectors
        models = sorted({p.split(os.sep)[-2] for p in glob.glob(f"{base}/results/{ds}/*/seed0.npz")})
        td_units, pen, fid, trans = {}, {}, {}, {}
        persist = np.broadcast_to(T[:, :1], T.shape)
        steady = np.broadcast_to(T[:, -1:], T.shape)
        tdf = lambda P: 0.5 * np.linalg.norm(P - T, axis=-1)  # [B, K+1, n]
        ref = np.minimum(tdf(persist)[:, 1:Ktr + 1].mean((1, 2)), tdf(steady)[:, 1:Ktr + 1].mean((1, 2)))
        def qfid(P):
            rr = np.clip((P * P).sum(-1), 0, 1)
            ss = np.clip((T * T).sum(-1), 0, 1)
            return np.clip(0.5 * (1 + (P * T).sum(-1) + np.sqrt((1 - rr) * (1 - ss))), 0, 1)
        preds = {m: [np.load(f) ["test"] for f in sorted(glob.glob(f"{base}/results/{ds}/{m}/seed*.npz"))] for m in models}
        preds["Exact steady state"] = [steady]
        for m, Ps in preds.items():
            e = np.mean([tdf(P)[:, Ktr + 1:].mean((1, 2)) for P in Ps], 0)
            td_units[m] = e
            pen[m] = float(np.mean([(np.linalg.norm(P[:, 1:], axis=-1) > 1 + 1e-6).mean() for P in Ps]))
            fid[m] = float(np.mean([qfid(P)[:, 1:].mean() for P in Ps]))
            trans[m] = float(np.mean([np.mean(1 - tdf(P)[:, 1:Ktr + 1].mean((1, 2)) / ref) for P in Ps]))
        learned = [m for m in models if m not in ("Persistence",)]
        res[f"T1_{ds}_ranking"] = [ranking_change({m: td_units[m] for m in learned}, {m: pen[m] for m in learned}, w) for w in W_GRID]
        res[f"T1_{ds}_rq3"] = [dict(model=m, fidelity=fid[m], transient_skill=trans[m], extrap_td=float(td_units[m].mean()), invalid=pen[m]) for m in preds]
    return res

# --------------------------------------------------------------------------- Paper 3 task
def paper3():
    run = ROOT + "/paper3_gqin/results/run"
    ev = pd.read_csv(run + "/eval_rows.csv")
    eq = pd.read_csv(run + "/equivariance.csv")
    TE = dict(np.load(run + "/traj_errors.npz"))
    models = [m for m in ("GQIN", "GQIN-noT", "QIN-noneq", "CanonGNN", "MPNN", "MeanField")]
    seeds = lambda m: (0,) if m == "MeanField" else (0, 1, 2)
    td_units = {m: np.mean([TE[f"{m}|{s}|test"][:, 1:].mean(1) for s in seeds(m)], 0) for m in models}
    pen = {}
    for m in models:
        inv = float(ev[(ev.model == m) & (ev.split == "test")].invalid_frac.mean())
        pen[m] = inv + float(eq[eq.model == m].equiv_err_max.mean())
    res = {"T3_ranking": [ranking_change(td_units, pen, w) for w in W_GRID]}
    a = ev[ev.split == "test"].set_index(["model", "seed"])
    b = ev[ev.split == "testg"].set_index(["model", "seed"])
    e = eq.set_index(["model", "seed"]).loc[a.index]
    res["T3_rq2_equiv_vs_gauge_excess"] = spearman_ci(e.equiv_err_max.values, (b.td - a.td).loc[a.index].values)
    return res


# --------------------------------------------------------------------------- Paper 4 task
def paper4():
    run = ROOT + "/paper4_control/results/run"
    st = pd.read_csv(run + "/surrogate_test.csv")
    V = pd.read_csv(run + "/verification.csv")
    V = V[V.method.isin(["CPTP-ME-robust", "GRU-robust"])].assign(G=lambda d: (d.F_hat - d.F).abs())
    g = V.groupby(["method", "seed"]).G.mean().reset_index()
    g["model"] = g.method.str.replace("-robust", "")
    m = st.merge(g, on=["model", "seed"])
    return {"T4_rq2_invalid_vs_exploitation_gap": spearman_ci(m.invalid_frac.values, m.G.values),
            "T4_rq2_testtd_vs_exploitation_gap": spearman_ci(m.test_td.values, m.G.values),
            "T4_units": m[["model", "seed", "test_td", "invalid_frac", "G"]].to_dict("records")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not HAS_TORCH or p2nm is None or not os.path.isdir(ROOT):
        print("PyTorch or frozen raw P6_ROOT checkpoint directory unavailable; delegating to CPU NumPy/SciPy/scikit-learn repro pipeline.", flush=True)
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo_root))
        import run_sklearn_repro
        run_sklearn_repro.main()
        return
    torch.set_num_threads(2)
    res = {}
    res.update(paper2(a.out))
    res.update(paper3())
    res.update(paper4())
    res.update(paper1())
    json.dump(res, open(os.path.join(a.out, "p6_results.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
