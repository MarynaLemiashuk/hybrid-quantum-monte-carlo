"""
Hybrid Quantum-Classical Monte Carlo forecaster -- experiment script.

Companion code for:
  M. Lemiashuk, P. Ghayour,
  "A Hybrid Quantum-Classical Monte Carlo Architecture for Distributional
   Forecasting of Financial Time Series"

What it does
  1. Downloads BTC-USD daily closes (Yahoo Finance) for a FIXED date range and
     saves them to results/prices.csv so the run can be reproduced exactly.
  2. Builds the 23 features (20 lagged log-returns + volatility, MA, momentum)
     and 5 quantile bins (edges from the training period only).
  3. Trains, over several random seeds:
       - Hybrid quantum model  : MLP encoder -> 3 angles -> 3-qubit PQC -> 5 bins
       - Classical-head ablation: same MLP encoder -> 3 numbers -> linear+softmax
       - Classical MLP          : same encoder width, direct 5-way softmax
  4. Computes baselines: uniform, climatology (training bin frequencies),
     rolling-Gaussian Monte Carlo, AR(1)-GARCH(1,1) Monte Carlo with Gaussian
     and with Student-t innovations.
  5. Reports NLL (cross-entropy), accuracy, Brier score and ECE on the test
     set, Diebold-Mariano tests on the log-loss, and writes
       results/results.json, results/results_table.tex,
       results/fig_loss.pdf, results/fig_probs.pdf, results/run_log.txt
     then zips everything to results.zip.

Run in Google Colab:
    !pip install -q yfinance arch
    !python hqmc_experiment.py
Runtime on a free Colab CPU: roughly 10-20 minutes.

Requires: torch, numpy, scipy, matplotlib, yfinance, arch
"""

import copy
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

# ============================================================== configuration
TICKER = "BTC-USD"
START, END = "2016-01-01", "2026-12-01"   # fixed range -> reproducible
PRICES_CSV = None                          # set a path to reuse a saved CSV

K_WINDOW = 20          # k : lag window
N_BINS = 5             # M : return bins
N_QUBITS = 3           # n : qubits
DEPTH = 2              # L : variational layers
HIDDEN = 32            # encoder hidden width
N_SAMPLES = 2000       # N : Monte Carlo draws per forecast (baselines)
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
LR, BATCH = 1e-3, 64
MAX_EPOCHS, PATIENCE = 100, 15             # early stopping on validation NLL
SEEDS = [0, 1, 2, 3, 4]

OUT = "results"
DEVICE = torch.device("cpu")               # tiny model: CPU is deterministic
os.makedirs(OUT, exist_ok=True)

_log_f = open(os.path.join(OUT, "run_log.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    _log_f.write(s + "\n")
    _log_f.flush()


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


# ======================================================================= data
def _synthetic_prices(T=3900, seed=0):
    """Fallback only: GARCH(1,1) with unit-variance Student-t(5) innovations."""
    rng = np.random.default_rng(seed)
    omega, a, b = 2e-6, 0.08, 0.90
    sig2 = omega / (1.0 - a - b)
    r = np.empty(T)
    for t in range(T):
        eps = rng.standard_t(5) / np.sqrt(5.0 / 3.0)
        r[t] = np.sqrt(sig2) * eps
        sig2 = omega + a * r[t] ** 2 + b * sig2
    return 100.0 * np.exp(np.cumsum(r)), None, "synthetic"


def load_prices():
    if PRICES_CSV:
        import pandas as pd
        df = pd.read_csv(PRICES_CSV)
        return df["close"].to_numpy(float), df["date"].tolist(), f"csv:{PRICES_CSV}"
    try:
        import yfinance as yf
        df = yf.download(TICKER, start=START, end=END, progress=False,
                         auto_adjust=True)
        if df is None or len(df) == 0:
            raise RuntimeError("empty download")
        close = df["Close"]
        if hasattr(close, "columns"):
            close = close.iloc[:, 0]
        close = close.dropna()
        dates = [d.strftime("%Y-%m-%d") for d in close.index]
        prices = close.to_numpy(dtype=float)
        with open(os.path.join(OUT, "prices.csv"), "w") as f:
            f.write("date,close\n")
            for d, p in zip(dates, prices):
                f.write(f"{d},{float(p)!r}\n")
        return prices, dates, "yahoo"
    except Exception as exc:
        log(f"[data] download failed ({exc}); USING SYNTHETIC DATA -- "
            "results are NOT valid for the paper")
        return _synthetic_prices()


# ================================================== features + discretisation
def build_dataset(prices, k=K_WINDOW, n_bins=N_BINS):
    """
    r[j] = log(P[j+1] / P[j]).  At forecast origin t the last observed return
    is r[t] and the last observed price is P[t+1]; the target is r[t+1].
    """
    r = np.diff(np.log(prices))
    T = len(r)
    feats, targets, origin = [], [], []
    for t in range(k, T - 1):
        win = r[t - k + 1: t + 1]                          # r_{t-k+1..t}
        p_now = prices[t + 1]
        vol = win.std(ddof=1)                              # rolling volatility
        ma = prices[t - k + 2: t + 2].mean() / p_now - 1.0  # k-day MA / price - 1
        mom = p_now / prices[t + 1 - k] - 1.0              # k-day momentum
        feats.append(np.concatenate([win, [vol, ma, mom]]))
        targets.append(r[t + 1])
        origin.append(t)

    X = np.asarray(feats, dtype=np.float64)
    y_ret = np.asarray(targets, dtype=np.float64)
    origin = np.asarray(origin)

    n = len(X)
    n_tr, n_va = int(TRAIN_FRAC * n), int(VAL_FRAC * n)
    idx = (np.arange(0, n_tr), np.arange(n_tr, n_tr + n_va),
           np.arange(n_tr + n_va, n))

    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.quantile(y_ret[idx[0]], qs)                 # training only
    y_bin = np.digitize(y_ret, edges).astype(np.int64)

    mu, sd = X[idx[0]].mean(0), X[idx[0]].std(0)            # training only
    sd[sd < 1e-12] = 1.0
    X = ((X - mu) / sd).astype(np.float32)

    # representative return of each bin = mean training return inside it
    reps = np.array([y_ret[idx[0]][y_bin[idx[0]] == b].mean()
                     for b in range(n_bins)])
    return r, X, y_bin, y_ret, origin, edges, reps, idx


# ======================================= differentiable state-vector simulator
def _apply_1q(state, gate, q, n):
    B = state.shape[0]
    if gate.dim() == 2:
        gate = gate.unsqueeze(0).expand(B, -1, -1)
    st = state.reshape([B] + [2] * n).movedim(1 + q, 1).reshape(B, 2, -1)
    st = torch.einsum("bij,bjk->bik", gate, st)
    return st.reshape([B] + [2] * n).movedim(1, 1 + q).reshape(B, 2 ** n)


def _apply_cz(state, q1, q2, n):
    B = state.shape[0]
    st = state.reshape([B] + [2] * n).clone()
    idx = [slice(None)] * (n + 1)
    idx[1 + q1] = 1
    idx[1 + q2] = 1
    st[tuple(idx)] = -st[tuple(idx)]
    return st.reshape(B, 2 ** n)


def _ry(theta):
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack([torch.stack([c, -s], -1),
                        torch.stack([s, c], -1)], -2).to(torch.complex64)


def _rz(theta):
    ph = (theta / 2).to(torch.complex64)
    z = torch.zeros_like(ph)
    return torch.stack([torch.stack([torch.exp(-1j * ph), z], -1),
                        torch.stack([z, torch.exp(1j * ph)], -1)], -2)


def grouping_matrix(n_qubits, n_bins):
    """g(z) = floor(z * M / 2^n): with n=3, M=5 -> bins get {2,2,1,2,1} states."""
    dim = 2 ** n_qubits
    G = torch.zeros(dim, n_bins)
    for z in range(dim):
        G[z, min(int(z * n_bins / dim), n_bins - 1)] = 1.0
    return G


class QuantumHead(nn.Module):
    """RY angle encoding, then L x [RY, RZ on every qubit; CZ chain]; Z-basis
    measurement; bitstrings grouped into bins. Exact gradients by autograd,
    which for RY/RZ gates equal the parameter-shift gradients."""

    def __init__(self, n_qubits=N_QUBITS, depth=DEPTH, n_bins=N_BINS):
        super().__init__()
        self.n, self.L, self.dim = n_qubits, depth, 2 ** n_qubits
        self.ry = nn.Parameter(torch.randn(depth, n_qubits) * 0.1)
        self.rz = nn.Parameter(torch.randn(depth, n_qubits) * 0.1)
        self.register_buffer("G", grouping_matrix(n_qubits, n_bins))

    def forward(self, angles, return_bitstrings=False):
        B = angles.shape[0]
        state = torch.zeros(B, self.dim, dtype=torch.complex64,
                            device=angles.device)
        state[:, 0] = 1.0
        for q in range(self.n):
            state = _apply_1q(state, _ry(angles[:, q]), q, self.n)
        for l in range(self.L):
            for q in range(self.n):
                state = _apply_1q(state, _ry(self.ry[l, q].expand(B)), q, self.n)
                state = _apply_1q(state, _rz(self.rz[l, q].expand(B)), q, self.n)
            for q in range(self.n - 1):
                state = _apply_cz(state, q, q + 1, self.n)
        probs = state.real ** 2 + state.imag ** 2
        p = probs @ self.G
        return (p, probs) if return_bitstrings else p


def encoder(d_in, n_out, hidden=HIDDEN, tanh_out=True):
    layers = [nn.Linear(d_in, hidden), nn.Tanh(),
              nn.Linear(hidden, hidden), nn.Tanh(),
              nn.Linear(hidden, n_out)]
    if tanh_out:
        layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class HybridQuantum(nn.Module):
    name = "Hybrid quantum-classical (PQC head)"

    def __init__(self, d_in):
        super().__init__()
        self.enc = encoder(d_in, N_QUBITS)
        self.head = QuantumHead()

    def forward(self, x, return_bitstrings=False):
        return self.head(math.pi * self.enc(x), return_bitstrings)


class ClassicalHead(nn.Module):
    """Ablation: identical encoder and 3-d bottleneck; PQC replaced by a
    linear layer + softmax (20 parameters vs 12 in the PQC)."""
    name = "Ablation: same encoder, linear head"

    def __init__(self, d_in):
        super().__init__()
        self.enc = encoder(d_in, N_QUBITS)
        self.head = nn.Linear(N_QUBITS, N_BINS)

    def forward(self, x):
        return F.softmax(self.head(math.pi * self.enc(x)), -1)


class ClassicalMLP(nn.Module):
    name = "Classical MLP (softmax)"

    def __init__(self, d_in):
        super().__init__()
        self.net = encoder(d_in, N_BINS, tanh_out=False)

    def forward(self, x):
        return F.softmax(self.net(x), -1)


# ================================================================== baselines
def _hist_probs(sims, edges, n_bins=N_BINS):
    c = np.bincount(np.digitize(sims, edges), minlength=n_bins).astype(float)
    return (c + 1.0) / (c.sum() + n_bins)                 # Laplace smoothing


def rolling_gaussian_mc(r, origin, edges, seed=0):
    rng = np.random.default_rng(seed)
    P = np.zeros((len(origin), N_BINS))
    for i, t in enumerate(origin):
        w = r[t - K_WINDOW + 1: t + 1]
        P[i] = _hist_probs(rng.normal(w.mean(), max(w.std(ddof=1), 1e-8),
                                      N_SAMPLES), edges)
    return P


def ar_garch_mc(r, origin, edges, dist="normal", seed=0):
    """AR(1)-GARCH(1,1), refit by MLE at every forecast origin on all data
    up to and including r[t] (expanding window), one-step-ahead sampling."""
    from arch import arch_model
    rng = np.random.default_rng(seed)
    ret = 100.0 * r                                        # percent returns
    P = np.zeros((len(origin), N_BINS))
    nfail = 0
    for i, t in enumerate(origin):
        hist = ret[: t + 1]
        try:
            res = arch_model(hist, mean="AR", lags=1, vol="GARCH", p=1, q=1,
                             dist=dist, rescale=False).fit(disp="off",
                                                           show_warning=False)
            fc = res.forecast(horizon=1, reindex=False)
            mu = float(fc.mean.iloc[-1, 0])
            sd = math.sqrt(float(fc.variance.iloc[-1, 0]))
            if dist == "t":
                nu = float(res.params["nu"])
                eps = rng.standard_t(nu, N_SAMPLES) * math.sqrt((nu - 2) / nu)
            else:
                eps = rng.standard_normal(N_SAMPLES)
        except Exception:
            nfail += 1
            mu, sd = hist.mean(), hist.std(ddof=1)
            eps = rng.standard_normal(N_SAMPLES)
        P[i] = _hist_probs((mu + sd * eps) / 100.0, edges)
    if nfail:
        log(f"[baseline] AR-GARCH ({dist}): {nfail} fits failed -> fallback")
    return P


# =================================================================== training
def nll(p, y):
    return F.nll_loss(torch.log(p.clamp_min(1e-8)), y)


def train(model, Xtr, ytr, Xva, yva):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_state, wait = float("inf"), None, 0
    hist = {"train": [], "val": []}
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(Xtr), BATCH):
            b = perm[i:i + BATCH]
            loss = nll(model(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            v = nll(model(Xva), yva).item()
        hist["train"].append(tot / len(Xtr))
        hist["val"].append(v)
        if v < best - 1e-5:
            best, best_state, wait, best_ep = v, copy.deepcopy(model.state_dict()), 0, ep
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, best_ep, hist


# ================================================================= evaluation
def metrics(p, y):
    p = np.asarray(p, float)
    p = p / p.sum(1, keepdims=True)
    y = np.asarray(y)
    ll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))
    pred = p.argmax(1)
    onehot = np.eye(p.shape[1])[y]
    conf, correct = p.max(1), (pred == y).astype(float)
    ece, e = 0.0, np.linspace(0, 1, 11)
    for i in range(10):
        m = (conf > e[i]) & (conf <= e[i + 1])
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return dict(nll=ll.mean(), acc=correct.mean(),
                brier=((p - onehot) ** 2).sum(1).mean(), ece=ece), ll


def diebold_mariano(l1, l2):
    """H0: equal expected log-loss. Positive stat -> model 1 has higher loss.
    HAC (Newey-West, Bartlett) variance with lag floor(T^(1/3))."""
    d = l1 - l2
    T = len(d)
    h = int(np.floor(T ** (1 / 3)))
    dc = d - d.mean()
    v = dc @ dc / T
    for k in range(1, h + 1):
        v += 2 * (1 - k / (h + 1)) * (dc[k:] @ dc[:-k]) / T
    stat = d.mean() / math.sqrt(v / T)
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))


# ======================================================================= main
def main():
    t0 = time.time()
    prices, dates, source = load_prices()
    r, X, y_bin, y_ret, origin, edges, reps, (itr, iva, ite) = build_dataset(prices)
    log(f"[data] source={source}  closes={len(prices)}"
        + (f"  {dates[0]} .. {dates[-1]}" if dates else ""))
    if dates:
        # date of the target return for the first sample of each split
        tgt = lambda i: dates[origin[i] + 2]
        log(f"[data] train targets {tgt(itr[0])}..{tgt(itr[-1])} | "
            f"val {tgt(iva[0])}..{tgt(iva[-1])} | test {tgt(ite[0])}..{tgt(ite[-1])}")
    log(f"[data] d={X.shape[1]}  N={len(X)}  train/val/test="
        f"{len(itr)}/{len(iva)}/{len(ite)}")
    log(f"[data] bin edges (log-return) = {np.round(edges, 5).tolist()}")
    freq_tr = np.bincount(y_bin[itr], minlength=N_BINS) / len(itr)
    freq_te = np.bincount(y_bin[ite], minlength=N_BINS) / len(ite)
    log(f"[data] bin freq train = {np.round(freq_tr, 3).tolist()}")
    log(f"[data] bin freq test  = {np.round(freq_te, 3).tolist()}")

    Xt = torch.as_tensor(X)
    yt = torch.as_tensor(y_bin)
    T_tr, T_va, T_te = (torch.as_tensor(i) for i in (itr, iva, ite))
    y_te = y_bin[ite]

    results, losses, probs_mean = {}, {}, {}

    # ---------------- baselines
    base = {
        "Uniform": np.full((len(ite), N_BINS), 1.0 / N_BINS),
        "Climatology (train frequencies)": np.tile(freq_tr, (len(ite), 1)),
    }
    log("[baseline] rolling Gaussian MC ...")
    base["Classical MC, rolling Gaussian"] = rolling_gaussian_mc(r, origin[ite], edges)
    try:
        import arch  # noqa: F401
        log("[baseline] AR(1)-GARCH(1,1) Gaussian MC (refit daily) ...")
        base["AR(1)-GARCH(1,1) MC, Gaussian"] = ar_garch_mc(r, origin[ite], edges, "normal")
        log("[baseline] AR(1)-GARCH(1,1) Student-t MC (refit daily) ...")
        base["AR(1)-GARCH(1,1) MC, Student-t"] = ar_garch_mc(r, origin[ite], edges, "t")
    except ImportError:
        log("[baseline] package `arch` missing: pip install arch  (GARCH rows skipped)")

    for name, P in base.items():
        m, ll = metrics(P, y_te)
        results[name] = {k: [v] for k, v in m.items()}
        losses[name] = ll
        probs_mean[name] = P.mean(0)

    # ---------------- learned models over seeds
    curves = {}
    for cls in (HybridQuantum, ClassicalHead, ClassicalMLP):
        agg = {k: [] for k in ("nll", "acc", "brier", "ece")}
        ll_seeds, P_seeds, epochs = [], [], []
        for s in SEEDS:
            set_seed(s)
            model = cls(X.shape[1]).to(DEVICE)
            model, best, best_ep, hist = train(model, Xt[T_tr], yt[T_tr],
                                               Xt[T_va], yt[T_va])
            with torch.no_grad():
                P = model(Xt[T_te]).numpy()
            m, ll = metrics(P, y_te)
            for k in agg:
                agg[k].append(m[k])
            ll_seeds.append(ll)
            P_seeds.append(P)
            epochs.append(best_ep + 1)
            if s == SEEDS[0]:
                curves[cls.name] = hist
                if cls is HybridQuantum:
                    q_model = model
            log(f"[train] {cls.name:38s} seed {s}: best val NLL {best:.4f} "
                f"at epoch {best_ep + 1}, test NLL {m['nll']:.4f}")
        n_par = sum(p.numel() for p in cls(X.shape[1]).parameters())
        results[cls.name] = agg
        results[cls.name]["params"] = n_par
        results[cls.name]["best_epochs"] = epochs
        losses[cls.name] = np.mean(ll_seeds, 0)            # expected loss per day
        probs_mean[cls.name] = np.mean(P_seeds, 0).mean(0)

    # ---------------- Diebold-Mariano: hybrid vs everything else
    hq = HybridQuantum.name
    dm = {}
    for name in losses:
        if name != hq:
            st, pv = diebold_mariano(losses[hq], losses[name])
            dm[name] = (st, pv)

    # ---------------- report
    log("\n=================== TEST SET (mean +- std over seeds) ===================")
    log(f"{'model':40s} {'NLL':>15s} {'acc':>15s} {'Brier':>15s} {'ECE':>15s}  DM(hybrid vs row)")
    log(f"{'(reference: ln 5 = 1.6094)':40s}")
    order = list(base.keys()) + [ClassicalMLP.name, ClassicalHead.name, hq]
    def fmt(v):
        return f"{np.mean(v):.4f}" + (f"+-{np.std(v):.4f}" if len(v) > 1 else "        ")
    for name in order:
        R = results[name]
        d = dm.get(name)
        dms = f"{d[0]:+.2f} (p={d[1]:.3f})" if d else ""
        log(f"{name:40s} {fmt(R['nll']):>15s} {fmt(R['acc']):>15s} "
            f"{fmt(R['brier']):>15s} {fmt(R['ece']):>15s}  {dms}")
    log("DM < 0 means the hybrid model has LOWER log-loss than the row model.")

    # ---------------- LaTeX table
    def tex(v, best=False):
        s = f"{np.mean(v):.3f}"
        if len(v) > 1:
            s += f" $\\pm$ {np.std(v):.3f}"
        return s
    lines = [r"\begin{tabular}{lcccc r}", r"\toprule",
             r"Model & CE $\downarrow$ & Accuracy $\uparrow$ & Brier $\downarrow$ & ECE $\downarrow$ & DM ($p$) \\",
             r"\midrule"]
    for name in order:
        R = results[name]
        d = dm.get(name)
        dms = f"{d[0]:+.2f} ({d[1]:.3f})" if d else "--"
        if name == ClassicalMLP.name:
            lines.append(r"\midrule")
        lines.append(f"{name} & {tex(R['nll'])} & {tex(R['acc'])} & "
                     f"{tex(R['brier'])} & {tex(R['ece'])} & {dms} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(OUT, "results_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---------------- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.4))
        h = curves[hq]
        ax.plot(range(1, len(h["train"]) + 1), h["train"], label="train", color="#1f4e79")
        ax.plot(range(1, len(h["val"]) + 1), h["val"], label="validation", color="#c55a11")
        ax.axhline(math.log(N_BINS), ls="--", lw=1, color="grey", label="uniform (ln 5)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_loss.pdf"))
        plt.close(fig)

        show = ["Classical MC, rolling Gaussian"]
        if "AR(1)-GARCH(1,1) MC, Student-t" in probs_mean:
            show.append("AR(1)-GARCH(1,1) MC, Student-t")
        show += [ClassicalMLP.name, hq]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        w = 0.8 / (len(show) + 1)
        xs = np.arange(N_BINS)
        ax.bar(xs - 0.4 + w / 2, freq_te, w, label="realised (test)", color="black")
        cols = ["#9dc3e6", "#2e75b6", "#a9d18e", "#c55a11"]
        for j, name in enumerate(show):
            ax.bar(xs - 0.4 + w * (j + 1.5), probs_mean[name], w, label=name, color=cols[j])
        ax.set_xticks(xs, [f"$B_{i + 1}$" for i in xs])
        ax.set_ylabel("mean predicted probability")
        ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center",
                  bbox_to_anchor=(0.5, 1.0))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_probs.pdf"))
        plt.close(fig)
    except Exception as exc:
        log(f"[fig] skipped ({exc})")

    # ---------------- sampling demo with proper bin representatives
    with torch.no_grad():
        p0, bits = q_model(Xt[T_te][:1], return_bitstrings=True)
        draws = torch.multinomial(q_model(Xt[T_te][:3]), 5, replacement=True).numpy()
    log("\n[sample] 5 sampled returns for first 3 test days:",
        np.round(reps[draws], 4).tolist())
    log("[statevector] P(bitstring), first test day:", np.round(bits.numpy()[0].astype(np.float64), 4).tolist())

    out = dict(config=dict(ticker=TICKER, start=START, end=END, source=source,
                           k=K_WINDOW, M=N_BINS, n_qubits=N_QUBITS, depth=DEPTH,
                           hidden=HIDDEN, lr=LR, batch=BATCH, max_epochs=MAX_EPOCHS,
                           patience=PATIENCE, seeds=SEEDS, mc_samples=N_SAMPLES),
               data=dict(n=len(X), n_train=len(itr), n_val=len(iva), n_test=len(ite),
                         edges=edges.tolist(), freq_train=freq_tr.tolist(),
                         freq_test=freq_te.tolist(), bin_reps=reps.tolist(),
                         dates=[dates[0], dates[-1]] if dates else None),
               results={k: {kk: (list(map(float, vv)) if isinstance(vv, list) else vv)
                            for kk, vv in v.items()} for k, v in results.items()},
               dm={k: dict(stat=float(a), p=float(b)) for k, (a, b) in dm.items()},
               mean_probs={k: list(map(float, v)) for k, v in probs_mean.items()},
               runtime_min=(time.time() - t0) / 60)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(out, f, indent=2)

    _log_f.close()
    shutil.make_archive("results", "zip", OUT)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> results.zip")
    try:
        from google.colab import files  # type: ignore
        files.download("results.zip")
    except Exception:
        pass


if __name__ == "__main__":
    main()
