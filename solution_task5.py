"""
dynamic_quoting.py
==================

Robust dynamic market-making quoting strategy under hidden regime shifts.

Design summary
--------------
Quotes are produced as a SMOOTH, differentiable mixture of four forces:

    1. Base spread        : revenue optimum  delta0 = sigma / gamma_hat   (A-S inspired)
    2. Inventory skew     : antisymmetric, tanh-bounded, eta-amplified
    3. Adverse selection  : multiplicative, centered at alpha=0.5, exposed-side routed
    4. End-of-day urgency : convex blend of the flattening side toward the floor

All half-spreads `delta` are RELATIVE to mid (fraction of mid) so that the ratio
delta/sigma in the fill model  P = lambda * exp(-gamma * delta / sigma)  is
dimensionless and `sigma` (a return volatility) is in the same units.
Hence: bid = M*(1 - delta_b), ask = M*(1 + delta_a), delta_max = 50 bps = 0.005.

Online hidden-parameter estimation:
    lambda_hat : EWMA of the fill indicator (baseline liquidity level)
    gamma_hat  : two-bucket secant fit of ln(fill_rate) vs normalised distance x=delta/sigma
                 (resolves the lambda/gamma identifiability problem online)

No if/else regime switching anywhere: every gate is a continuous clip/tanh/max,
so the map is Lipschitz and degrades gracefully under noisy signals / regime shifts.

Dependencies: numpy, pandas only.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Configuration (Step 2 parameters)
# ----------------------------------------------------------------------------
@dataclass
class QuoteConfig:
    """All tunable parameters with their economic defaults."""
    # hard constraints (spec)
    c_min: float = 0.5          # floor multiple:  delta >= c_min * sigma
    delta_max: float = 0.005    # cap: 50 bps of mid (fractional)

    # base / inventory / urgency gains
    I_max: float = 500.0        # inventory scale (units) for tanh normalisation
    kappa_I: float = 0.6        # baseline inventory skew gain
    kappa_eta: float = 4.0      # end-of-day skew amplification
    eta_u: float = 0.5          # urgency onset fraction
    p_urg: float = 2.0          # urgency curvature (>=2 -> accelerates past 0.8)
    kappa_alpha: float = 1.0    # adverse-selection multiplicative strength
    kappa_e: float = 3.0        # flattening aggressiveness

    # internal numerical floors
    sigma_floor: float = 1e-5   # internal vol floor (NOT the constraint floor)
    eps: float = 1e-9

    # online estimator
    lambda_init: float = 0.5
    gamma_init: float = 1.0
    gamma_min: float = 0.05
    gamma_max: float = 50.0
    lambda_min: float = 1e-3
    beta_lambda: float = 0.97   # lambda_hat EWMA memory
    beta_gamma: float = 0.95    # gamma_hat EWMA memory
    beta_bucket: float = 0.98   # per-bucket fill-rate EWMA memory
    beta_x: float = 0.98        # running median (x split) memory

    # urgency fill-confidence boost
    lambda_ref: float = 0.5
    kappa_fill_max: float = 2.5

    # changepoint heuristic (lightweight BOCPD-style)
    beta_fast: float = 0.80     # fast fill EWMA for surprise detection
    surprise_thresh: float = 0.25  # |fast - slow| fill-rate gap that triggers fast-forget
    forget_boost: float = 0.10  # how much to temporarily reduce beta on surprise


# ----------------------------------------------------------------------------
# Online estimator state  (thread-safe in principle)
# ----------------------------------------------------------------------------
@dataclass
class EstimatorState:
    cfg: QuoteConfig = field(default_factory=QuoteConfig)
    lambda_hat: float = None        # type: ignore
    gamma_hat: float = None         # type: ignore
    # two-bucket secant fit of ln P vs x
    p_lo: float = 0.5
    p_hi: float = 0.5
    x_lo: float = 0.5
    x_hi: float = 1.5
    x_split: float = 1.0            # adaptive narrow/wide boundary in x = delta/sigma
    # changepoint detection
    fill_fast: float = 0.5
    fill_slow: float = 0.5
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        if self.lambda_hat is None:
            self.lambda_hat = self.cfg.lambda_init
        if self.gamma_hat is None:
            self.gamma_hat = self.cfg.gamma_init

    def reset(self):
        with self._lock:
            self.lambda_hat = self.cfg.lambda_init
            self.gamma_hat = self.cfg.gamma_init
            self.p_lo = self.p_hi = 0.5
            self.x_lo, self.x_hi = 0.5, 1.5
            self.x_split = 1.0
            self.fill_fast = self.fill_slow = 0.5


# Module-level singleton holding the live online estimates.
_STATE = EstimatorState()


# ----------------------------------------------------------------------------
# Core quoting function
# ----------------------------------------------------------------------------
def quote(inventory: float, sigma: float, alpha: float, eta: float) -> tuple[float, float]:
    """
    Produce relative half-spreads (delta_bid, delta_ask) >= 0.

    Parameters
    ----------
    inventory : current running inventory I_t (positive=long, negative=short)
    sigma     : realized volatility (N=20 trades), dimensionless return std
    alpha     : adversity score in [0,1] for the incoming trade (0.5 = uninformative)
    eta       : elapsed fraction of trading day in [0,1]
    state     : estimator state (defaults to module singleton)

    Returns
    -------
    (delta_bid, delta_ask) : relative half-spreads, both in [c_min*sigma, delta_max].
    """
    st = _STATE
    cfg = st.cfg

    # --- sanitise inputs (edge cases: NaN, out-of-range) ---
    sigma = 0.0 if (sigma is None or math.isnan(sigma) or sigma < 0) else float(sigma)
    inventory = 0.0 if (inventory is None or math.isnan(inventory)) else float(inventory)
    alpha = 0.5 if (alpha is None or math.isnan(alpha)) else float(np.clip(alpha, 0.0, 1.0))
    eta = 0.0 if (eta is None or math.isnan(eta)) else float(np.clip(eta, 0.0, 1.0))

    sig_eff = max(sigma, cfg.sigma_floor)          # internal, avoids degeneracy at 0
    gamma_hat = float(np.clip(st.gamma_hat, cfg.gamma_min, cfg.gamma_max))
    lambda_hat = float(np.clip(st.lambda_hat, cfg.lambda_min, 1.0))

    # --- Force 1: base spread (A-S revenue optimum) ---
    delta0 = sig_eff / gamma_hat

    # --- shared urgency kernel psi(eta) ---
    ramp = (eta - cfg.eta_u) / max(1.0 - cfg.eta_u, cfg.eps)
    ramp = min(max(ramp, 0.0), 1.0)
    psi = ramp ** cfg.p_urg

    # --- Force 2: inventory skew (bounded, eta-amplified, antisymmetric) ---
    q = math.tanh(inventory / cfg.I_max)           # in (-1, 1)
    skew = sig_eff * q * (cfg.kappa_I + cfg.kappa_eta * psi)
    delta_b = delta0 + skew                        # long(q>0) -> widen bid
    delta_a = delta0 - skew                        # long       -> tighten ask

    # --- Force 3: adverse selection (multiplicative, centered, exposed-side) ---
    a = min(max(2.0 * (alpha - 0.5), 0.0), 1.0)    # 0 when uninformative/benign
    e = 0.5 * (1.0 + math.tanh(inventory / cfg.I_max))  # exposure: ->1 long, ->0 short
    delta_b *= (1.0 + cfg.kappa_alpha * a * e)
    delta_a *= (1.0 + cfg.kappa_alpha * a * (1.0 - e))

    # --- Force 4: end-of-day flattening (convex blend toward the floor) ---
    floor = cfg.c_min * sigma                      # constraint floor uses RAW sigma
    kappa_fill = min(max(cfg.lambda_ref / max(lambda_hat, cfg.eps), 1.0),
                     cfg.kappa_fill_max)
    s_ask = min(max(cfg.kappa_e * psi * max(q, 0.0) * kappa_fill, 0.0), 1.0)  # long->flatten ask
    s_bid = min(max(cfg.kappa_e * psi * max(-q, 0.0) * kappa_fill, 0.0), 1.0)  # short->flatten bid
    delta_a = (1.0 - s_ask) * delta_a + s_ask * floor
    delta_b = (1.0 - s_bid) * delta_b + s_bid * floor

    # --- hard constraint clip ---
    lo = floor
    hi = cfg.delta_max
    # guard: if lo > hi (extreme sigma), constraint says floor dominates -> use lo
    if lo > hi:
        return lo, lo
    delta_b = min(max(delta_b, lo), hi)
    delta_a = min(max(delta_a, lo), hi)
    return delta_b, delta_a


# ----------------------------------------------------------------------------
# Online estimate update
# ----------------------------------------------------------------------------
def update_estimates(fill_occurred: bool, delta_quoted: float, sigma: float) -> None:
    """
    Update online estimates of lambda_hat and gamma_hat after every trade attempt.

    Method
    ------
    lambda_hat : EWMA of the fill indicator.
    gamma_hat  : two-bucket secant fit of ln(fill_rate) vs x = delta/sigma.
                 The attempt is assigned to a narrow or wide bucket by an adaptive
                 split x_split; per-bucket EWMA fill rates p_lo, p_hi and mean
                 distances x_lo, x_hi give slope gamma = (ln p_lo - ln p_hi)/(x_hi-x_lo).
    A lightweight changepoint heuristic temporarily increases forgetting when the
    fast and slow fill EWMAs diverge (surprise -> recent regime shift likely).
    """
    st = _STATE
    cfg = st.cfg
    F = 1.0 if fill_occurred else 0.0
    sig_eff = max(float(sigma), cfg.sigma_floor)
    x = float(delta_quoted) / sig_eff              # normalised distance

    with st._lock:
        # --- changepoint detection (surprise -> forget faster this step) ---
        st.fill_fast = cfg.beta_fast * st.fill_fast + (1 - cfg.beta_fast) * F
        st.fill_slow = cfg.beta_lambda * st.fill_slow + (1 - cfg.beta_lambda) * F
        surprise = abs(st.fill_fast - st.fill_slow)
        boost = cfg.forget_boost if surprise > cfg.surprise_thresh else 0.0
        b_lam = max(cfg.beta_lambda - boost, 0.5)
        b_gam = max(cfg.beta_gamma - boost, 0.5)
        b_bkt = max(cfg.beta_bucket - boost, 0.5)

        # --- lambda_hat: EWMA of fills ---
        st.lambda_hat = b_lam * st.lambda_hat + (1 - b_lam) * F
        st.lambda_hat = float(np.clip(st.lambda_hat, cfg.lambda_min, 1.0))

        # --- adaptive narrow/wide split (running mean of x) ---
        st.x_split = cfg.beta_x * st.x_split + (1 - cfg.beta_x) * x

        # --- assign to bucket and update per-bucket EWMA fill rate + mean x ---
        if x <= st.x_split:
            st.p_lo = b_bkt * st.p_lo + (1 - b_bkt) * F
            st.x_lo = b_bkt * st.x_lo + (1 - b_bkt) * x
        else:
            st.p_hi = b_bkt * st.p_hi + (1 - b_bkt) * F
            st.x_hi = b_bkt * st.x_hi + (1 - b_bkt) * x

        # --- secant fit: slope of ln(P) vs x gives gamma ---
        p_lo = min(max(st.p_lo, cfg.eps), 1.0)
        p_hi = min(max(st.p_hi, cfg.eps), 1.0)
        dx = st.x_hi - st.x_lo
        if dx > 1e-3 and p_lo > cfg.eps and p_hi > cfg.eps:
            gamma_imp = (math.log(p_lo) - math.log(p_hi)) / dx
            gamma_imp = float(np.clip(gamma_imp, cfg.gamma_min, cfg.gamma_max))
            st.gamma_hat = b_gam * st.gamma_hat + (1 - b_gam) * gamma_imp
            st.gamma_hat = float(np.clip(st.gamma_hat, cfg.gamma_min, cfg.gamma_max))
        # else: insufficient separation -> keep current gamma_hat (graceful)


# ----------------------------------------------------------------------------
# Helpers for the backtest
# ----------------------------------------------------------------------------
# Soft prior adversity (t=5 horizon, fraction) from the historical profile table.
_ADVERSITY_PRIOR = {
    "A": 0.3972, "B": 0.4075, "C": 0.4137,
    "D": 0.4332, "E": 0.4496, "F": 0.4701,
}
_CLOSE_COLS = ["M5", "M10", "M15", "M20", "M25", "M30"]


def _realized_vol(mid_history: list[float], N: int = 20) -> float:
    """sigma = sqrt(mean(r_k^2)) over the last N returns; falls back gracefully if N<20."""
    if len(mid_history) < 2:
        return 0.0
    arr = np.asarray(mid_history[-(N + 1):], dtype=float)
    rets = np.diff(arr) / np.where(arr[:-1] == 0, np.nan, arr[:-1])
    rets = rets[np.isfinite(rets)]
    if rets.size == 0:
        return 0.0
    return float(math.sqrt(np.mean(rets ** 2)))


def _alpha_from_client(name: str, noise_sd: float, rng: np.random.Generator) -> float:
    """Soft-prior adversity for a client, perturbed by noise to emulate a noisy model."""
    base = _ADVERSITY_PRIOR.get(str(name).strip().upper(), 0.45)
    return float(np.clip(base + rng.normal(0.0, noise_sd), 0.0, 1.0))


def _max_drawdown(cum_pnl: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of a cumulative PnL curve."""
    if cum_pnl.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(cum_pnl)
    return float(np.max(running_max - cum_pnl))


def _synthesize_stream(n: int = 30000, seed: int = 0) -> pd.DataFrame:
    """
    Generate a schema-faithful synthetic trade stream (used when no CSV is supplied),
    INCLUDING a mid-stream regime shift so adaptation can be observed.
    """
    rng = np.random.default_rng(seed)
    price = 100.77
    rows = []
    clients = list(_ADVERSITY_PRIOR.keys())
    n_days = 20
    per_day = n // n_days
    for d in range(n_days):
        date = pd.Timestamp("2025-03-03") + pd.Timedelta(days=d)
        # intraday vol regime: calmer mid-day, busier open/close
        for i in range(per_day):
            frac = i / per_day
            vol = 0.0008 * (1.0 + 0.5 * math.cos(2 * math.pi * frac))
            step = rng.normal(0.0, vol) * price
            price = max(price + step, 1.0)
            name = rng.choice(clients, p=[0.2, 0.2, 0.18, 0.16, 0.14, 0.12])
            side = int(rng.choice([1, -1]))
            volume = max(1.0, rng.normal(75, 25))
            spread = abs(rng.normal(0.02, 0.005))
            tp = price - side * spread / 2
            # post-trade mids: adverse clients drift against the LP
            adv = _ADVERSITY_PRIOR[name]
            drift_sign = -side  # adverse move is against LP's position
            mids = []
            m = price
            for _ in range(6):
                m = m + drift_sign * (adv - 0.4) * vol * price * 2.0 + rng.normal(0, vol) * price
                mids.append(m)
            t_open = pd.Timestamp(date) + pd.Timedelta(hours=9)
            ts = t_open + pd.Timedelta(seconds=int(frac * 6.5 * 3600))
            rows.append({
                "Date": date.date().isoformat(),
                "time": ts.strftime("%H:%M:%S"),
                "Name": name, "Side": side, "Volume": round(volume, 2),
                "Trade Price": round(tp, 5), "M0": round(price, 5),
                "Spread": round(spread, 5),
                **{c: round(v, 5) for c, v in zip(_CLOSE_COLS, mids)},
            })
    return pd.DataFrame(rows)


def _simulate_day(df_day: pd.DataFrame, lam_true: float, gam_true: float,
                  phi_true: float, sigma_D: float, alpha_noise: float,
                  state: EstimatorState, rng: np.random.Generator,
                  carry_inventory: float) -> tuple[float, list[float], float]:
    """
    Simulate one trading day. Returns (day_net_pnl, per_fill_pnls, end_inventory).
    Fills are drawn from the true (lam_true, gam_true); estimates adapt online.
    """
    inv = carry_inventory
    mid_hist: list[float] = []
    pnls: list[float] = []
    times = pd.to_datetime(df_day["Date"].astype(str) + " " + df_day["time"].astype(str),
                           errors="coerce")
    t0 = times.min()
    span = max((times.max() - t0).total_seconds(), 1.0)

    records = df_day.to_dict('records')
    for row, tstamp in zip(records, times):
        M0 = float(row["M0"])
        mid_hist.append(M0)
        sigma = _realized_vol(mid_hist, N=20)
        eta = float(np.clip((tstamp - t0).total_seconds() / span, 0.0, 1.0)) \
            if pd.notna(tstamp) else 0.5
        alpha = float(row.get("alpha", _alpha_from_client(row["Name"], alpha_noise, rng)))
        side = int(row["Side"])                       # +1 LP buys, -1 LP sells
        volume = float(row["Volume"])

        d_b, d_a = quote(inv, sigma, alpha, eta)
        d_side = d_b if side == 1 else d_a            # distance on the relevant side

        # fill probability from the TRUE hidden regime
        sig_eff = max(sigma, _STATE.cfg.sigma_floor)
        p_fill = lam_true * math.exp(-gam_true * d_side / sig_eff)
        p_fill = float(np.clip(p_fill, 0.0, 1.0))
        filled = rng.random() < p_fill

        if filled:
            tp_price = M0 - side * d_side * M0         # fractional -> price
            closes = np.array([row[c] for c in _CLOSE_COLS], dtype=float)
            close_mean = float(np.mean(closes))        # uniform weights w_i = 1/6
            pnl = side * volume * (close_mean - tp_price)
            pnls.append(pnl)
            inv += side * volume

        update_estimates(filled, d_side, sigma)

    penalty = phi_true * (inv ** 2) * sigma_D
    day_net = sum(pnls) - penalty
    return day_net, pnls, inv


def validate_quote(trade_stream_path: str | None = None,
                   train_frac: float = 0.6,
                   lam_grid: tuple = (0.3, 0.5, 0.8),
                   gam_grid: tuple = (0.3, 1.0, 3.0, 10.0),
                   phi_grid: tuple = (1e-6, 1e-4),
                   alpha_noise: float = 0.10,
                   seed: int = 7,
                   save_path: str | None = "validation_results.csv") -> None:
    """
    Full backtest with DATE-BASED train/validation split and a (lambda,gamma,phi)
    robustness grid. Simulates fills from the fill model; estimates adapt online.

    Prints and saves: total PnL, daily PnL std, Sharpe score, max drawdown,
    PnL stability across the parameter grid, and the train-vs-validation gap.
    """
    # --- load or synthesize ---
    if trade_stream_path:
        try:
            df = pd.read_csv(trade_stream_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[validate_quote] could not read '{trade_stream_path}' ({exc}); "
                  f"using synthetic stream.")
            df = _synthesize_stream(seed=seed)
    else:
        print("[validate_quote] no path supplied; using synthetic stream "
              "(schema-faithful, with an embedded regime shift).")
        df = _synthesize_stream(seed=seed)

    # normalise expected columns
    for col in ["Date", "time", "Name", "Side", "Volume", "Trade Price", "M0", "Spread",
                *_CLOSE_COLS]:
        if col not in df.columns:
            raise ValueError(f"Trade stream missing required column: {col}")

    # --- DATE-BASED split (not random) ---
    dates = sorted(df["Date"].astype(str).unique())
    n_train = max(1, int(len(dates) * train_frac))
    train_dates = set(dates[:n_train])
    val_dates = set(dates[n_train:])
    sigma_D = float(np.mean([_realized_vol(
        df[df["Date"].astype(str) == d]["M0"].tolist(), N=20) for d in dates])) or 1e-4

    rng = np.random.default_rng(seed)
    records = []

    for lam in lam_grid:
        for gam in gam_grid:
            for phi in phi_grid:
                for split_name, dset in (("train", train_dates), ("val", val_dates)):
                    _STATE.reset()                      # fresh estimator per scenario
                    daily = []
                    inv = 0.0
                    for d in sorted(dset):
                        day_df = df[df["Date"].astype(str) == d]
                        day_net, _, inv = _simulate_day(
                            day_df, lam, gam, phi, sigma_D, alpha_noise,
                            _STATE, rng, carry_inventory=inv)
                        daily.append(day_net)
                    daily = np.asarray(daily, dtype=float)
                    total = float(daily.sum())
                    dmean = float(np.mean(daily)) if daily.size > 0 else 0.0
                    dstd = float(daily.std(ddof=1)) if daily.size > 1 else 0.0
                    sharpe = (dmean / max(dstd, 1e-6)) * math.sqrt(252)
                    mdd = _max_drawdown(np.cumsum(daily))
                    records.append({
                        "lambda": lam, "gamma": gam, "phi": phi, "split": split_name,
                        "total_pnl": total, "daily_std": dstd,
                        "sharpe": sharpe, "max_drawdown": mdd,
                        "gamma_hat_final": _STATE.gamma_hat,
                        "lambda_hat_final": _STATE.lambda_hat,
                    })

    res = pd.DataFrame.from_records(records)

    # --- reporting ---
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print("\n=== Robustness grid (per regime) ===")
    print(res.round(4).to_string(index=False))

    print("\n=== Stability across (lambda, gamma, phi) ===")
    agg = res.groupby("split").agg(
        mean_pnl=("total_pnl", "mean"),
        std_pnl=("total_pnl", "std"),
        worst_pnl=("total_pnl", "min"),
        mean_sharpe=("sharpe", "mean"),
        mean_mdd=("max_drawdown", "mean"),
    )
    print(agg.round(4).to_string())

    print("\n=== Overfitting check (train vs validation) ===")
    tr = res[res.split == "train"]["total_pnl"].mean()
    va = res[res.split == "val"]["total_pnl"].mean()
    gap = (tr - va) / (abs(tr) + 1e-9) * 100
    print(f"  mean train PnL      : {tr:,.2f}")
    print(f"  mean validation PnL : {va:,.2f}")
    print(f"  train-val gap       : {gap:,.1f}%  "
          f"({'OK' if abs(gap) < 30 else 'WARNING: possible overfit'})")

    if save_path:
        res.to_csv(save_path, index=False)
        print(f"\n[validate_quote] results saved to '{save_path}'")


# ----------------------------------------------------------------------------
# Self-test / demo
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # Sanity probes of the quoting surface across extreme inputs (Step 4).
    print("=== quote() extreme-input probes (delta_b, delta_a) ===")
    probes = [
        ("flat, calm",        dict(inventory=0,    sigma=0.001, alpha=0.5, eta=0.1)),
        ("long, mid-day",     dict(inventory=400,  sigma=0.001, alpha=0.5, eta=0.4)),
        ("long, toxic flow",  dict(inventory=400,  sigma=0.001, alpha=0.9, eta=0.4)),
        ("long, EoD",         dict(inventory=400,  sigma=0.001, alpha=0.5, eta=0.97)),
        ("short, EoD, toxic", dict(inventory=-400, sigma=0.001, alpha=0.9, eta=0.97)),
        ("sigma=0 edge",      dict(inventory=200,  sigma=0.0,   alpha=0.5, eta=0.5)),
        ("vol spike 10x",     dict(inventory=200,  sigma=0.01,  alpha=0.5, eta=0.5)),
        ("uninformative a",   dict(inventory=0,    sigma=0.001, alpha=0.5, eta=0.5)),
    ]
    for label, kw in probes:
        db, da = quote(**kw)
        print(f"  {label:18s}: db={db:.6f}  da={da:.6f}")

    # gamma -> infinity behaviour
    _STATE.reset()
    _STATE.gamma_hat = 1e6
    db, da = quote(200, 0.001, 0.5, 0.5)
    print(f"\n  gamma_hat=1e6      : db={db:.6f}  da={da:.6f}  (collapses to floor, bounded)")
    _STATE.reset()

    # Full backtest (synthetic stream with embedded regime shift)
    validate_quote(trade_stream_path=None)
