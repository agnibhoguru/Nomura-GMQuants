import pandas as pd
import numpy as np
from typing import List

# Load data once at module level
_df = pd.read_csv('trade_data.csv')


def expected_pnl(client: str, tau: List[int]) -> dict:
    """
    Parameters:
        client: Client identifier (single character or string)
        tau: List of horizons e.g. [5, 10, 15, 20, 25, 30]

    Returns:
        Dictionary with keys:
            'per_horizon': List[float]
                Expected PnL per trade at each tau
                (Corollary 1, eq. 5)
            'aggregate': float
                Expected Aggregate PnL per trade
                (Corollary 2, eq. 6)
    """
    client_df = _df[_df['Name'] == client]

    if client_df.empty:
        raise ValueError(f"Client '{client}' not found in dataset.")

    per_horizon = []
    for t in tau:
        col = f'M{t}'
        if col not in _df.columns:
            raise ValueError(f"Column '{col}' not found. Valid tau values: 5,10,15,20,25,30.")

        # PnL per trade at tau (eq. 5): side * V * (M_tau - TP)
        pnl_at_tau = client_df['Side'] * client_df['Volume'] * (client_df[col] - client_df['Trade Price'])

        # Expected PnL = sample average across all trades
        per_horizon.append(round(float(pnl_at_tau.mean()), 6))

    # Aggregate PnL (eq. 6): average PnL uniformly across all 6 tau values per trade
    # For each trade: aggregate_pnl = side * V * mean_over_tau(M_tau - TP)
    tau_cols = [f'M{t}' for t in tau]
    mean_mid = client_df[tau_cols].mean(axis=1)  # average mid across tau for each trade
    aggregate_pnl_per_trade = client_df['Side'] * client_df['Volume'] * (mean_mid - client_df['Trade Price'])
    aggregate = round(float(aggregate_pnl_per_trade.mean()), 6)

    return {
        'per_horizon': per_horizon,
        'aggregate': aggregate
    }


def classify_client(client: str) -> str:
    """
    Parameters:
        client: Client identifier

    Returns:
        'profitable' or 'costly'
        Based on the aggregate expected PnL (eq. 6)
    """
    tau = [5, 10, 15, 20, 25, 30]
    result = expected_pnl(client, tau)

    if result['aggregate'] >= 0:
        return 'profitable'
    else:
        return 'costly'


def min_half_spread(client: str) -> float:
    """
    Parameters:
        client: Client identifier

    Returns:
        Minimum half-spread delta* (in data units) such that
        expected aggregate PnL (eq. 6) >= 0

    Derivation:
        When LP quotes at M0 +/- delta instead of mid, the trade price
        becomes TP' = TP - side * delta (LP always quotes delta away from
        mid in their favour: if LP sells, ask = M0 + delta so TP is higher;
        if LP buys, bid = M0 - delta so TP is lower).

        Adjusted PnL per trade = side * V * (mean_M_tau - (TP - side * delta))
                                = side * V * (mean_M_tau - TP) + side * V * side * delta
                                = side * V * (mean_M_tau - TP) + V * delta

        Expected aggregate PnL with delta =
            E[side * V * (mean_M_tau - TP)] + delta * E[V]

        Setting this >= 0 and solving for delta:
            delta* = max(0, -E[side * V * (mean_M_tau - TP)] / E[V])
                   = max(0, -aggregate_pnl / mean_volume)
    """
    client_df = _df[_df['Name'] == client]

    if client_df.empty:
        raise ValueError(f"Client '{client}' not found in dataset.")

    tau = [5, 10, 15, 20, 25, 30]
    tau_cols = [f'M{t}' for t in tau]

    mean_mid = client_df[tau_cols].mean(axis=1)
    aggregate_pnl_per_trade = client_df['Side'] * client_df['Volume'] * (mean_mid - client_df['Trade Price'])

    # delta* = max(0, -E[agg_pnl_per_trade] / E[V])
    mean_agg_pnl = aggregate_pnl_per_trade.mean()
    mean_volume = client_df['Volume'].mean()

    delta_star = max(0.0, float(-mean_agg_pnl / mean_volume))

    return round(delta_star, 6)


if __name__ == "__main__":
    clients = sorted(_df['Name'].unique())
    tau_list = [5, 10, 15, 20, 25, 30]

    # Print and collect results
    header = f"{'client':<10}" + "".join(f"  tau={t:>2}" for t in tau_list) + "   agg_pnl     delta*"
    print(header)
    print("-" * 80)

    rows = []
    for c in clients:
        result = expected_pnl(c, tau_list)
        classification = classify_client(c)
        delta = min_half_spread(c)

        row_vals = result['per_horizon']
        agg = result['aggregate']

        print(f"{c:<10}", end="")
        for val in row_vals:
            print(f"  {val:>8.4f}", end="")
        print(f"  {agg:>10.4f}  {delta:>10.6f}  [{classification}]")

        rows.append([c] + row_vals + [agg, delta])

    # Save CSV
    cols = ['client'] + [f'tau={t}' for t in tau_list] + ['agg_pnl', 'delta*']
    results_df = pd.DataFrame(rows, columns=cols)
    results_df.to_csv('task2_results.csv', index=False)
    print("\nSaved to task2_results.csv")

