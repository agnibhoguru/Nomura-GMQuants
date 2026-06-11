import pandas as pd
from typing import List

# Load the trade dataset
trades_df = pd.read_csv('trade_data.csv')


def adversity_profile(client: str, tau: List[int]) -> List[float]:
    """
    Parameters:
        client: Client identifier (single character or string)
        tau: List of horizons e.g. [5, 10, 15, 20, 25, 30]
    Returns:
        List of floats representing adversity percentage at each horizon
    """
    client_trades = trades_df[trades_df['Name'] == client]

    if client_trades.empty:
        raise ValueError(f"Unknown client: {client}")

    results = []
    for t in tau:
        col = f'M{t}'
        if col not in trades_df.columns:
            raise ValueError(f"Invalid horizon {t}: column {col} not found in trade data.")

        # Adverse trade condition: side * (M_tau - Trade Price) < 0
        adverse = (client_trades['Side'] * (client_trades[col] - client_trades['Trade Price'])) < 0
        pct = 100.0 * adverse.mean()
        results.append(round(pct, 4))

    return results


if __name__ == "__main__":
    clients = sorted(trades_df['Name'].unique())
    horizons = [5, 10, 15, 20, 25, 30]

    # Printing a formatted table to stdout
    header = f"{'client':<10}" + "".join(f"  tau={t:<5}" for t in horizons)
    print(header)
    print("-" * len(header))

    rows = []
    for c in clients:
        profile = adversity_profile(c, horizons)
        row_str = f"{c:<10}" + "".join(f"  {val:>7.2f}" for val in profile)
        print(row_str)
        rows.append([c] + profile)

    # Saving to local CSV
    out_df = pd.DataFrame(rows, columns=['client'] + [f'tau={t}' for t in horizons])
    out_df.to_csv('task1_results.csv', index=False)
    print("\nResults saved to task1_results.csv")

