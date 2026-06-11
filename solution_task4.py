import sys
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import the code from Task 3
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'Task 3')))
import final_submission as fs

def optimal_threshold(
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    tau: int,
    model,
    client_specific: bool = False,
    thetas: np.ndarray = np.linspace(0, 1, 101)
) -> dict:
    """
    Returns:
        Dictionary with keys:
            'theta': float or Dict[str, float]
                Global threshold, or {client: threshold}
            'validation_pnl': float
                PnL at optimal threshold on validation set
            'test_pnl': float
                PnL at optimal threshold on test set
    """
    # 1. Predict probabilities
    # We must only evaluate on rows where targets/features aren't NaN
    col = f"is_adverse_{tau}"
    mask_val = df_val[col].notna() & df_val[fs.FEATURE_NAMES].notna().all(axis=1)
    mask_test = df_test[col].notna() & df_test[fs.FEATURE_NAMES].notna().all(axis=1)
    
    val_clean = df_val[mask_val].copy()
    test_clean = df_test[mask_test].copy()
    
    X_val = val_clean[fs.FEATURE_NAMES].astype(np.float32)
    X_test = test_clean[fs.FEATURE_NAMES].astype(np.float32)
    
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]
    
    # 2. Actual PnL if retained (Internalized)
    # LP PnL is Side * Volume * (M_tau - Trade Price) where Side=1 means LP buys
    pnl_val = val_clean["Side"] * val_clean["Volume"] * (val_clean[f"M{tau}"] - val_clean["Trade Price"])
    pnl_test = test_clean["Side"] * test_clean["Volume"] * (test_clean[f"M{tau}"] - test_clean["Trade Price"])
    
    if not client_specific:
        # Global optimal theta
        best_theta = 0.0
        best_val_pnl = -np.inf
        for theta in thetas:
            # Keep trade (internalize) if p_val <= theta
            val_pnl = np.sum(pnl_val[p_val <= theta])
            if val_pnl > best_val_pnl:
                best_val_pnl = val_pnl
                best_theta = theta
                
        test_pnl = np.sum(pnl_test[p_test <= best_theta])
        return {
            'theta': float(best_theta),
            'validation_pnl': float(best_val_pnl),
            'test_pnl': float(test_pnl)
        }
    else:
        # Client-specific optimal theta
        best_thetas = {}
        total_val_pnl = 0.0
        total_test_pnl = 0.0
        
        clients = val_clean["Name"].unique()
        for client in clients:
            c_mask_val = val_clean["Name"] == client
            c_mask_test = test_clean["Name"] == client
            
            pnl_val_c = pnl_val[c_mask_val].values
            p_val_c = p_val[c_mask_val]
            
            pnl_test_c = pnl_test[c_mask_test].values
            p_test_c = p_test[c_mask_test]
            
            best_theta_c = 0.0
            best_val_pnl_c = -np.inf
            
            for theta in thetas:
                val_pnl_c = np.sum(pnl_val_c[p_val_c <= theta])
                if val_pnl_c > best_val_pnl_c:
                    best_val_pnl_c = val_pnl_c
                    best_theta_c = theta
                    
            best_thetas[client] = float(best_theta_c)
            total_val_pnl += best_val_pnl_c
            total_test_pnl += np.sum(pnl_test_c[p_test_c <= best_theta_c])
            
        return {
            'theta': best_thetas,
            'validation_pnl': float(total_val_pnl),
            'test_pnl': float(total_test_pnl)
        }


def plot_pnl_vs_theta(
    df_val: pd.DataFrame,
    tau: int,
    model,
    thetas: np.ndarray = np.linspace(0, 1, 101)
) -> None:
    """
    Plots PnL_validation(theta) for theta in [0, 1].
    Saves figure to 'pnl_vs_theta.png'.
    """
    col = f"is_adverse_{tau}"
    mask_val = df_val[col].notna() & df_val[fs.FEATURE_NAMES].notna().all(axis=1)
    val_clean = df_val[mask_val].copy()
    
    X_val = val_clean[fs.FEATURE_NAMES].astype(np.float32)
    p_val = model.predict_proba(X_val)[:, 1]
    pnl_val = val_clean["Side"] * val_clean["Volume"] * (val_clean[f"M{tau}"] - val_clean["Trade Price"])
    
    pnls = []
    for theta in thetas:
        pnls.append(np.sum(pnl_val[p_val <= theta]))
        
    plt.figure(figsize=(8, 5))
    plt.plot(thetas, pnls, label=f'Validation PnL ($\\tau={tau}$)', color='royalblue', linewidth=2)
    
    opt_idx = np.argmax(pnls)
    opt_theta = thetas[opt_idx]
    opt_pnl = pnls[opt_idx]
    
    plt.axvline(opt_theta, color='red', linestyle='--', label=f'Optimal $\\theta^*$ = {opt_theta:.2f}')
    plt.plot(opt_theta, opt_pnl, 'ro')
    
    plt.xlabel('Externalization Threshold $\\theta$')
    plt.ylabel('Validation PnL')
    plt.title(f'Validation PnL vs Externalization Threshold ($\\tau={tau}$)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'pnl_vs_theta_tau{tau}.png')
    
    # Save a global one just in case
    if tau == 30: 
        plt.savefig('pnl_vs_theta.png')
        
    plt.close()


def generate_task4_results():
    print("Loading data...")
    csv_path = os.path.join(os.path.dirname(__file__), '..', 'Task 3', 'trade_data.csv')
    df = fs.load_and_prepare(csv_path)
    df = fs.make_targets(df)
    df = fs.engineer_features(df)
    train_df, val_df, test_df = fs.chronological_split(df)
    
    print("Loading models...")
    models_path = os.path.join(os.path.dirname(__file__), '..', 'Task 3', 'task3_lgbm_models.pkl')
    models = fs.load_models(models_path)
    
    rows = []
    
    print("\n--- Global Thresholds ---")
    for tau in fs.HORIZONS:
        res = optimal_threshold(val_df, test_df, tau, models[tau], client_specific=False)
        print(f"Tau={tau:>2} | Opt Theta: {res['theta']:>4.2f} | Val PnL: {res['validation_pnl']:>10.1f} | Test PnL: {res['test_pnl']:>10.1f}")
        plot_pnl_vs_theta(val_df, tau, models[tau])
        
    print("\n--- Client-Specific Thresholds ---")
    global_val_pnl = 0
    client_val_pnl = 0
    global_test_pnl = 0
    client_test_pnl = 0
    
    for tau in fs.HORIZONS:
        # Global
        res_g = optimal_threshold(val_df, test_df, tau, models[tau], client_specific=False)
        global_val_pnl += res_g['validation_pnl']
        global_test_pnl += res_g['test_pnl']
        
        # Client specific
        res_c = optimal_threshold(val_df, test_df, tau, models[tau], client_specific=True)
        client_val_pnl += res_c['validation_pnl']
        client_test_pnl += res_c['test_pnl']
        
        # We need to compute per-client test PnL to populate the CSV exactly
        col = f"is_adverse_{tau}"
        mask_test = test_df[col].notna() & test_df[fs.FEATURE_NAMES].notna().all(axis=1)
        test_clean = test_df[mask_test].copy()
        
        X_test = test_clean[fs.FEATURE_NAMES].astype(np.float32)
        p_test = models[tau].predict_proba(X_test)[:, 1]
        pnl_test = test_clean["Side"] * test_clean["Volume"] * (test_clean[f"M{tau}"] - test_clean["Trade Price"])
        
        for client, theta_star in res_c['theta'].items():
            c_mask = test_clean["Name"] == client
            final_pnl = np.sum(pnl_test[c_mask][p_test[c_mask] <= theta_star])
            rows.append({
                'client': client,
                'tau': tau,
                'theta_star': theta_star,
                'final_pnl': final_pnl
            })
            
    print(f"\nSum of Max Val PnL (Global): {global_val_pnl:,.1f}")
    print(f"Sum of Max Val PnL (Client-Specific): {client_val_pnl:,.1f}")
    print(f"Sum of Test PnL (Global): {global_test_pnl:,.1f}")
    print(f"Sum of Test PnL (Client-Specific): {client_test_pnl:,.1f}")
    
    df_results = pd.DataFrame(rows)
    df_results = df_results.sort_values(['client', 'tau']).reset_index(drop=True)
    df_results.to_csv('task4_results.csv', index=False)
    print("\nSaved 'task4_results.csv'")

if __name__ == '__main__':
    generate_task4_results()
