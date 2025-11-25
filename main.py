import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def main():
    try:
        df = pd.read_csv('401k_cleaned.csv')
    except FileNotFoundError:
        print("Error: 401k_cleaned.csv not found")
        return

    # Model Configuration
    outcome_var = 'tw'
    treatment_var = 'p401'

    # Features (controls)
    feature_cols = [
        'age', 'inc', 'fsize', 'educ', 'db', 'marr', 'male', 'twoearn',
        'e401', 'pira', 'hown'
    ]

    df_clean = df.dropna(subset=feature_cols + [outcome_var, treatment_var]).copy()

    X = df_clean[feature_cols + [treatment_var]]
    y = df_clean[outcome_var]

    # Train/Test Split
    test_size = 0.2
    random_state = 42

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    # Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=5, random_state=random_state)
    rf_model.fit(X_train, y_train)

    y_pred_test = rf_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)

    print(f"MSE: {mse:,.2f}")
    print(f"R2 Score: {r2:.4f}")

    # Treatment Effect Estimation (S-Learner)
    X_test_treated = X_test.copy()
    X_test_treated[treatment_var] = 1

    X_test_control = X_test.copy()
    X_test_control[treatment_var] = 0

    pred_treated = rf_model.predict(X_test_treated)
    pred_control = rf_model.predict(X_test_control)

    ite = pred_treated - pred_control
    ate = np.mean(ite)

    print(f"Estimated ATE: ${ate:,.2f}")

    # Replication Exercise
    try:
        df_full = pd.read_csv('401k.csv')
    except FileNotFoundError:
        print("Error: 401k.csv not found")
        return

    outcomes = ['net_tfa', 'net_nifa', 'tw']
    outcome_labels = ['Net Financial Assets', 'Net Non-401(k)', 'Total Wealth']

    controls_reg = [c for c in feature_cols if c != 'e401']
    instrument = 'e401'

    for out_var, label in zip(outcomes, outcome_labels):
        print(f"\nOutcome: {label}")

        # OLS
        X_ols = pd.concat([df_full[treatment_var], df_full[controls_reg]], axis=1)
        ols_model = LinearRegression()
        ols_model.fit(X_ols, df_full[out_var])
        ols_te = ols_model.coef_[0]
        print(f"  OLS: ${ols_te:,.0f}")

        # 2SLS
        X_stage1 = pd.concat([df_full[[instrument]], df_full[controls_reg]], axis=1)
        stage1_model = LinearRegression()
        stage1_model.fit(X_stage1, df_full[treatment_var])
        p401_hat = stage1_model.predict(X_stage1)

        X_stage2 = pd.concat([pd.DataFrame({'p401_hat': p401_hat}, index=df_full.index), df_full[controls_reg]], axis=1)
        stage2_model = LinearRegression()
        stage2_model.fit(X_stage2, df_full[out_var])
        iv_te = stage2_model.coef_[0]

        print(f"  2SLS: ${iv_te:,.0f}")

if __name__ == "__main__":
    main()
