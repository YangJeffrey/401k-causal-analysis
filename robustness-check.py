import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def main():
    try:
        df = pd.read_csv('401k_cleaned.csv')
    except FileNotFoundError:
        print("Error: 401k_cleaned.csv not found")
        return

    # Naive Model Configuration (without controls)
    outcome_var = 'tw'
    treatment_var = 'p401'

    df_clean = df.dropna(subset=[outcome_var, treatment_var]).copy()

    X = df_clean[[treatment_var]]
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

    print(f"Naive MSE: {mse:,.2f}")
    print(f"Naive R2 Score: {r2:.4f}")

    # Treatment Effect Estimation (S-Learner)
    X_test_treated = X_test.copy()
    X_test_treated[treatment_var] = 1

    X_test_control = X_test.copy()
    X_test_control[treatment_var] = 0

    pred_treated = rf_model.predict(X_test_treated)
    pred_control = rf_model.predict(X_test_control)

    ite = pred_treated - pred_control
    ate = np.mean(ite)

    print(f"Naive Estimated ATE: ${ate:,.2f}")


    # Check #2 - Restrict samples to those eligible for 401k
    df_eligible = df_clean[df_clean['e401'] == 1]

    # Features (controls) without 'e401'
    feature_cols = [
        'age', 'inc', 'fsize', 'educ', 'db', 'marr', 'male', 'twoearn',
         'pira', 'hown'
    ]

    x = df_eligible[feature_cols + [treatment_var]]
    Y = df_eligible[outcome_var]

    x_train, x_test, Y_train, Y_test = train_test_split(x, Y, test_size=test_size, random_state=random_state)

    # Random Forest Regressor
    rf_model2 = RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=5, random_state=random_state)
    rf_model2.fit(x_train, Y_train)

    y_pred = rf_model2.predict(x_test)
    eligible_mse = mean_squared_error(Y_test, y_pred)
    eligible_r2 = r2_score(Y_test, y_pred)

    print(f"MSE (eligibility-restricted sample): {eligible_mse:,.2f}")
    print(f"R2 Score (eligibility-restricted sample): {eligible_r2:.4f}")

    # Treatment Effect Estimation 
    X_treated = x_test.copy()
    X_treated[treatment_var] = 1

    X_control = x_test.copy()
    X_control[treatment_var] = 0

    pred_treated = rf_model2.predict(X_treated)
    pred_control = rf_model2.predict(X_control)

    ite = pred_treated - pred_control
    ate = np.mean(ite)

    print(f"Estimated ATE (eligibility-restricted sample): ${ate:,.2f}")

    #check covariate balance in eligible sample
    for var in feature_cols:
        treated_group = df_eligible[df_eligible[treatment_var] == 1][var]
        control_group = df_eligible[df_eligible[treatment_var] == 0][var]
        treated_mean = treated_group.mean()
        control_mean = control_group.mean()
        diff = treated_mean - control_mean
        print(f"Covariate: {var}, Treated Mean: {treated_mean:.2f}, Control Mean: {control_mean:.2f}, Difference: {diff:.2f}")


if __name__ == "__main__":
    main()
