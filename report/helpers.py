import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Stratified 80/20 train-test split by country
def split_data(data):
    return train_test_split(data, test_size=0.2, random_state=42, stratify=data["cntry"])


# Shared predictor list for tree-based models; country is one-hot encoded later
features = ["hinctnta", "female", "agea", "eisced", "health", "cntry"]
def prepare_features(train_df, test_df, features=features):
    X_train = pd.get_dummies(train_df[features], columns=["cntry"], drop_first=True)
    X_test = pd.get_dummies(test_df[features], columns=["cntry"], drop_first=True)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    y_train = train_df["stflife"]
    y_test = test_df["stflife"]
    return X_train, X_test, y_train, y_test


# Compute prediction performance: MAE, MSE, RMSE, and R2
def model_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred)
    }


# Adjusted predictions by income and gender
def adjusted_curve(model, data, model_type, gender, decile, features=features, train_columns=None):
    tmp = data.copy()
    tmp["female"] = gender
    tmp["hinctnta"] = float(decile)
    if model_type == "ols":
        pred = model.predict(tmp)
    else:
        if train_columns is None:
            raise ValueError("train_columns is required for tree models")
        X_tmp = pd.get_dummies(tmp[features], columns=["cntry"], drop_first=True)
        X_tmp = X_tmp.reindex(columns=train_columns, fill_value=0)
        pred = model.predict(X_tmp)
    return np.mean(pred)


# HC3 robust SEs, t-test, p-value, and 95% CI for the M1 interaction
def m1_interaction_stats(model):
    robust = model.get_robustcov_results(cov_type="HC3")
    idx = model.model.exog_names.index("hinctnta:female")
    ci = robust.conf_int(alpha=0.05)[idx]
    return {
        "Coefficient": robust.params[idx],
        "HC3_SE": robust.bse[idx],
        "T_Statistic": robust.tvalues[idx],
        "P_Value": robust.pvalues[idx],
        "CI_Lower": ci[0],
        "CI_Upper": ci[1]
    }


# Joint HC3-robust Wald F-test for all M2 income-category × gender interactions
def joint_wald_m2(model):
    robust = model.get_robustcov_results(cov_type="HC3")
    names = model.model.exog_names
    interactions = [
        n for n in names
        if "C(hinctnta)" in n and ":female" in n
    ]
    R = np.zeros((len(interactions), len(names)))
    for i, n in enumerate(interactions):
        R[i, names.index(n)] = 1
    result = robust.wald_test(R, use_f=True, scalar=True)
    return {
        "Number_of_Restrictions": len(interactions),
        "F_Statistic": np.asarray(result.statistic).item(),
        "P_Value": np.asarray(result.pvalue).item()
    }