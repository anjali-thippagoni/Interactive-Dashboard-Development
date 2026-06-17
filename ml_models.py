import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def train_forecast_model(df_txns, forecast_horizon=30, model_type="Ridge"):
    """
    Aggregates transactions daily and forecasts future sales/revenue.
    Uses a hybrid approach:
      1. Fit a linear trend line on sales using the date sequence.
      2. Compute residuals (actual sales - trend).
      3. Train the selected model (Ridge or Random Forest) on features
         (month, day of week, day of year) to capture seasonality.
      4. Extrapolate trend + predict seasonality for the future horizon.
    Returns:
      - df_historical: DataFrame containing Date, Actual Sales, Fitted Sales
      - df_forecast: DataFrame containing Date, Forecasted Sales, Lower Bound, Upper Bound
      - metrics: Dict with R2, MAE
    """
    # 1. Aggregate Daily Sales
    daily_sales = df_txns.groupby("Order Date")["Sales"].sum().reset_index()
    daily_sales.columns = ["Date", "Sales"]
    daily_sales = daily_sales.sort_values("Date").reset_index(drop=True)
    
    if len(daily_sales) < 30:
        # Not enough data for meaningful machine learning forecast
        raise ValueError("At least 30 days of sales data are required to run the forecasting model.")
        
    # Create time index
    daily_sales["TimeIndex"] = np.arange(len(daily_sales))
    daily_sales["Month"] = daily_sales["Date"].dt.month.astype(str)
    daily_sales["DayOfWeek"] = daily_sales["Date"].dt.dayofweek.astype(str)
    daily_sales["DayOfYear"] = daily_sales["Date"].dt.dayofyear
    
    # 2. Fit Trend Line (Linear Regression)
    # Using Ridge regression for the trend index to keep it stable
    trend_model = Ridge()
    trend_model.fit(daily_sales[["TimeIndex"]], daily_sales["Sales"])
    daily_sales["Trend"] = trend_model.predict(daily_sales[["TimeIndex"]])
    
    # Compute residuals
    daily_sales["Residuals"] = daily_sales["Sales"] - daily_sales["Trend"]
    
    # 3. Features and Seasonality Modeling
    feature_cols = ["Month", "DayOfWeek", "DayOfYear"]
    X = daily_sales[feature_cols]
    y = daily_sales["Residuals"]
    
    # Preprocessor for categorical variables
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Month", "DayOfWeek"]),
            ("num", "passthrough", ["DayOfYear"])
        ]
    )
    
    # Define machine learning model pipelines
    if model_type == "Random Forest":
        seasonal_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=6)
    else: # Default Ridge
        seasonal_model = Ridge(alpha=1.0)
        
    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", seasonal_model)
    ])
    
    # Train/Test Split (last 20% for evaluation)
    split_idx = int(len(daily_sales) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Fit seasonal model on train set to compute evaluation metrics
    model_pipeline.fit(X_train, y_train)
    pred_res_test = model_pipeline.predict(X_test)
    
    # Calculate fitted sales (trend + predicted seasonal residuals)
    fitted_residuals_test = pred_res_test
    fitted_sales_test = daily_sales.loc[split_idx:, "Trend"] + fitted_residuals_test
    actual_sales_test = daily_sales.loc[split_idx:, "Sales"]
    
    r2 = r2_score(actual_sales_test, fitted_sales_test)
    mae = mean_absolute_error(actual_sales_test, fitted_sales_test)
    
    # Re-train model on full dataset for the actual future forecast
    model_pipeline.fit(X, y)
    daily_sales["FittedResiduals"] = model_pipeline.predict(X)
    daily_sales["FittedSales"] = daily_sales["Trend"] + daily_sales["FittedResiduals"]
    # Ensure sales are non-negative
    daily_sales["FittedSales"] = daily_sales["FittedSales"].clip(lower=0)
    
    # 4. Generate Future Horizon Dates
    last_date = daily_sales["Date"].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, forecast_horizon + 1)]
    
    df_forecast = pd.DataFrame({"Date": future_dates})
    df_forecast["TimeIndex"] = len(daily_sales) + np.arange(forecast_horizon)
    df_forecast["Month"] = df_forecast["Date"].dt.month.astype(str)
    df_forecast["DayOfWeek"] = df_forecast["Date"].dt.dayofweek.astype(str)
    df_forecast["DayOfYear"] = df_forecast["Date"].dt.dayofyear
    
    # Predict future trend & future seasonal residual
    future_trend = trend_model.predict(df_forecast[["TimeIndex"]])
    future_residual = model_pipeline.predict(df_forecast[feature_cols])
    
    forecasted_sales = future_trend + future_residual
    forecasted_sales = np.clip(forecasted_sales, 0, None)
    
    df_forecast["Forecast"] = forecasted_sales
    
    # Calculate simple historical residual standard deviation for confidence intervals
    residual_std = daily_sales["Residuals"].std()
    
    # 95% Confidence interval (1.96 standard deviations)
    # The uncertainty grows slightly as we go further into the future
    uncertainty_growth = 1.0 + (np.arange(forecast_horizon) / forecast_horizon) * 0.5
    df_forecast["LowerBound"] = np.clip(forecasted_sales - 1.96 * residual_std * uncertainty_growth, 0, None)
    df_forecast["UpperBound"] = forecasted_sales + 1.96 * residual_std * uncertainty_growth
    
    # Clean output dfs
    df_historical_out = daily_sales[["Date", "Sales", "FittedSales"]].copy()
    df_forecast_out = df_forecast[["Date", "Forecast", "LowerBound", "UpperBound"]].copy()
    
    metrics = {
        "R2": r2,
        "MAE": mae,
        "AvgDailySales": daily_sales["Sales"].mean(),
        "Model": model_type
    }
    
    return df_historical_out, df_forecast_out, metrics

def detect_anomalies(df_txns, sensitivity=1.5, method="IQR"):
    """
    Aggregates sales daily and detects performance anomalies.
    Returns a dataframe of dates, sales, profits, is_anomaly (boolean), and details.
    """
    daily_metrics = df_txns.groupby("Order Date").agg({
        "Sales": "sum",
        "Profit": "sum",
        "Order ID": "count"
    }).reset_index()
    daily_metrics.columns = ["Date", "Sales", "Profit", "Orders"]
    daily_metrics = daily_metrics.sort_values("Date").reset_index(drop=True)
    
    if len(daily_metrics) < 10:
        daily_metrics["IsAnomaly"] = False
        daily_metrics["Details"] = "Insufficient data"
        return daily_metrics
        
    daily_metrics["IsAnomaly"] = False
    daily_metrics["Details"] = ""
    
    if method == "Isolation Forest":
        # Multi-dimensional anomaly detection
        # Sensitivity adjusts contamination rate
        contamination = np.clip(0.01 * sensitivity, 0.01, 0.20)
        clf = IsolationForest(contamination=contamination, random_state=42)
        
        # Fit on log-scaled Sales and Profit to compress scale differences
        X = np.log1p(daily_metrics[["Sales", "Profit"]])
        clf.fit(X)
        preds = clf.predict(X)
        
        daily_metrics["IsAnomaly"] = preds == -1
        # Populate details based on whether it's an upper or lower anomaly
        sales_median = daily_metrics["Sales"].median()
        profit_median = daily_metrics["Profit"].median()
        
        details = []
        for idx, row in daily_metrics.iterrows():
            if row["IsAnomaly"]:
                if row["Sales"] > sales_median * 1.8:
                    details.append("Outlier High Sales")
                elif row["Sales"] < sales_median * 0.4:
                    details.append("Outlier Low Sales")
                elif row["Profit"] < 0:
                    details.append("Unusual Profit Deficit")
                else:
                    details.append("Unusual Trade Pattern")
            else:
                details.append("")
        daily_metrics["Details"] = details
        
    else: # IQR Method (Default)
        # We calculate outlier limits for Sales and Profit individually
        for col in ["Sales", "Profit"]:
            q1 = daily_metrics[col].quantile(0.25)
            q3 = daily_metrics[col].quantile(0.75)
            iqr = q3 - q1
            
            lower_bound = q1 - sensitivity * iqr
            upper_bound = q3 + sensitivity * iqr
            
            outlier_high = daily_metrics[col] > upper_bound
            outlier_low = daily_metrics[col] < lower_bound
            
            for idx in daily_metrics[outlier_high].index:
                daily_metrics.at[idx, "IsAnomaly"] = True
                curr_det = daily_metrics.at[idx, "Details"]
                daily_metrics.at[idx, "Details"] = f"High {col}" if not curr_det else f"{curr_det} & High {col}"
                
            for idx in daily_metrics[outlier_low].index:
                daily_metrics.at[idx, "IsAnomaly"] = True
                curr_det = daily_metrics.at[idx, "Details"]
                daily_metrics.at[idx, "Details"] = f"Low {col}" if not curr_det else f"{curr_det} & Low {col}"
                
    # Filter only anomalies
    return daily_metrics
