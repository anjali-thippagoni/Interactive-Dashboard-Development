import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def load_data_file(file_path_or_buffer, file_type="csv", sheet_name=None):
    """
    Loads data from CSV or Excel file.
    Supports file paths or file-like objects (e.g., from Streamlit uploader).
    """
    if file_type == "csv":
        try:
            return pd.read_csv(file_path_or_buffer)
        except Exception as e:
            raise ValueError(f"Error reading CSV file: {str(e)}")
    elif file_type in ["xlsx", "xls"]:
        try:
            # If sheet_name is None, let pandas load the first sheet
            # If openpyxl is used, ExcelWriter works
            return pd.read_excel(file_path_or_buffer, sheet_name=sheet_name, engine="openpyxl")
        except Exception as e:
            raise ValueError(f"Error reading Excel file: {str(e)}")
    else:
        raise ValueError(f"Unsupported file type: {file_type}")

def validate_and_clean_transactions(df):
    """
    Validates and cleans the transactions dataframe.
    Maps column names to standard schema if close matches are found.
    Standard Columns:
      - Order ID
      - Order Date (datetime)
      - Customer ID
      - Customer Segment
      - Region
      - Product Category
      - Product Name
      - Quantity (int)
      - Unit Price (float)
      - Unit Cost (float)
      - Discount (float)
      - Sales (float)
      - Profit (float)
    """
    df = df.copy()
    
    # 1. Column Mapping (case-insensitive and whitespace-flexible mapping)
    standard_columns = {
        "Order ID": ["order id", "order_id", "orderid", "id", "transaction id", "txn id"],
        "Order Date": ["order date", "order_date", "date", "txn date", "transaction date", "time"],
        "Customer ID": ["customer id", "customer_id", "customerid", "cust id", "customer"],
        "Customer Segment": ["customer segment", "customer_segment", "segment", "cust segment", "client segment"],
        "Region": ["region", "location", "territory", "zone", "area"],
        "Product Category": ["product category", "product_category", "category", "prod category", "dept"],
        "Product Name": ["product name", "product_name", "product", "item name", "item"],
        "Quantity": ["quantity", "qty", "units", "items count"],
        "Unit Price": ["unit price", "unit_price", "price", "rate"],
        "Unit Cost": ["unit cost", "unit_cost", "cost", "cogs"],
        "Discount": ["discount", "disc", "discount rate"],
        "Sales": ["sales", "revenue", "turnover", "amount", "sales amount"],
        "Profit": ["profit", "margin amount", "earnings", "net profit"]
    }
    
    mapped_cols = {}
    for std_name, aliases in standard_columns.items():
        found = False
        for col in df.columns:
            if col.lower().strip() == std_name.lower() or col.lower().strip() in aliases:
                mapped_cols[col] = std_name
                found = True
                break
        if not found:
            # If column is not found, we will check later in validation
            pass
            
    df = df.rename(columns=mapped_cols)
    
    # 2. Check for missing critical columns
    critical_cols = ["Order Date", "Sales"]
    missing_critical = [col for col in critical_cols if col not in df.columns]
    if missing_critical:
        raise ValueError(f"Missing critical columns: {', '.join(missing_critical)}. Unable to process transactions.")
        
    # Set default values for missing secondary columns if they can be calculated
    if "Quantity" not in df.columns:
        df["Quantity"] = 1
    if "Unit Price" not in df.columns:
        if "Sales" in df.columns:
            df["Unit Price"] = df["Sales"] / df["Quantity"]
        else:
            df["Unit Price"] = 0.0
    if "Unit Cost" not in df.columns:
        df["Unit Cost"] = df["Unit Price"] * 0.6 # Default 60% cost
    if "Discount" not in df.columns:
        df["Discount"] = 0.0
    if "Sales" not in df.columns and "Unit Price" in df.columns:
        df["Sales"] = df["Quantity"] * df["Unit Price"] * (1 - df["Discount"])
    if "Profit" not in df.columns:
        if "Sales" in df.columns and "Unit Cost" in df.columns:
            df["Profit"] = df["Sales"] - (df["Quantity"] * df["Unit Cost"])
        else:
            df["Profit"] = df["Sales"] * 0.4 # Default 40% profit margin
            
    # Fill remaining columns with placeholders if missing
    if "Customer ID" not in df.columns:
        df["Customer ID"] = "CUST-GENERIC"
    if "Customer Segment" not in df.columns:
        df["Customer Segment"] = "Standard"
    if "Region" not in df.columns:
        df["Region"] = "Global"
    if "Product Category" not in df.columns:
        df["Product Category"] = "General"
    if "Product Name" not in df.columns:
        df["Product Name"] = "Generic Product"
    if "Order ID" not in df.columns:
        df["Order ID"] = [f"ORD-GEN-{i}" for i in range(len(df))]
        
    # 3. Data Cleaning and Conversions
    # Handle dates
    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df = df.dropna(subset=["Order Date"])
    df = df.sort_values("Order Date")
    
    # Handle numerics
    numeric_cols = ["Quantity", "Unit Price", "Unit Cost", "Discount", "Sales", "Profit"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        
    # Convert types
    df["Quantity"] = df["Quantity"].astype(int)
    df["Unit Price"] = df["Unit Price"].astype(float)
    df["Unit Cost"] = df["Unit Cost"].astype(float)
    df["Discount"] = df["Discount"].astype(float)
    df["Sales"] = df["Sales"].astype(float)
    df["Profit"] = df["Profit"].astype(float)
    
    return df

def validate_and_clean_traffic(df):
    """
    Validates and cleans the daily metrics / website traffic dataframe.
    Standard Columns:
      - Date (datetime)
      - Region
      - Customer Segment
      - Visitors (int)
      - Marketing Spend (float)
    """
    df = df.copy()
    
    # Column Mapping
    standard_columns = {
        "Date": ["date", "day", "traffic date", "timestamp"],
        "Region": ["region", "location", "territory", "zone", "area"],
        "Customer Segment": ["customer segment", "customer_segment", "segment", "cust segment", "client segment"],
        "Visitors": ["visitors", "traffic", "sessions", "clicks", "users", "visitor count"],
        "Marketing Spend": ["marketing spend", "marketing_spend", "spend", "cost", "ads spend", "budget"]
    }
    
    mapped_cols = {}
    for std_name, aliases in standard_columns.items():
        found = False
        for col in df.columns:
            if col.lower().strip() == std_name.lower() or col.lower().strip() in aliases:
                mapped_cols[col] = std_name
                found = True
                break
                
    df = df.rename(columns=mapped_cols)
    
    # Ensure critical Date column
    if "Date" not in df.columns:
        raise ValueError("Missing critical column 'Date' in daily metrics dataset.")
        
    # Fill standard columns if missing
    if "Region" not in df.columns:
        df["Region"] = "Global"
    if "Customer Segment" not in df.columns:
        df["Customer Segment"] = "Standard"
    if "Visitors" not in df.columns:
        df["Visitors"] = 100 # placeholder
    if "Marketing Spend" not in df.columns:
        df["Marketing Spend"] = 0.0
        
    # Clean and convert types
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df["Visitors"] = pd.to_numeric(df["Visitors"], errors="coerce").fillna(0).astype(int)
    df["Marketing Spend"] = pd.to_numeric(df["Marketing Spend"], errors="coerce").fillna(0.0).astype(float)
    
    return df

def calculate_kpis(df_txns, df_traffic=None, prior_df_txns=None, prior_df_traffic=None):
    """
    Calculates summary KPIs and comparisons with prior period or benchmarks.
    KPIs:
      - Total Revenue
      - MoM Sales Growth % (or Growth against prior period)
      - Profit Margin %
      - Customer Count
      - Conversion Rate % (if df_traffic is provided)
    """
    # Current period metrics
    revenue = df_txns["Sales"].sum() if len(df_txns) > 0 else 0.0
    profit = df_txns["Profit"].sum() if len(df_txns) > 0 else 0.0
    margin = (profit / revenue * 100) if revenue > 0 else 0.0
    customers = df_txns["Customer ID"].nunique() if len(df_txns) > 0 else 0
    orders = df_txns["Order ID"].nunique() if len(df_txns) > 0 else 0
    
    visitors = 0
    conv_rate = 0.0
    spend = 0.0
    
    if df_traffic is not None and len(df_traffic) > 0:
        visitors = df_traffic["Visitors"].sum()
        spend = df_traffic["Marketing Spend"].sum()
        conv_rate = (orders / visitors * 100) if visitors > 0 else 0.0
        
    # Prior period metrics (for delta calculation)
    prior_revenue = 0.0
    prior_margin = 0.0
    prior_customers = 0
    prior_conv_rate = 0.0
    
    if prior_df_txns is not None and len(prior_df_txns) > 0:
        prior_revenue = prior_df_txns["Sales"].sum()
        prior_profit = prior_df_txns["Profit"].sum()
        prior_margin = (prior_profit / prior_revenue * 100) if prior_revenue > 0 else 0.0
        prior_customers = prior_df_txns["Customer ID"].nunique()
        prior_orders = prior_df_txns["Order ID"].nunique()
        
        if prior_df_traffic is not None and len(prior_df_traffic) > 0:
            prior_visitors = prior_df_traffic["Visitors"].sum()
            prior_conv_rate = (prior_orders / prior_visitors * 100) if prior_visitors > 0 else 0.0
            
    # Calculate deltas (percentage growth)
    rev_delta = ((revenue - prior_revenue) / prior_revenue * 100) if prior_revenue > 0 else None
    margin_delta = (margin - prior_margin) if prior_revenue > 0 else None # Absolute point difference
    cust_delta = ((customers - prior_customers) / prior_customers * 100) if prior_customers > 0 else None
    conv_delta = (conv_rate - prior_conv_rate) if prior_conv_rate > 0 else None # Absolute point difference
    
    # Growth calculation: Sales Growth MoM (if multiple months are available)
    # Or just return period-over-period growth as the primary delta
    
    return {
        "revenue": revenue,
        "revenue_delta": rev_delta,
        "profit": profit,
        "margin": margin,
        "margin_delta": margin_delta,
        "customers": customers,
        "customers_delta": cust_delta,
        "orders": orders,
        "visitors": visitors,
        "spend": spend,
        "conv_rate": conv_rate,
        "conv_rate_delta": conv_delta
    }

def format_value(value, value_type="currency"):
    """
    Formats raw metrics into clean human-readable text.
    Types: currency, percent, integer, decimal
    """
    if value is None:
        return "N/A"
        
    if value_type == "currency":
        if value >= 1_000_000:
            return f"${value / 1_000_000:.2f}M"
        elif value >= 1_000:
            return f"${value / 1_000:.1f}K"
        else:
            return f"${value:.2f}"
            
    elif value_type == "percent":
        return f"{value:.2f}%"
        
    elif value_type == "integer":
        if value >= 1_000_000:
            return f"{value / 1_000_000:.2f}M"
        elif value >= 1_000:
            return f"{value / 1_000:.1f}K"
        else:
            return f"{value:,}"
            
    elif value_type == "decimal":
        return f"{value:.2f}"
        
    return str(value)

def get_prior_period_data(df_txns, df_traffic, start_date, end_date):
    """
    Helper to slice transactions and traffic data for the prior period of equal length.
    E.g. if selection is 2025-01-01 to 2025-01-31 (31 days),
    prior period is 2024-12-01 to 2024-12-31 (31 days).
    """
    duration = end_date - start_date + timedelta(days=1)
    prior_start = start_date - duration
    prior_end = start_date - timedelta(days=1)
    
    prior_txns = df_txns[(df_txns["Order Date"] >= prior_start) & (df_txns["Order Date"] <= prior_end)]
    
    prior_traffic = None
    if df_traffic is not None:
        prior_traffic = df_traffic[(df_traffic["Date"] >= prior_start) & (df_traffic["Date"] <= prior_end)]
        
    return prior_txns, prior_traffic, prior_start, prior_end
