import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def create_mock_data(output_dir="."):
    """
    Generates a realistic multi-year dataset for business intelligence analysis.
    Produces two files:
      1. transactions.csv / transactions.xlsx (Sales transactions details)
      2. daily_metrics.csv / daily_metrics.xlsx (Website traffic and marketing spend)
    """
    np.random.seed(42)
    os.makedirs(output_dir, exist_ok=True)
    
    # Configuration
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2026, 6, 15)
    date_range = pd.date_range(start=start_date, end=end_date)
    
    regions = ["North", "South", "East", "West"]
    segments = ["SMB", "Mid-Market", "Enterprise"]
    
    product_catalog = {
        "Hardware": [
            {"name": "Server Rack Pro", "price": 1200.0, "cost": 750.0},
            {"name": "Workstation Ultra", "price": 850.0, "cost": 500.0},
            {"name": "Developer Laptop X", "price": 1500.0, "cost": 950.0},
            {"name": "Dual Monitor 4K", "price": 350.0, "cost": 180.0}
        ],
        "Software": [
            {"name": "Enterprise OS License", "price": 450.0, "cost": 50.0},
            {"name": "Database Admin Tool", "price": 299.0, "cost": 30.0},
            {"name": "Security Suite Pro", "price": 199.0, "cost": 20.0},
            {"name": "Design Studio Suite", "price": 599.0, "cost": 80.0}
        ],
        "Cloud Services": [
            {"name": "Virtual VM Node v4", "price": 80.0, "cost": 15.0},
            {"name": "Cloud Storage Block", "price": 45.0, "cost": 5.0},
            {"name": "API Gateway Premium", "price": 150.0, "cost": 25.0},
            {"name": "AI Sandbox Cluster", "price": 600.0, "cost": 120.0}
        ],
        "Support": [
            {"name": "24/7 SLA Platinum", "price": 1000.0, "cost": 400.0},
            {"name": "On-site Deployment Kit", "price": 750.0, "cost": 350.0},
            {"name": "Technical Audit Consulting", "price": 1200.0, "cost": 600.0}
        ]
    }
    
    categories = list(product_catalog.keys())
    
    # 1. Create Transaction Data
    transaction_records = []
    order_counter = 10000
    
    # Customer base mapping (to ensure customer counts and return behavior is realistic)
    customer_pool = {
        "SMB": [f"CUST-SMB-{i:03d}" for i in range(1, 150)],
        "Mid-Market": [f"CUST-MM-{i:03d}" for i in range(1, 80)],
        "Enterprise": [f"CUST-ENT-{i:03d}" for i in range(1, 30)]
    }
    
    for current_date in date_range:
        # Seasonality factors: higher sales in Q4 (Nov, Dec), lower in Q1 (Jan, Feb)
        month = current_date.month
        seasonality = 1.0
        if month in [11, 12]:
            seasonality = 1.35
        elif month in [1, 2]:
            seasonality = 0.8
            
        # Overall growth trend over time (linear upward slope)
        days_since_start = (current_date - start_date).days
        trend = 1.0 + (days_since_start / 1000.0) * 0.45  # 45% growth over ~2.5 years
        
        # Determine number of transactions today (poisson distribution)
        base_txn_count = 12
        lambda_val = base_txn_count * seasonality * trend
        daily_transactions = np.random.poisson(lambda_val)
        
        # Inject anomalies: massive spike on select dates (e.g. Black Friday or major deal close)
        is_anomaly = False
        if (month == 11 and current_date.day == 28) or (month == 12 and current_date.day == 15) or (np.random.rand() < 0.005):
            daily_transactions = int(daily_transactions * 2.5)
            is_anomaly = True
            
        for _ in range(daily_transactions):
            order_counter += 1
            region = np.random.choice(regions)
            segment = np.random.choice(segments, p=[0.5, 0.35, 0.15]) # 50% SMB, 35% MM, 15% Enterprise
            customer_id = np.random.choice(customer_pool[segment])
            
            category = np.random.choice(categories, p=[0.3, 0.3, 0.25, 0.15])
            product_info = np.random.choice(product_catalog[category])
            
            # Enterprise buys more quantity, SMB buys less
            if segment == "Enterprise":
                quantity = np.random.randint(5, 20)
            elif segment == "Mid-Market":
                quantity = np.random.randint(2, 8)
            else:
                quantity = np.random.randint(1, 4)
                
            unit_price = product_info["price"]
            unit_cost = product_info["cost"]
            
            # Apply discounts: Enterprise gets bigger discounts, Support gets smaller discounts
            discount = 0.0
            if np.random.rand() < 0.4:
                if segment == "Enterprise":
                    discount = round(np.random.uniform(0.1, 0.3), 2)
                elif segment == "Mid-Market":
                    discount = round(np.random.uniform(0.05, 0.2), 2)
                else:
                    discount = round(np.random.uniform(0.02, 0.1), 2)
            
            # Apply cost fluctuation
            cost_var = np.random.uniform(0.95, 1.05)
            unit_cost_actual = round(unit_cost * cost_var, 2)
            
            # Anomalous price dip (representing a pricing error or fire sale)
            if is_anomaly and np.random.rand() < 0.2:
                unit_price = round(unit_price * 0.5, 2)
            
            sales = round(quantity * unit_price * (1.0 - discount), 2)
            total_cost = round(quantity * unit_cost_actual, 2)
            profit = round(sales - total_cost, 2)
            
            transaction_records.append({
                "Order ID": f"ORD-{order_counter}",
                "Order Date": current_date.strftime("%Y-%m-%d"),
                "Customer ID": customer_id,
                "Customer Segment": segment,
                "Region": region,
                "Product Category": category,
                "Product Name": product_info["name"],
                "Quantity": quantity,
                "Unit Price": unit_price,
                "Unit Cost": unit_cost_actual,
                "Discount": discount,
                "Sales": sales,
                "Profit": profit
            })
            
    df_txns = pd.DataFrame(transaction_records)
    
    # 2. Create Daily Traffic / Marketing Data
    # For conversion rate: conversion_rate = total orders / total visitors
    # We create traffic data matching each date, region, segment.
    daily_traffic_records = []
    
    # Group transactions by date, region, segment to see how many purchases happened
    df_grouped = df_txns.groupby(["Order Date", "Region", "Customer Segment"]).size().reset_index(name="orders")
    df_grouped.set_index(["Order Date", "Region", "Customer Segment"], inplace=True)
    
    for current_date in date_range:
        date_str = current_date.strftime("%Y-%m-%d")
        month = current_date.month
        
        # Seasonality & trend similar to sales
        days_since_start = (current_date - start_date).days
        trend = 1.0 + (days_since_start / 1000.0) * 0.35
        seasonality = 1.2 if month in [11, 12] else (0.85 if month in [1, 2] else 1.0)
        
        for region in regions:
            for segment in segments:
                # Get number of purchases
                idx = (date_str, region, segment)
                purchases = df_grouped.loc[idx, "orders"] if idx in df_grouped.index else 0
                
                # Conversion rate behavior: Enterprise has low traffic but high conversion,
                # SMB has high traffic but low conversion.
                # Base conversion rate (fraction):
                if segment == "Enterprise":
                    base_conv = 0.08
                    base_visitors = 40
                elif segment == "Mid-Market":
                    base_conv = 0.045
                    base_visitors = 150
                else:  # SMB
                    base_conv = 0.02
                    base_visitors = 500
                    
                # Calculate visitors based on base + seasonality + trend + some random fluctuation
                visitors = int(base_visitors * trend * seasonality * np.random.uniform(0.85, 1.15))
                
                # Adjust visitors so it is always greater than purchases (ensure realistic conv rate <= 100%)
                if visitors <= purchases:
                    visitors = int(purchases / base_conv) + np.random.randint(5, 15)
                
                # Marketing spend proportional to visitors
                marketing_spend = round(visitors * np.random.uniform(0.15, 0.25), 2)
                
                daily_traffic_records.append({
                    "Date": date_str,
                    "Region": region,
                    "Customer Segment": segment,
                    "Visitors": visitors,
                    "Marketing Spend": marketing_spend
                })
                
    df_traffic = pd.DataFrame(daily_traffic_records)
    
    # Save CSV files
    txns_csv = os.path.join(output_dir, "transactions.csv")
    traffic_csv = os.path.join(output_dir, "daily_metrics.csv")
    df_txns.to_csv(txns_csv, index=False)
    df_traffic.to_csv(traffic_csv, index=False)
    
    # Save Excel files (single file with sheets, and separate files for testing)
    excel_path = os.path.join(output_dir, "business_data.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df_txns.to_excel(writer, sheet_name="Transactions", index=False)
        df_traffic.to_excel(writer, sheet_name="Daily Metrics", index=False)
        
    print(f"Generated mock datasets in '{output_dir}':")
    print(f"  - CSV: {txns_csv} ({len(df_txns)} rows), {traffic_csv} ({len(df_traffic)} rows)")
    print(f"  - Excel: {excel_path} (sheets: Transactions, Daily Metrics)")
    return txns_csv, traffic_csv, excel_path

if __name__ == "__main__":
    create_mock_data()
