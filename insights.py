import pandas as pd
import numpy as np
from datetime import datetime

def generate_executive_insights(kpis, df_txns, df_traffic=None, df_forecast=None, df_anomalies=None):
    """
    Generates a structured executive summary and actionable recommendations
    based on the current filtered metrics and data comparisons.
    """
    # 1. Gather descriptive statistics
    revenue = kpis["revenue"]
    rev_delta = kpis["revenue_delta"]
    margin = kpis["margin"]
    margin_delta = kpis["margin_delta"]
    customers = kpis["customers"]
    cust_delta = kpis["customers_delta"]
    conv_rate = kpis["conv_rate"]
    conv_delta = kpis["conv_rate_delta"]
    orders = kpis["orders"]
    
    # Calculate performance descriptors
    rev_status = "increased" if (rev_delta and rev_delta > 0) else ("decreased" if (rev_delta and rev_delta < 0) else "remained flat")
    rev_delta_str = f"by {abs(rev_delta):.1f}%" if rev_delta is not None else "compared to the prior period"
    
    margin_status = "improved" if (margin_delta and margin_delta > 0) else ("declined" if (margin_delta and margin_delta < 0) else "remained stable")
    margin_delta_str = f"by {abs(margin_delta):.1f} percentage points" if margin_delta is not None else ""
    
    # Category and product analysis
    top_cat = "N/A"
    top_cat_rev = 0
    worst_cat_margin = "N/A"
    worst_cat_margin_val = 100.0
    
    if len(df_txns) > 0:
        cat_grouped = df_txns.groupby("Product Category").agg({"Sales": "sum", "Profit": "sum"})
        cat_grouped["Margin"] = (cat_grouped["Profit"] / cat_grouped["Sales"] * 100)
        
        if not cat_grouped.empty:
            top_cat = cat_grouped["Sales"].idxmax()
            top_cat_rev = cat_grouped["Sales"].max()
            worst_cat_margin = cat_grouped["Margin"].idxmin()
            worst_cat_margin_val = cat_grouped["Margin"].min()
            
    # Regional analysis
    top_region = "N/A"
    top_region_rev = 0
    if len(df_txns) > 0:
        region_grouped = df_txns.groupby("Region")["Sales"].sum()
        if not region_grouped.empty:
            top_region = region_grouped.idxmax()
            top_region_rev = region_grouped.max()
            
    # Customer Segment analysis
    top_segment = "N/A"
    top_segment_rev = 0
    if len(df_txns) > 0:
        seg_grouped = df_txns.groupby("Customer Segment")["Sales"].sum()
        if not seg_grouped.empty:
            top_segment = seg_grouped.idxmax()
            top_segment_rev = seg_grouped.max()

    # Determine anomalies count
    anomaly_dates = []
    if df_anomalies is not None and not df_anomalies.empty:
        anomaly_df = df_anomalies[df_anomalies["IsAnomaly"]]
        if not anomaly_df.empty:
            anomaly_dates = anomaly_df["Date"].dt.strftime("%Y-%m-%d").tolist()
            
    # Determine forecast trends
    forecast_trend = "stable"
    if df_forecast is not None and not df_forecast.empty:
        first_f = df_forecast["Forecast"].iloc[0]
        last_f = df_forecast["Forecast"].iloc[-1]
        f_change = (last_f - first_f) / first_f
        if f_change > 0.05:
            forecast_trend = "growing"
        elif f_change < -0.05:
            forecast_trend = "declining"

    # 2. Construct Executive Summary
    summary_text = (
        f"During this period, the business generated **${revenue:,.2f}** in total revenue across **{orders:,}** orders, "
        f"representing a performance that **{rev_status} {rev_delta_str}**. "
        f"The average profit margin was **{margin:.1f}%**, which **{margin_status} {margin_delta_str}**. "
        f"Our customer base stood at **{customers:,}** active purchasing clients. "
    )
    
    if df_traffic is not None and len(df_traffic) > 0:
        visitors = df_traffic["Visitors"].sum()
        summary_text += (
            f"We recorded a total of **{visitors:,}** website visitors, leading to a conversion rate of "
            f"**{conv_rate:.2f}%** (which **{margin_status} {f'by {conv_delta:+.2f}%' if conv_delta is not None else ''}**)."
        )
        
    summary_text += (
        f"\n\n**{top_cat}** was the leading product category, contributing **${top_cat_rev:,.2f}** in sales, while "
        f"the **{top_region}** region was the highest performing geographic market. "
        f"Customer transactions were dominated by the **{top_segment}** segment."
    )
    
    # 3. Formulate Actionable Recommendations
    recommendations = []
    
    # Rec 1: Profit Margin Optimization (Product focused)
    if worst_cat_margin_val < 30.0:
        priority = "High" if worst_cat_margin_val < 20.0 else "Medium"
        recommendations.append({
            "title": f"Optimize Pricing & Unit Cost for {worst_cat_margin}",
            "category": "Products",
            "priority": priority,
            "details": (
                f"The `{worst_cat_margin}` category shows the weakest profit margin at **{worst_cat_margin_val:.1f}%**. "
                "This drags down overall corporate profitability. Review supplier contracts, reduce manufacturing overheads, "
                "or adjust prices upwards by 5-8% to restore target margin thresholds."
            ),
            "impact": "+1.5% overall corporate profit margin expansion."
        })
        
    # Rec 2: Low Conversion Rate / SMB Marketing Spend (Customer/Marketing focused)
    if conv_rate > 0 and conv_rate < 3.5:
        recommendations.append({
            "title": "Boost Sales Conversion with Dynamic Funnel Optimization",
            "category": "Marketing & Customers",
            "priority": "High" if conv_rate < 2.0 else "Medium",
            "details": (
                f"Website conversion rate is currently low at **{conv_rate:.2f}%**. "
                "Analyze drop-off points in the SMB checkout flow, and optimize page load speeds. "
                "Consider setting up automated email campaigns for abandoned shopping carts."
            ),
            "impact": "15-20% increase in monthly purchase conversions."
        })
        
    # Rec 3: Regional Concentration / Expansion (Regional focused)
    if len(df_txns) > 0:
        # Check if sales are heavily skewed to top region (e.g. >45%)
        region_pct = (top_region_rev / revenue * 100) if revenue > 0 else 0
        if region_pct > 45.0:
            recommendations.append({
                "title": f"Mitigate Revenue Risk by Diversifying out of the {top_region} Region",
                "category": "Regional",
                "priority": "Medium",
                "details": (
                    f"The `{top_region}` region constitutes **{region_pct:.1f}%** of total sales, "
                    "signaling a high market dependency. Reallocate 10% of marketing budget from "
                    f"the `{top_region}` region to trailing regions to capture untapped demand and diversify exposure."
                ),
                "impact": "More balanced regional revenue distribution and reduced geographical risk."
            })
            
    # Rec 4: Anomaly Response (Operational focused)
    if anomaly_dates:
        # Pick the most recent anomaly date
        latest_anomaly = anomaly_dates[-1]
        recommendations.append({
            "title": "Investigate System Anomalies & Sales Outliers",
            "category": "Operations",
            "priority": "Medium",
            "details": (
                f"Statistical tests identified performance anomalies on certain dates, including **{latest_anomaly}**. "
                "Audit system logs, pricing records, and large volume transactions on these days to determine "
                "if this was due to database entry errors, system downtime, or block deals that need replication."
            ),
            "impact": "Improved database validation rules and systemic risk prevention."
        })
        
    # Rec 5: Machine Learning Forecast Warning (Sales Forecasting focused)
    if forecast_trend == "declining":
        recommendations.append({
            "title": "Implement Defensive Growth Strategies for Projected Downturn",
            "category": "Sales Strategy",
            "priority": "High",
            "details": (
                "The predictive models forecast a downward sales trend over the next horizon. "
                "Suggest launching a customer retention campaign targetting high-value legacy customers, "
                "and bundling slower-moving hardware products with high-margin support packages."
            ),
            "impact": "Defending revenue baseline, offsetting projected sales drop by 8%."
        })
    elif forecast_trend == "growing":
        recommendations.append({
            "title": "Pre-emptively Scale Operations to Support Growth Forecast",
            "category": "Sales Strategy",
            "priority": "Low",
            "details": (
                "The forecasting model predicts a positive sales growth trend. "
                "Coordinate with inventory and server support teams to ensure infrastructure can scale up. "
                "Maintain adequate inventory levels in Hardware to meet the forecasted Q4 rise."
            ),
            "impact": "Maximized customer satisfaction and zero stockouts during demand spikes."
        })
        
    # Fallback if list is too small
    if len(recommendations) < 3:
        recommendations.append({
            "title": "Introduce Cross-Selling and Product Bundles",
            "category": "Sales Strategy",
            "priority": "Medium",
            "details": (
                f"Combine our leading category `{top_cat}` with secondary items (like Support kits) "
                "at a 10% discount to lift Average Order Value. Use cart recommendation widgets at checkout."
            ),
            "impact": "+5% increase in Average Order Value."
        })

    return summary_text, recommendations
