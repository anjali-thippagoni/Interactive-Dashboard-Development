import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Import custom modules
from generate_mock_data import create_mock_data
import utils
import ml_models
import insights

# Set up page configurations
st.set_page_config(
    page_title="Interactive Business Intelligence Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Google Fonts (Inter) and inject custom CSS styling
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
    /* Global style overrides */
    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        color: #f3f4f6;
    }
    
    /* Metrics and Cards */
    .metric-container {
        background-color: #1f2937;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #374151;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        transition: transform 0.2s ease-in-out, border-color 0.2s ease;
    }
    .metric-container:hover {
        transform: translateY(-2px);
        border-color: #00d2c4;
    }
    .metric-label {
        font-size: 14px;
        font-weight: 500;
        color: #9ca3af;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
    }
    .metric-delta {
        font-size: 14px;
        font-weight: 600;
        margin-top: 6px;
        display: flex;
        align-items: center;
    }
    .delta-up {
        color: #10b981;
    }
    .delta-down {
        color: #ef4444;
    }
    .delta-neutral {
        color: #9ca3af;
    }
    
    /* Recommendations styling */
    .rec-card {
        background-color: #1f2937;
        border-left: 5px solid #9ca3af;
        border-radius: 6px;
        padding: 16px;
        margin-bottom: 15px;
        border-top: 1px solid #374151;
        border-right: 1px solid #374151;
        border-bottom: 1px solid #374151;
    }
    .rec-high {
        border-left-color: #ef4444;
    }
    .rec-medium {
        border-left-color: #f59e0b;
    }
    .rec-low {
        border-left-color: #3b82f6;
    }
    .rec-title {
        font-weight: 600;
        font-size: 16px;
        color: #ffffff;
        margin-bottom: 6px;
    }
    .rec-badge {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        padding: 2px 8px;
        border-radius: 4px;
        margin-left: 10px;
        display: inline-block;
    }
    .badge-high { background-color: rgba(239, 68, 68, 0.2); color: #f87171; }
    .badge-medium { background-color: rgba(245, 158, 11, 0.2); color: #fbbf24; }
    .badge-low { background-color: rgba(59, 130, 246, 0.2); color: #60a5fa; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 1. DATA INITIALIZATION & LOADING
# ----------------------------------------------------

# Check if mock data files exist; if not, generate them
txns_path = "./transactions.csv"
traffic_path = "./daily_metrics.csv"
excel_path = "./business_data.xlsx"

if not os.path.exists(txns_path) or not os.path.exists(traffic_path):
    with st.spinner("Initializing Workspace with Sample Datasets..."):
        create_mock_data()

# Initialize session state for user data
if "txns_df" not in st.session_state:
    st.session_state["txns_df"] = utils.load_data_file(txns_path, "csv")
if "traffic_df" not in st.session_state:
    st.session_state["traffic_df"] = utils.load_data_file(traffic_path, "csv")
if "data_source_name" not in st.session_state:
    st.session_state["data_source_name"] = "Sample Database"

# ----------------------------------------------------
# 2. SIDEBAR - FILE UPLOAD & FILTERS
# ----------------------------------------------------

st.sidebar.markdown("<h2 style='text-align: center; color: #00d2c4;'>📊 BI Dashboard</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# Data Import Section
st.sidebar.subheader("📂 Import Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

if uploaded_file is not None:
    try:
        file_name = uploaded_file.name
        file_ext = file_name.split(".")[-1].lower()
        
        if file_ext == "csv":
            loaded_df = utils.load_data_file(uploaded_file, "csv")
            # For simplicity, we assume if user uploads one file, it's transactions
            st.session_state["txns_df"] = utils.validate_and_clean_transactions(loaded_df)
            st.session_state["data_source_name"] = f"Uploaded CSV ({file_name})"
            st.sidebar.success(f"Loaded: {file_name}")
        else: # Excel
            # Excel might have transactions and daily metrics sheets
            excel_file = pd.ExcelFile(uploaded_file, engine="openpyxl")
            sheets = excel_file.sheet_names
            
            # Offer sheet selection
            selected_sheet = st.sidebar.selectbox("Select Transaction Sheet", sheets)
            loaded_df = utils.load_data_file(uploaded_file, "xlsx", sheet_name=selected_sheet)
            st.session_state["txns_df"] = utils.validate_and_clean_transactions(loaded_df)
            
            # Check if there is a traffic sheet
            traffic_sheets = [s for s in sheets if "traffic" in s.lower() or "metrics" in s.lower()]
            if traffic_sheets:
                traffic_sheet = traffic_sheets[0]
                traffic_loaded = utils.load_data_file(uploaded_file, "xlsx", sheet_name=traffic_sheet)
                st.session_state["traffic_df"] = utils.validate_and_clean_traffic(traffic_loaded)
            
            st.session_state["data_source_name"] = f"Uploaded Excel ({file_name})"
            st.sidebar.success(f"Loaded {selected_sheet} from {file_name}")
            
    except Exception as e:
        st.sidebar.error(f"Error loading file: {str(e)}")

# Ensure datetime index is correct
txns_raw = utils.validate_and_clean_transactions(st.session_state["txns_df"])
traffic_raw = utils.validate_and_clean_traffic(st.session_state["traffic_df"])

# Get dates boundary
min_date = txns_raw["Order Date"].min().to_pydatetime()
max_date = txns_raw["Order Date"].max().to_pydatetime()

st.sidebar.subheader("🔍 Interactive Filters")

# Date range selector
date_range = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Region filter
available_regions = sorted(txns_raw["Region"].unique().tolist())
selected_regions = st.sidebar.multiselect(
    "Region / Location",
    options=available_regions,
    default=available_regions
)

# Category filter
available_categories = sorted(txns_raw["Product Category"].unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Product Category",
    options=available_categories,
    default=available_categories
)

# Customer segment filter
available_segments = sorted(txns_raw["Customer Segment"].unique().tolist())
selected_segments = st.sidebar.multiselect(
    "Customer Segment",
    options=available_segments,
    default=available_segments
)

# Reset filters button
if st.sidebar.button("Clear Filters"):
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown(f"<span style='color: #9ca3af; font-size: 12px;'>Data Source: <b>{st.session_state['data_source_name']}</b></span>", unsafe_allow_html=True)

# ----------------------------------------------------
# 3. FILTER IMPLEMENTATION
# ----------------------------------------------------

# Handle date selection formatting
if len(date_range) == 2:
    start_sel, end_sel = date_range
else:
    start_sel = min_date
    end_sel = max_date

start_sel_dt = pd.to_datetime(start_sel)
end_sel_dt = pd.to_datetime(end_sel)

# Apply filters
df_txns_filtered = txns_raw[
    (txns_raw["Order Date"] >= start_sel_dt) & 
    (txns_raw["Order Date"] <= end_sel_dt) &
    (txns_raw["Region"].isin(selected_regions)) &
    (txns_raw["Product Category"].isin(selected_categories)) &
    (txns_raw["Customer Segment"].isin(selected_segments))
].copy()

df_traffic_filtered = traffic_raw[
    (traffic_raw["Date"] >= start_sel_dt) & 
    (traffic_raw["Date"] <= end_sel_dt) &
    (traffic_raw["Region"].isin(selected_regions)) &
    (traffic_raw["Customer Segment"].isin(selected_segments))
].copy()

# Prior Period Data
df_txns_prior, df_traffic_prior, prior_start, prior_end = utils.get_prior_period_data(
    txns_raw, traffic_raw, start_sel_dt, end_sel_dt
)
# Further filter prior period by region/category/segment to be aligned
df_txns_prior = df_txns_prior[
    (df_txns_prior["Region"].isin(selected_regions)) &
    (df_txns_prior["Product Category"].isin(selected_categories)) &
    (df_txns_prior["Customer Segment"].isin(selected_segments))
]
if df_traffic_prior is not None:
    df_traffic_prior = df_traffic_prior[
        (df_traffic_prior["Region"].isin(selected_regions)) &
        (df_traffic_prior["Customer Segment"].isin(selected_segments))
    ]

# Calculate KPIs
kpis = utils.calculate_kpis(df_txns_filtered, df_traffic_filtered, df_txns_prior, df_traffic_prior)

# Save filtered/processed data to session state for charts
st.session_state["df_txns_filtered"] = df_txns_filtered
st.session_state["df_traffic_filtered"] = df_traffic_filtered

# ----------------------------------------------------
# 4. APP MAIN BODY HEADER
# ----------------------------------------------------

st.title("Interactive Business Intelligence Dashboard")
st.markdown(f"**Enterprise Analytics Portal** | Active Range: `{start_sel.strftime('%Y-%m-%d')}` to `{end_sel.strftime('%Y-%m-%d')}`")

# ----------------------------------------------------
# 5. KPI SUMMARY METRIC CARDS ROW
# ----------------------------------------------------

def render_kpi_card(title, value_formatted, delta_val, delta_type="percent", tooltip=""):
    delta_class = "delta-neutral"
    delta_symbol = ""
    delta_text = "N/A"
    
    if delta_val is not None:
        if delta_val > 0:
            delta_class = "delta-up"
            delta_symbol = "▲ "
            delta_text = f"{delta_symbol}{delta_val:+.2f}%" if delta_type == "percent" else f"{delta_symbol}{delta_val:+.2f} pts"
        elif delta_val < 0:
            delta_class = "delta-down"
            delta_symbol = "▼ "
            delta_text = f"{delta_symbol}{delta_val:.2f}%" if delta_type == "percent" else f"{delta_symbol}{delta_val:.2f} pts"
        else:
            delta_text = "0.00%"
            
    st.markdown(f"""
    <div class="metric-container" title="{tooltip}">
        <div class="metric-label">{title}</div>
        <div class="metric-value">{value_formatted}</div>
        <div class="metric-delta {delta_class}">{delta_text} <span style="font-size: 11px; color: #9ca3af; font-weight: normal; margin-left: 5px;">vs prior period</span></div>
    </div>
    """, unsafe_allow_html=True)

kpi_cols = st.columns(5)

with kpi_cols[0]:
    render_kpi_card(
        "Total Revenue", 
        utils.format_value(kpis["revenue"], "currency"), 
        kpis["revenue_delta"], 
        "percent",
        "Total invoicing value of completed sales orders."
    )
    
with kpi_cols[1]:
    # SalesGrowth here refers to Period-over-Period growth rate
    render_kpi_card(
        "Sales PoP Growth", 
        utils.format_value(kpis["revenue_delta"], "percent") if kpis["revenue_delta"] is not None else "0.00%", 
        kpis["revenue_delta"], 
        "percent",
        "Percentage growth in revenue compared to the prior period of equal length."
    )
    
with kpi_cols[2]:
    render_kpi_card(
        "Profit Margin", 
        utils.format_value(kpis["margin"], "percent"), 
        kpis["margin_delta"], 
        "points",
        "Average net profit margin as percentage of sales (Sales - Cost) / Sales."
    )
    
with kpi_cols[3]:
    render_kpi_card(
        "Customer Count", 
        utils.format_value(kpis["customers"], "integer"), 
        kpis["customers_delta"], 
        "percent",
        "Unique purchasing clients identified in transaction logs."
    )
    
with kpi_cols[4]:
    render_kpi_card(
        "Conversion Rate", 
        utils.format_value(kpis["conv_rate"], "percent"), 
        kpis["conv_rate_delta"], 
        "points",
        "Total orders divided by total website visitors during the selection."
    )

st.markdown("<br>", unsafe_allow_html=True)

# ----------------------------------------------------
# 6. TAB SECTIONS IMPLEMENTATION
# ----------------------------------------------------

tabs = st.tabs([
    "📂 Executive Overview", 
    "📈 Sales Performance", 
    "👥 Customer Insights", 
    "📦 Product Performance", 
    "🌍 Regional Analysis", 
    "🔮 ML Forecasting",
    "🛠️ Recommendations & Outliers",
    "🔍 Data Explorer"
])

# Plotly theme setup
plotly_layout_defaults = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#f3f4f6', family='Inter'),
    xaxis=dict(gridcolor='#374151', linecolor='#374151', zerolinecolor='#374151'),
    yaxis=dict(gridcolor='#374151', linecolor='#374151', zerolinecolor='#374151'),
    hovermode="x unified",
    margin=dict(l=40, r=40, t=50, b=40)
)

# ----------------------------------------------------
# TAB 1: EXECUTIVE OVERVIEW
# ----------------------------------------------------
with tabs[0]:
    st.header("Executive Summary")
    
    # Run ML and Anomaly engines on filtered data to pass to insights
    # Default parameters for forecasting/anomalies in backend
    df_fore_hist, df_fore_pred, fore_metrics = None, None, None
    try:
        df_fore_hist, df_fore_pred, fore_metrics = ml_models.train_forecast_model(df_txns_filtered, forecast_horizon=30, model_type="Ridge")
    except:
        pass
        
    df_anom = None
    try:
        df_anom = ml_models.detect_anomalies(df_txns_filtered, sensitivity=1.5, method="IQR")
    except:
        pass
        
    summary_md, recommendations_list = insights.generate_executive_insights(
        kpis, df_txns_filtered, df_traffic_filtered, df_fore_pred, df_anom
    )
    
    col_left, col_right = st.columns([1.2, 1.0])
    
    with col_left:
        st.markdown("### Smart Analyst Narrative")
        st.markdown(summary_md)
        
        st.markdown("### Top Actions Required")
        for i, rec in enumerate(recommendations_list[:3]):
            priority_class = f"rec-{rec['priority'].lower()}"
            badge_class = f"badge-{rec['priority'].lower()}"
            st.markdown(f"""
            <div class="rec-card {priority_class}">
                <div class="rec-title">
                    {rec['title']}
                    <span class="rec-badge {badge_class}">{rec['priority']} Priority</span>
                </div>
                <div style="font-size: 14px; color: #d1d5db; margin-top: 4px;">{rec['details']}</div>
                <div style="font-size: 13px; font-weight: 600; color: #00d2c4; margin-top: 6px;">Expected Impact: {rec['impact']}</div>
            </div>
            """, unsafe_allow_html=True)
            
    with col_right:
        st.markdown("### Revenue & Profit Trends")
        if len(df_txns_filtered) > 0:
            df_trend = df_txns_filtered.groupby(pd.Grouper(key="Order Date", freq="W")).agg({
                "Sales": "sum",
                "Profit": "sum"
            }).reset_index()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_trend["Order Date"], y=df_trend["Sales"],
                mode='lines', name='Revenue',
                line=dict(color='#00d2c4', width=3),
                fill='tozeroy', fillcolor='rgba(0, 210, 196, 0.1)'
            ))
            fig.add_trace(go.Scatter(
                x=df_trend["Order Date"], y=df_trend["Profit"],
                mode='lines', name='Net Profit',
                line=dict(color='#a78bfa', width=3),
                fill='tozeroy', fillcolor='rgba(167, 139, 250, 0.1)'
            ))
            
            fig.update_layout(
                **plotly_layout_defaults,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=450
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data available for trend chart.")

# ----------------------------------------------------
# TAB 2: SALES PERFORMANCE ANALYSIS
# ----------------------------------------------------
with tabs[1]:
    st.header("Sales Performance Analysis")
    
    if len(df_txns_filtered) > 0:
        # Dual charts
        sales_cols = st.columns(2)
        
        with sales_cols[0]:
            st.subheader("Sales Volume & Average Order Value Trend")
            df_daily_sales = df_txns_filtered.groupby("Order Date").agg({
                "Sales": "sum",
                "Order ID": "nunique"
            }).reset_index()
            df_daily_sales["AOV"] = df_daily_sales["Sales"] / df_daily_sales["Order ID"]
            df_daily_sales["AOV_Smooth"] = df_daily_sales["AOV"].rolling(7, min_periods=1).mean()
            
            # Smooth Sales
            df_daily_sales["Sales_Smooth"] = df_daily_sales["Sales"].rolling(7, min_periods=1).mean()
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_daily_sales["Order Date"], y=df_daily_sales["Sales_Smooth"],
                name="Revenue (7d MA)", line=dict(color="#00d2c4", width=2.5)
            ))
            fig.add_trace(go.Scatter(
                x=df_daily_sales["Order Date"], y=df_daily_sales["AOV_Smooth"],
                name="Avg Order Value (7d MA)", yaxis="y2", line=dict(color="#fbbf24", width=2.5, dash="dash")
            ))
            
            fig.update_layout(**plotly_layout_defaults)
            fig.update_layout(
                yaxis=dict(title=dict(text="Daily Revenue ($)", font=dict(color="#00d2c4")), tickfont=dict(color="#00d2c4")),
                yaxis2=dict(title=dict(text="Avg Order Value ($)", font=dict(color="#fbbf24")), tickfont=dict(color="#fbbf24"), overlaying="y", side="right"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
        with sales_cols[1]:
            st.subheader("Sales Distribution by Category & Segment")
            df_cat_seg = df_txns_filtered.groupby(["Product Category", "Customer Segment"])["Sales"].sum().reset_index()
            fig = px.bar(
                df_cat_seg, x="Product Category", y="Sales", color="Customer Segment",
                color_discrete_sequence=["#00d2c4", "#a78bfa", "#fbbf24"],
                barmode="stack"
            )
            fig.update_layout(**plotly_layout_defaults, height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        # Drill down comparison
        st.markdown("### Interactive Drill-Down Analysis")
        st.write("Click on a category below to filter the product sales breakdown.")
        
        drill_cat = st.selectbox("Select Product Category to inspect details:", ["All"] + available_categories)
        
        df_drill = df_txns_filtered if drill_cat == "All" else df_txns_filtered[df_txns_filtered["Product Category"] == drill_cat]
        
        drill_grouped = df_drill.groupby("Product Name").agg({
            "Sales": "sum",
            "Quantity": "sum",
            "Profit": "sum"
        }).reset_index().sort_values("Sales", ascending=False).reset_index(drop=True)
        
        drill_grouped["Profit Margin %"] = (drill_grouped["Profit"] / drill_grouped["Sales"] * 100).round(2)
        
        # Display top items
        st.dataframe(
            drill_grouped.rename(columns={
                "Sales": "Total Revenue ($)",
                "Quantity": "Units Sold",
                "Profit": "Total Net Profit ($)"
            }),
            use_container_width=True,
            column_config={
                "Total Revenue ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Total Net Profit ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Profit Margin %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.2f%%")
            }
        )
        
    else:
        st.info("No data matched current filter options.")

# ----------------------------------------------------
# TAB 3: CUSTOMER INSIGHTS
# ----------------------------------------------------
with tabs[2]:
    st.header("Customer Insights & Behaviors")
    
    if len(df_txns_filtered) > 0:
        cust_cols = st.columns(2)
        
        with cust_cols[0]:
            st.subheader("Customer Segment Share")
            df_cust_seg = df_txns_filtered.groupby("Customer Segment")["Customer ID"].nunique().reset_index()
            df_cust_seg.columns = ["Customer Segment", "Customer Count"]
            
            fig = px.pie(
                df_cust_seg, names="Customer Segment", values="Customer Count",
                hole=0.4, color_discrete_sequence=["#00d2c4", "#a78bfa", "#fbbf24"]
            )
            fig.update_layout(**plotly_layout_defaults, height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        with cust_cols[1]:
            st.subheader("Correlation: Value vs Order Frequency")
            df_cust_behav = df_txns_filtered.groupby(["Customer ID", "Customer Segment"]).agg({
                "Sales": "mean",      # Avg Ticket Size
                "Order ID": "nunique" # Frequency
            }).reset_index()
            df_cust_behav.columns = ["Customer ID", "Customer Segment", "Avg Ticket Size", "Order Count"]
            
            fig = px.scatter(
                df_cust_behav, x="Order Count", y="Avg Ticket Size", color="Customer Segment",
                size="Avg Ticket Size", hover_name="Customer ID",
                color_discrete_sequence=["#00d2c4", "#a78bfa", "#fbbf24"],
                labels={"Order Count": "Orders Placed (Frequency)", "Avg Ticket Size": "Avg Order Value ($)"}
            )
            fig.update_layout(**plotly_layout_defaults, height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        # Conversion Rate analysis
        st.subheader("Website Traffic & Conversion Rates")
        if df_traffic_filtered is not None and len(df_traffic_filtered) > 0:
            df_daily_traffic = df_traffic_filtered.groupby("Date").agg({
                "Visitors": "sum",
                "Marketing Spend": "sum"
            }).reset_index()
            
            # Map daily order counts to compute daily conversion rate
            df_daily_orders = df_txns_filtered.groupby("Order Date")["Order ID"].nunique().reset_index()
            df_daily_orders.columns = ["Date", "Orders"]
            df_daily_orders["Date"] = pd.to_datetime(df_daily_orders["Date"])
            
            df_conv = pd.merge(df_daily_traffic, df_daily_orders, on="Date", how="left").fillna(0)
            df_conv["Conversion Rate"] = (df_conv["Orders"] / df_conv["Visitors"] * 100)
            df_conv["Conv_Smooth"] = df_conv["Conversion Rate"].rolling(7, min_periods=1).mean()
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_conv["Date"], y=df_conv["Visitors"], name="Traffic (Visitors)",
                marker_color="rgba(167, 139, 250, 0.4)"
            ))
            fig.add_trace(go.Scatter(
                x=df_conv["Date"], y=df_conv["Conv_Smooth"], name="Conversion Rate % (7d MA)",
                yaxis="y2", line=dict(color="#00d2c4", width=3)
            ))
            
            fig.update_layout(**plotly_layout_defaults)
            fig.update_layout(
                yaxis=dict(title=dict(text="Daily Traffic (Sessions)", font=dict(color="#a78bfa")), tickfont=dict(color="#a78bfa")),
                yaxis2=dict(title=dict(text="Conversion Rate (%)", font=dict(color="#00d2c4")), tickfont=dict(color="#00d2c4"), overlaying="y", side="right"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Traffic metrics not available in the current dataset.")
            
    else:
        st.info("No customer transaction logs match the selection.")

# ----------------------------------------------------
# TAB 4: PRODUCT PERFORMANCE
# ----------------------------------------------------
with tabs[3]:
    st.header("Product Performance & Distribution")
    
    if len(df_txns_filtered) > 0:
        prod_cols = st.columns(2)
        
        with prod_cols[0]:
            st.subheader("Revenue and Profit by Product Category")
            df_cat = df_txns_filtered.groupby("Product Category").agg({
                "Sales": "sum",
                "Profit": "sum"
            }).reset_index()
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_cat["Product Category"], y=df_cat["Sales"], name="Revenue", marker_color="#00d2c4"
            ))
            fig.add_trace(go.Bar(
                x=df_cat["Product Category"], y=df_cat["Profit"], name="Net Profit", marker_color="#a78bfa"
            ))
            
            fig.update_layout(
                **plotly_layout_defaults,
                barmode="group",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
        with prod_cols[1]:
            st.subheader("Category Profit Margins")
            df_cat["Margin %"] = (df_cat["Profit"] / df_cat["Sales"] * 100).round(2)
            
            fig = px.bar(
                df_cat, x="Product Category", y="Margin %",
                color="Margin %", color_continuous_scale=px.colors.sequential.Tealgrn,
                labels={"Margin %": "Margin (%)"}
            )
            fig.update_layout(**plotly_layout_defaults, height=400, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
            
        # Category vs Region Heatmap
        st.subheader("Heatmap: Product Category Sales by Region ($)")
        df_heat = df_txns_filtered.groupby(["Product Category", "Region"])["Sales"].sum().unstack().fillna(0)
        
        fig = px.imshow(
            df_heat,
            labels=dict(x="Region", y="Product Category", color="Revenue ($)"),
            x=df_heat.columns,
            y=df_heat.index,
            color_continuous_scale=px.colors.sequential.Teal
        )
        fig.update_layout(**plotly_layout_defaults, height=400)
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("No transaction records available.")

# ----------------------------------------------------
# TAB 5: REGIONAL ANALYSIS
# ----------------------------------------------------
with tabs[4]:
    st.header("Regional performance insights")
    
    if len(df_txns_filtered) > 0:
        reg_cols = st.columns(2)
        
        with reg_cols[0]:
            st.subheader("Geographic Sales Contribution")
            df_reg = df_txns_filtered.groupby("Region")["Sales"].sum().reset_index()
            
            fig = px.pie(
                df_reg, names="Region", values="Sales",
                color_discrete_sequence=["#00d2c4", "#a78bfa", "#fbbf24", "#60a5fa"],
                hole=0.3
            )
            fig.update_layout(**plotly_layout_defaults, height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        with reg_cols[1]:
            st.subheader("Order Count & Sales by Territory")
            df_reg_metrics = df_txns_filtered.groupby("Region").agg({
                "Sales": "sum",
                "Order ID": "nunique"
            }).reset_index()
            df_reg_metrics.columns = ["Region", "Revenue", "Order Count"]
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_reg_metrics["Region"], y=df_reg_metrics["Revenue"], name="Sales Revenue ($)", marker_color="#00d2c4"
            ))
            fig.add_trace(go.Scatter(
                x=df_reg_metrics["Region"], y=df_reg_metrics["Order Count"], name="Order Count",
                yaxis="y2", mode="lines+markers", line=dict(color="#fbbf24", width=3)
            ))
            
            fig.update_layout(**plotly_layout_defaults)
            fig.update_layout(
                yaxis=dict(title=dict(text="Revenue ($)", font=dict(color="#00d2c4")), tickfont=dict(color="#00d2c4")),
                yaxis2=dict(title=dict(text="Orders", font=dict(color="#fbbf24")), tickfont=dict(color="#fbbf24"), overlaying="y", side="right"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
        # Pattern Heatmap: Sales by Day of Week vs Hour/Region
        st.subheader("Pattern Detection: Sales Volume by Region and Day of Week")
        df_txns_filtered["DayOfWeek"] = df_txns_filtered["Order Date"].dt.day_name()
        days_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        
        df_day_reg = df_txns_filtered.groupby(["DayOfWeek", "Region"])["Sales"].sum().unstack().fillna(0)
        # Reindex to order days chronologically
        df_day_reg = df_day_reg.reindex(days_order)
        
        fig = px.imshow(
            df_day_reg,
            labels=dict(x="Region", y="Day of Week", color="Revenue ($)"),
            x=df_day_reg.columns,
            y=df_day_reg.index,
            color_continuous_scale=px.colors.sequential.Agsunset
        )
        fig.update_layout(**plotly_layout_defaults, height=400)
        st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.info("No geographical metrics found.")

# ----------------------------------------------------
# TAB 6: ML TREND FORECASTING
# ----------------------------------------------------
with tabs[5]:
    st.header("Predictive Trend Forecasting")
    st.markdown("Analyze machine learning forecasts projecting future revenue and sales trajectories.")
    
    if len(df_txns_filtered) > 30:
        # Forecast UI Controls
        fc_cols = st.columns([1, 1, 2])
        with fc_cols[0]:
            horizon = st.slider("Forecasting Horizon (Days)", min_value=7, max_value=90, value=30, step=7)
        with fc_cols[1]:
            ml_model_type = st.selectbox("Predictive Algorithm", ["Ridge", "Random Forest"])
            
        # Execute forecasting model
        with st.spinner("Training ML Forecasting Pipeline..."):
            try:
                df_hist, df_fc, fc_metrics = ml_models.train_forecast_model(
                    df_txns_filtered, forecast_horizon=horizon, model_type=ml_model_type
                )
                
                # Accuracy Score Indicators
                acc_cols = st.columns(3)
                with acc_cols[0]:
                    r2_score_val = fc_metrics["R2"]
                    # Limit rendering bounds
                    r2_disp = max(0.0, r2_score_val) * 100
                    st.metric("Model Accuracy R² (Out-of-sample)", f"{r2_disp:.1f}%", help="R-squared score measured on validation test split. 100% is perfect fit.")
                with acc_cols[1]:
                    st.metric("Mean Absolute Error (Daily)", f"${fc_metrics['MAE']:.2f}", help="Average daily absolute sales variance in predictions.")
                with acc_cols[2]:
                    st.metric("Model Selected", fc_metrics["Model"])
                    
                # Plot Forecast
                st.subheader("Historical Sales & Future Projections")
                
                fig = go.Figure()
                
                # Historical Actuals
                fig.add_trace(go.Scatter(
                    x=df_hist["Date"], y=df_hist["Sales"],
                    mode="lines", name="Actual Daily Sales",
                    line=dict(color="#00d2c4", width=2)
                ))
                
                # Fitted Sales
                fig.add_trace(go.Scatter(
                    x=df_hist["Date"], y=df_hist["FittedSales"],
                    mode="lines", name="Fitted (In-sample)",
                    line=dict(color="#4b5563", width=1.5, dash="dot")
                ))
                
                # Predicted Future
                fig.add_trace(go.Scatter(
                    x=df_fc["Date"], y=df_fc["Forecast"],
                    mode="lines", name="Forecasted Sales",
                    line=dict(color="#fbbf24", width=3)
                ))
                
                # Confidence interval bounds
                fig.add_trace(go.Scatter(
                    x=df_fc["Date"].tolist() + df_fc["Date"].tolist()[::-1],
                    y=df_fc["UpperBound"].tolist() + df_fc["LowerBound"].tolist()[::-1],
                    fill='toself',
                    fillcolor='rgba(251, 191, 36, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo="skip",
                    showlegend=True,
                    name="95% Confidence Interval"
                ))
                
                fig.update_layout(
                    **plotly_layout_defaults,
                    xaxis_title="Date",
                    yaxis_title="Revenue ($)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    height=500
                )
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Failed to execute forecasting: {str(e)}")
    else:
        st.warning("Forecasting requires at least 30 days of data. Please adjust your date range filters in the sidebar.")

# ----------------------------------------------------
# TAB 7: RECOMMENDATIONS & OUTLIERS
# ----------------------------------------------------
with tabs[6]:
    st.header("Operational Actions & Anomalies")
    
    anom_control_cols = st.columns(2)
    with anom_control_cols[0]:
        anom_sensitivity = st.slider("Anomaly Sensitivity (Z-score / IQR factor)", min_value=1.0, max_value=3.0, value=1.5, step=0.1)
    with anom_control_cols[1]:
        anom_method = st.selectbox("Anomaly Detection Method", ["IQR", "Isolation Forest"])
        
    if len(df_txns_filtered) > 10:
        # Run anomaly detection
        df_anomalies = ml_models.detect_anomalies(df_txns_filtered, sensitivity=anom_sensitivity, method=anom_method)
        anom_subset = df_anomalies[df_anomalies["IsAnomaly"]]
        
        # Dual-column layout
        anom_cols = st.columns([1.2, 1.0])
        
        with anom_cols[0]:
            st.subheader("Daily Sales Anomaly Chart")
            
            fig = go.Figure()
            # Daily sales line
            fig.add_trace(go.Scatter(
                x=df_anomalies["Date"], y=df_anomalies["Sales"],
                mode="lines", name="Daily Sales", line=dict(color="#00d2c4", width=2)
            ))
            # Red scatter dots for anomalies
            if not anom_subset.empty:
                fig.add_trace(go.Scatter(
                    x=anom_subset["Date"], y=anom_subset["Sales"],
                    mode="markers", name="Anomalous Performance",
                    marker=dict(color="#ef4444", size=10, symbol="circle-x"),
                    text=anom_subset["Details"],
                    hovertemplate="<b>Date:</b> %{x}<br><b>Sales:</b> $%{y:.2f}<br><b>Issue:</b> %{text}<extra></extra>"
                ))
                
            fig.update_layout(
                **plotly_layout_defaults,
                xaxis_title="Date",
                yaxis_title="Revenue ($)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
        with anom_cols[1]:
            st.subheader(f"Detected Outliers ({len(anom_subset)} dates)")
            if not anom_subset.empty:
                st.dataframe(
                    anom_subset[["Date", "Sales", "Profit", "Orders", "Details"]]
                    .sort_values("Date", ascending=False)
                    .reset_index(drop=True),
                    use_container_width=True,
                    column_config={
                        "Sales": st.column_config.NumberColumn(format="$%.2f"),
                        "Profit": st.column_config.NumberColumn(format="$%.2f")
                    }
                )
            else:
                st.success("No anomalous performance dates detected under this sensitivity threshold.")
                
        # Historical Benchmarks Comparison
        st.subheader("Historical Benchmarks Analysis")
        bench_cols = st.columns(3)
        
        # Calculate current average daily sales
        avg_daily = df_txns_filtered.groupby("Order Date")["Sales"].sum().mean()
        # Prior period average daily sales
        avg_daily_prior = df_txns_prior.groupby("Order Date")["Sales"].sum().mean() if len(df_txns_prior) > 0 else 0
        
        # Profit Margins
        margin_prior = (df_txns_prior["Profit"].sum() / df_txns_prior["Sales"].sum() * 100) if len(df_txns_prior) > 0 else 0
        
        with bench_cols[0]:
            st.metric("Avg Daily Revenue (Selected)", f"${avg_daily:,.2f}", 
                      delta=f"{((avg_daily - avg_daily_prior) / avg_daily_prior * 100):+.2f}%" if avg_daily_prior > 0 else None)
        with bench_cols[1]:
            st.metric("Average Profit Margin", f"{kpis['margin']:.2f}%", 
                      delta=f"{kpis['margin_delta']:+.2f}%" if kpis['margin_delta'] is not None else None)
        with bench_cols[2]:
            st.metric("Web Traffic Conversion Rate", f"{kpis['conv_rate']:.2f}%",
                      delta=f"{kpis['conv_rate_delta']:+.2f}%" if kpis['conv_rate_delta'] is not None else None)
            
        # Comprehensive Actionable Recommendations list
        st.markdown("### Actionable Business Recommendations")
        _, all_recs = insights.generate_executive_insights(kpis, df_txns_filtered, df_traffic_filtered, df_fore_pred, df_anomalies)
        
        for i, rec in enumerate(all_recs):
            priority_class = f"rec-{rec['priority'].lower()}"
            badge_class = f"badge-{rec['priority'].lower()}"
            
            st.markdown(f"""
            <div class="rec-card {priority_class}">
                <div class="rec-title">
                    {i+1}. {rec['title']}
                    <span class="rec-badge {badge_class}">{rec['priority']} Priority</span>
                    <span style="font-size: 12px; font-weight: normal; color: #9ca3af; margin-left: 15px;">Category: <b>{rec['category']}</b></span>
                </div>
                <div style="font-size: 14px; color: #d1d5db; margin-top: 4px;">{rec['details']}</div>
                <div style="font-size: 13px; font-weight: 600; color: #00d2c4; margin-top: 6px;">Expected Impact: {rec['impact']}</div>
            </div>
            """, unsafe_allow_html=True)
            
    else:
        st.info("Insufficient data range to calculate anomalies and benchmarks.")

# ----------------------------------------------------
# TAB 8: DATA EXPLORER
# ----------------------------------------------------
with tabs[7]:
    st.header("Searchable Data Explorer")
    st.markdown("Inspect, search, and export the filtered transaction logs.")
    
    if len(df_txns_filtered) > 0:
        # Search & controls row
        exp_cols = st.columns([2, 1])
        with exp_cols[0]:
            search_query = st.text_input("🔍 Search product or customer name:", "")
        
        df_exp = df_txns_filtered.copy()
        if search_query:
            df_exp = df_exp[
                df_exp["Product Name"].str.contains(search_query, case=False, na=False) |
                df_exp["Customer ID"].str.contains(search_query, case=False, na=False) |
                df_exp["Order ID"].str.contains(search_query, case=False, na=False)
            ]
            
        # Statistics of shown selection
        st.caption(f"Showing {len(df_exp)} of {len(df_txns_filtered)} filtered transactions.")
        
        # Paginate display using streamlit dataframe
        st.dataframe(
            df_exp.reset_index(drop=True),
            use_container_width=True,
            column_config={
                "Order Date": st.column_config.DatetimeColumn(format="YYYY-MM-DD"),
                "Sales": st.column_config.NumberColumn(format="$%.2f"),
                "Profit": st.column_config.NumberColumn(format="$%.2f"),
                "Unit Price": st.column_config.NumberColumn(format="$%.2f"),
                "Unit Cost": st.column_config.NumberColumn(format="$%.2f"),
                "Discount": st.column_config.NumberColumn(format="%.2f")
            }
        )
        
        # Data Export Functionality
        st.subheader("📥 Export Reports & Summaries")
        exp_row = st.columns(3)
        
        with exp_row[0]:
            # Convert DF to CSV string
            csv_str = df_exp.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Transactions (CSV)",
                data=csv_str,
                file_name=f"filtered_transactions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
            
        with exp_row[1]:
            # Export to Excel utilizing openpyxl
            import io
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                df_exp.to_excel(writer, index=False, sheet_name="Transactions")
                # Add a sheet with statistics
                stats = pd.DataFrame({
                    "Metric": ["Total Sales", "Total Profit", "Avg Margin", "Unique Customers", "Total Orders"],
                    "Value": [
                        df_exp["Sales"].sum(), 
                        df_exp["Profit"].sum(), 
                        (df_exp["Profit"].sum() / df_exp["Sales"].sum() * 100) if df_exp["Sales"].sum() > 0 else 0,
                        df_exp["Customer ID"].nunique(),
                        df_exp["Order ID"].nunique()
                    ]
                })
                stats.to_excel(writer, index=False, sheet_name="Summary")
            
            st.download_button(
                label="📥 Download Excel Report (XLSX)",
                data=buffer.getvalue(),
                file_name=f"bi_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
            
        with exp_row[2]:
            # Let the user download the template file to see structure
            try:
                with open(excel_path, 'rb') as f:
                    excel_data = f.read()
                st.download_button(
                    label="📥 Download Sample Database (XLSX)",
                    data=excel_data,
                    file_name="sample_bi_database.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                    help="Use this template to model your custom spreadsheets."
                )
            except:
                st.info("Sample file loading...")
    else:
        st.info("No transaction data match filters to export.")
