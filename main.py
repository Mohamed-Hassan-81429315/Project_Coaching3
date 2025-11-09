# ============================================================
# Radiant Glow - Business Intelligence Dashboard (Final)
# ============================================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import datetime
import plotly.express as px

# ============================================================
# Page Setup
# ============================================================
st.set_page_config(
    page_title="Radiant Glow | Analytics Dashboard",
    page_icon="💎",
    layout="wide"
)

# ============================================================
# Load Data and Models
# ============================================================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("Radiant_Glow.csv")
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return pd.DataFrame()

@st.cache_resource
def load_models():
    try:
        model = joblib.load("best_model.pkl")
        scaler = joblib.load("scaler.pkl")
        features = joblib.load("features.pkl")
        return model, scaler, features
    except Exception:
        st.warning("⚠️ Model files not found. Prediction tools will be disabled.")
        return None, None, None

df = load_data()
model, scaler, features = load_models()

# ============================================================
# Dashboard Header
# ============================================================
st.markdown("""
<h1 style='text-align:center; color:#0078FF;'>💎 Radiant Glow Business Intelligence Dashboard</h1>
<p style='text-align:center; color:gray; font-size:16px;'>
Comprehensive insights into sales performance, marketing efficiency, and revenue predictions.
</p>
""", unsafe_allow_html=True)

# ============================================================
# Sidebar Filters
# ============================================================
st.sidebar.header("🔍 Filters")

if not df.empty:
    start_date = st.sidebar.date_input("Start Date", df['Date'].min())
    end_date = st.sidebar.date_input("End Date", df['Date'].max())
    service_filter = st.sidebar.multiselect("Service", sorted(df['Service'].unique()))
    category_filter = st.sidebar.multiselect("Category", sorted(df['Category'].unique()))
    channel_filter = st.sidebar.multiselect("Channel", sorted(df['Channel'].unique()))
    customer_filter = st.sidebar.multiselect("Customer Type", sorted(df['Customer Type'].unique()))

    filtered_df = df.copy()
    filtered_df = filtered_df[
        (filtered_df['Date'] >= pd.to_datetime(start_date)) &
        (filtered_df['Date'] <= pd.to_datetime(end_date))
    ]

    if service_filter:
        filtered_df = filtered_df[filtered_df['Service'].isin(service_filter)]
    if category_filter:
        filtered_df = filtered_df[filtered_df['Category'].isin(category_filter)]
    if channel_filter:
        filtered_df = filtered_df[filtered_df['Channel'].isin(channel_filter)]
    if customer_filter:
        filtered_df = filtered_df[filtered_df['Customer Type'].isin(customer_filter)]
else:
    st.error("No data found.")
    st.stop()

# ============================================================
# KPIs Section
# ============================================================
st.subheader("📊 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

total_revenue = filtered_df['Revenue'].sum()
total_profit = filtered_df['Profit'].sum()
ad_spend = filtered_df['Ad Spend'].sum()
conversions = filtered_df['Conversions'].sum()

# Safe average ticket
if conversions > 0:
    avg_ticket = total_revenue / conversions
else:
    avg_ticket = 0

roas = total_revenue / ad_spend if ad_spend > 0 else np.nan

col1.metric("Total Revenue", f"${total_revenue:,.2f}")
col2.metric("Average Ticket", f"${avg_ticket:,.2f}")
col3.metric("Ad Spend", f"${ad_spend:,.2f}")
col4.metric("ROAS (Revenue / Ad Spend)", f"{roas:.2f}" if not np.isnan(roas) else "N/A")

st.markdown("---")

# ============================================================
# Service Performance Overview
# ============================================================
st.subheader("💅 Service & Category Performance Overview")

if 'Service' in filtered_df and 'Revenue' in filtered_df:
    service_perf = filtered_df.groupby(['Category', 'Service'])[['Revenue', 'Profit']].sum().sort_values('Revenue', ascending=False).reset_index()
    fig_service = px.bar(service_perf, x='Service', y='Revenue', color='Category', text_auto=True,
                         title="Revenue by Service & Category", template="plotly_dark")
    st.plotly_chart(fig_service, use_container_width=True)

# ============================================================
# Marketing & Channel Efficiency
# ============================================================
st.subheader("🎯 Marketing & Channel Efficiency")

if 'Channel' in filtered_df and 'Revenue' in filtered_df:
    fig_ad = px.scatter(filtered_df, x='Ad Spend', y='Revenue', color='Channel',
                        size='Conversions', hover_data=['Service', 'Category'],
                        title="Ad Spend vs Revenue by Channel", template="plotly_dark")
    st.plotly_chart(fig_ad, use_container_width=True)

if 'Date' in filtered_df:
    trend = filtered_df.groupby('Date')[['Ad Spend', 'Revenue']].sum().reset_index()
    fig_trend = px.line(trend, x='Date', y=['Ad Spend', 'Revenue'],
                        title="Ad Spend & Revenue Over Time", markers=True, template="plotly_dark")
    st.plotly_chart(fig_trend, use_container_width=True)

# ============================================================
# Profitability Insights
# ============================================================
st.subheader("💹 Profitability by Category")

if 'Category' in filtered_df and 'Profit' in filtered_df:
    profit_perf = filtered_df.groupby('Category')['Profit'].sum().reset_index()
    fig_profit = px.pie(profit_perf, names='Category', values='Profit',
                        title="Profit Distribution by Category", hole=0.4, template="plotly_dark")
    st.plotly_chart(fig_profit, use_container_width=True)

# ============================================================
# AI Revenue Prediction – Enhanced Professional Layout
# ============================================================
st.markdown("## 🤖 AI Revenue Prediction Assistant")
st.markdown("""
<p style='color:gray; font-size:15px;'>
Use this intelligent assistant to estimate expected daily revenue based on your marketing and service parameters.
</p>
""", unsafe_allow_html=True)

if model is not None:
    st.markdown("### ⚙️ Input Business Parameters")
    with st.container():
        st.markdown("<div style='border: 1px solid #2e2e2e; border-radius: 10px; padding: 15px; background-color: #111;'>", unsafe_allow_html=True)
        with st.form("ai_prediction_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                date = st.date_input("📅 Date", datetime.date.today())
                time_of_day = st.selectbox("🕓 Time of Day", ['Morning', 'Afternoon', 'Evening', 'Night'])
                category = st.selectbox("🏷️ Category", ['Pastries', 'Repair', 'Beverages', 'Hair', 'Clothing'])
            with col2:
                service = st.selectbox("💅 Service", ['Croissant', 'Coffee', 'Haircut', 'Plumbing', 'Dress'])
                channel = st.selectbox("📢 Channel", ['App', 'Online', 'In-Store', 'Phone'])
                customer = st.selectbox("👤 Customer Type", ['New', 'Returning'])
            with col3:
                ad_spend = st.number_input("💸 Ad Spend ($)", min_value=0.0, step=0.5)
                conversions = st.number_input("📈 Conversions", min_value=0, step=1)
                cost = st.number_input("💰 Cost ($)", min_value=0.0, step=0.5)

            submitted = st.form_submit_button("🚀 Predict Daily Revenue", use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

        if submitted:
            today = pd.Timestamp.today()
            reservation_period_years = round((today - pd.to_datetime(date)).days / 365, 2)

            # Encoding mappings
            encode = lambda v, m: m.get(v, 0)
            time_map = {'Morning': 0, 'Afternoon': 1, 'Evening': 2, 'Night': 3}
            channel_map = {'App': 0, 'Online': 1, 'In-Store': 2, 'Phone': 3}
            customer_map = {'New': 0, 'Returning': 1}
            category_map = {'Pastries': 0, 'Repair': 1, 'Beverages': 2, 'Hair': 3, 'Clothing': 4}
            service_map = {'Croissant': 0, 'Coffee': 1, 'Haircut': 2, 'Plumbing': 3, 'Dress': 4}

            input_df = pd.DataFrame([{
                'Time of Day': encode(time_of_day, time_map),
                'Channel': encode(channel, channel_map),
                'Category': encode(category, category_map),
                'Service': encode(service, service_map),
                'Ad Spend': ad_spend,
                'Conversions': conversions,
                'Cost': cost,
                'Customer Type': encode(customer, customer_map),
                'Reservation_period_years': reservation_period_years,
                'Profit': 0.0
            }])

            for col in features:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[features]

            scaled_input = scaler.transform(input_df)
            predicted_revenue = float(model.predict(scaled_input)[0])

            # Calculations
            profit_est = predicted_revenue - cost
            roi = ((predicted_revenue - ad_spend) / ad_spend * 100) if ad_spend > 0 else 0
            roas = (predicted_revenue / ad_spend) if ad_spend > 0 else 0

            st.markdown("### 📈 Predicted Results")
            with st.container():
                st.markdown("<div style='border: 1px solid #2e2e2e; border-radius: 10px; padding: 15px; background-color: #0f0f0f;'>", unsafe_allow_html=True)

                kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                kpi1.metric("Predicted Daily Revenue", f"${predicted_revenue:,.2f}")
                kpi2.metric("Estimated Profit", f"${profit_est:,.2f}")
                kpi3.metric("ROAS", f"{roas:.2f}x")
                kpi4.metric("ROI", f"{roi:.2f}%")

                st.markdown("</div>", unsafe_allow_html=True)

            # Visualization
            vis_data = pd.DataFrame({
                'Metric': ['Predicted Revenue', 'Ad Spend', 'Cost', 'Estimated Profit'],
                'Value': [predicted_revenue, ad_spend, cost, profit_est]
            })
            fig_pred = px.bar(
                vis_data, 
                x='Metric', 
                y='Value', 
                text_auto=True, 
                color='Metric',
                title="AI-Predicted Financial Breakdown",
                template="plotly_dark"
            )
            fig_pred.update_layout(
                title_x=0.5,
                showlegend=False,
                font=dict(size=13),
                margin=dict(l=20, r=20, t=50, b=20)
            )
            st.plotly_chart(fig_pred, use_container_width=True)
else:
    st.info("⚙️ Upload your trained model files to enable AI revenue prediction.")


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.divider()
st.caption("All Rights Reserved© 2025 | Radiant Glow Analytics.")
