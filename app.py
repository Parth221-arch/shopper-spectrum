import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
from fpdf import FPDF

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)



@st.cache_resource
def load_models():
    scaler, kmeans, similarity_df, label_map = None, None, None, {}
    if os.path.exists('scaler.pkl'):
        with open('scaler.pkl', 'rb') as f: scaler = pickle.load(f)
    if os.path.exists('kmeans_model.pkl'):
        with open('kmeans_model.pkl', 'rb') as f: kmeans = pickle.load(f)
    if os.path.exists('similarity_matrix.pkl'):
        similarity_df = pd.read_pickle('similarity_matrix.pkl')
    if os.path.exists('label_map.pkl'):
        with open('label_map.pkl', 'rb') as f: label_map = pickle.load(f)
    return scaler, kmeans, similarity_df, label_map

@st.cache_data
def load_dashboard_data():
    summary, rfm, eda = None, None, None
    if os.path.exists('summary_stats.pkl'):
        with open('summary_stats.pkl', 'rb') as f: summary = pickle.load(f)
    if os.path.exists('rfm_data.pkl'):
        rfm = pd.read_pickle('rfm_data.pkl')
    if os.path.exists('eda_data.pkl'):
        eda = pd.read_pickle('eda_data.pkl')
    return summary, rfm, eda

scaler, kmeans, similarity_df, label_map = load_models()
summary, rfm, eda = load_dashboard_data()

def format_metric(num, prefix=''):
    if isinstance(num, str): return num
    if num >= 1_000_000:
        return f"{prefix}{num/1_000_000:.1f}M"
    elif num >= 1_000:
        return f"{prefix}{num/1_000:.1f}K"
    else:
        return f"{prefix}{num:,.0f}"


CHART_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color='#C9D1D9', size=12),
    margin=dict(l=20, r=20, t=10, b=20),
    xaxis=dict(gridcolor='#21262D', zerolinecolor='#21262D'),
    yaxis=dict(gridcolor='#21262D', zerolinecolor='#21262D'),
    legend=dict(font=dict(color='#C9D1D9')),
)
COLORS_SEQ = ['#1F6FEB', '#8B5CF6', '#EC4899', '#10B981', '#F59E0B', '#EF4444', '#06B6D4', '#F97316']

st.sidebar.title("🛍️ Shopper Spectrum")
st.sidebar.write("Customer Intelligence Platform")

st.sidebar.header("OVERVIEW")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📊 Dashboard", "📈 RFM Analysis", "🛒 Recommendations", "👥 Segmentation", "💡 Insights", "📑 Pro Evaluation"],
    label_visibility="collapsed"
)

if page == "🏠 Home":
    st.title("🛍️ Shopper Spectrum")
    st.write("Customer segmentation and product recommendation engine for e-commerce intelligence")

    if summary:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("👥 Customers", format_metric(summary["total_customers"]))
        c2.metric("🧾 Transactions", format_metric(summary["total_transactions"]))
        c3.metric("💰 Revenue", format_metric(summary["total_revenue"], '$'))
        c4.metric("📦 Products", format_metric(summary["total_products"]))
        c5.metric("💳 Avg Order", format_metric(summary["avg_order_value"], '$'))
        c6.metric("🌍 Top Country", 'UK' if summary['top_country'] == 'United Kingdom' else summary['top_country'])

    if eda is not None:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):

                st.subheader("Top 10 Selling Products")
                top_prod = eda.groupby('Description')['Quantity'].sum().nlargest(10).reset_index()
                top_prod['Description'] = top_prod['Description'].apply(lambda x: x[:15] + '...' if len(x) > 15 else x)
                fig = px.bar(top_prod, x='Quantity', y='Description', orientation='h',
                             color_discrete_sequence=['#10B981'])
                fig.update_layout(**CHART_LAYOUT)
                fig.update_yaxes(autorange='reversed', gridcolor='#21262D')
                st.plotly_chart(fig, use_container_width=True)
            

        with c2:
            with st.container(border=True):

                st.subheader("Revenue by Country")
                top_country = eda.groupby('Country')['TotalAmount'].sum().nlargest(10).reset_index()
                fig = px.bar(top_country, x='TotalAmount', y='Country', orientation='h',
                             color_discrete_sequence=['#1F6FEB'])
                fig.update_layout(**CHART_LAYOUT)
                fig.update_yaxes(autorange='reversed', gridcolor='#21262D')
                st.plotly_chart(fig, use_container_width=True)
            

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):

                st.subheader("Monthly Revenue Trend")
                monthly = eda.groupby(eda['InvoiceDate'].dt.to_period('M'))['TotalAmount'].sum().reset_index()
                monthly['InvoiceDate'] = monthly['InvoiceDate'].astype(str)
                fig = px.area(monthly, x='InvoiceDate', y='TotalAmount',
                              color_discrete_sequence=['#8B5CF6'])
                fig.update_traces(fill='tozeroy', line=dict(width=2.5))
                fig.update_layout(**CHART_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
            

        with c2:
            with st.container(border=True):

                st.subheader("Top 10 Customers by Spend")
                top_cust = eda.groupby('CustomerID')['TotalAmount'].sum().nlargest(10).reset_index()
                top_cust['CustomerID'] = top_cust['CustomerID'].astype(str)
                fig = px.bar(top_cust, x='CustomerID', y='TotalAmount',
                             color_discrete_sequence=['#F59E0B'])
                fig.update_layout(**CHART_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
            


elif page == "📊 Dashboard":
    st.title("📊 Dashboard")
    st.write("Real-time overview of transactions, products, and customer purchase patterns")

    if eda is not None:
        if summary:
            c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("👥 Customers", format_metric(summary["total_customers"]))
        c2.metric("🧾 Transactions", format_metric(summary["total_transactions"]))
        c3.metric("💰 Revenue", format_metric(summary["total_revenue"], '$'))
        c4.metric("📦 Products", format_metric(summary["total_products"]))
        c5.metric("💳 Avg Order", format_metric(summary["avg_order_value"], '$'))
        c6.metric("🌍 Top Country", 'UK' if summary['top_country'] == 'United Kingdom' else summary['top_country'])

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):

                st.subheader("Orders by Country")
                country_orders = eda.groupby('Country')['InvoiceNo'].nunique().nlargest(5).reset_index()
                country_orders.columns = ['Country', 'Orders']
                fig = px.pie(country_orders, names='Country', values='Orders',
                             hole=0.45, color_discrete_sequence=COLORS_SEQ)
                fig.update_traces(textposition='inside', textinfo='percent+label',
                                  textfont_size=13)
                fig.update_layout(**CHART_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
            

        with c2:
            with st.container(border=True):

                st.subheader("Top Products by Revenue")
                top_prod_rev = eda.groupby('Description')['TotalAmount'].sum().nlargest(8).reset_index()
                top_prod_rev['Description'] = top_prod_rev['Description'].apply(lambda x: x[:15] + '...' if len(x) > 15 else x)
                fig = px.bar(top_prod_rev, x='TotalAmount', y='Description', orientation='h',
                             color_discrete_sequence=['#06B6D4'])
                fig.update_layout(**CHART_LAYOUT)
                fig.update_yaxes(autorange='reversed', gridcolor='#21262D')
                st.plotly_chart(fig, use_container_width=True)
            

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):

                st.subheader("Monthly Order Count")
                monthly_orders = eda.groupby(eda['InvoiceDate'].dt.to_period('M'))['InvoiceNo'].nunique().reset_index()
                monthly_orders['InvoiceDate'] = monthly_orders['InvoiceDate'].astype(str)
                fig = px.line(monthly_orders, x='InvoiceDate', y='InvoiceNo', markers=True,
                              color_discrete_sequence=['#EC4899'])
                fig.update_traces(line=dict(width=3))
                fig.update_layout(**CHART_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
            

        with c2:
            with st.container(border=True):

                st.subheader("Price Distribution")
                fig = px.histogram(eda[eda['UnitPrice'] < 20], x='UnitPrice', nbins=40,
                                   color_discrete_sequence=['#F59E0B'])
                fig.update_layout(**CHART_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
            
    else:
        st.warning("⚠️ Data not found. Please run `train_models.py` first.")


elif page == "📈 RFM Analysis":
    st.title("📈 RFM Cluster Analysis")
    st.write("Visualize how customers are distributed across Recency, Frequency, and Monetary segments")

    if rfm is not None:
        seg_colors = {'High-Value': '#10B981', 'Regular': '#1F6FEB', 'Occasional': '#F59E0B', 'At-Risk': '#EF4444'}
        seg_counts = rfm['Segment'].value_counts()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🌟 High-Value", seg_counts.get('High-Value', 0))
        c2.metric("✅ Regular", seg_counts.get('Regular', 0))
        c3.metric("⏳ Occasional", seg_counts.get('Occasional', 0))
        c4.metric("⚠️ At-Risk", seg_counts.get('At-Risk', 0))

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):

                st.subheader("Customer Segment Distribution")
                fig = px.pie(rfm, names='Segment', hole=0.45,
                             color='Segment', color_discrete_map=seg_colors)
                fig.update_traces(textposition='inside', textinfo='percent+label', textfont_size=13)
                fig.update_layout(**CHART_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
            

        with c2:
            with st.container(border=True):

                st.subheader("Recency vs Monetary")
                fig = px.scatter(rfm, x='Recency', y='Monetary', color='Segment',
                                 size='Frequency', color_discrete_map=seg_colors,
                                 opacity=0.7, size_max=16)
                fig.update_layout(**CHART_LAYOUT)
                st.plotly_chart(fig, use_container_width=True)
            

        c1, c2, c3 = st.columns(3)
        for col, metric in zip([c1, c2, c3], ['Recency', 'Frequency', 'Monetary']):
            with col:
                with st.container(border=True):

                    st.markdown(f'<div class="chart-title">{metric} by Segment</div>', unsafe_allow_html=True)
                    fig = px.box(rfm, x='Segment', y=metric, color='Segment',
                                 color_discrete_map=seg_colors)
                    fig.update_layout(**CHART_LAYOUT, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                

        with st.container(border=True):

            st.subheader("Average RFM per Segment")
            cluster_avg = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().round(1)
            fig = go.Figure(data=go.Heatmap(
                z=cluster_avg.values,
                x=cluster_avg.columns.tolist(),
                y=cluster_avg.index.tolist(),
                colorscale='Viridis',
                texttemplate='%{z}',
                textfont=dict(size=14, color='white'),
            ))
            fig.update_layout(**CHART_LAYOUT, height=320)
            st.plotly_chart(fig, use_container_width=True)
        
    else:
        st.warning("⚠️ RFM data not found. Please run `train_models.py` first.")


elif page == "🛒 Recommendations":
    st.title("🛒 Product Recommender")
    st.write("Find similar products using item-based collaborative filtering")

    if similarity_df is not None:
        product_names = sorted(similarity_df.index.tolist())
        product_name = st.selectbox("🔎 Search for a product", options=[""] + product_names)

        if st.button("✨ Get Recommendations"):
            if product_name and product_name in product_names:
                sim_scores = similarity_df[product_name]
                top_5 = sim_scores.sort_values(ascending=False).iloc[1:6]

                with st.container(border=True):

                    st.subheader("Similarity Scores")
                    fig = px.bar(x=top_5.values, y=top_5.index, orientation='h',
                                 color=top_5.values, color_continuous_scale=['#1F6FEB', '#8B5CF6'],
                                 labels={'x': 'Cosine Similarity', 'y': 'Product'})
                    fig.update_layout(**{k: v for k, v in CHART_LAYOUT.items() if k != 'yaxis'}, coloraxis_showscale=False)
                    fig.update_yaxes(autorange='reversed', gridcolor='#21262D')
                    st.plotly_chart(fig, use_container_width=True)
                

                st.markdown("### Recommended Products")
                for i, (prod, score) in enumerate(zip(top_5.index, top_5.values), 1):
                    st.info(f"#{i} 📦 { prod } (Score: { score:.4f })")
            else:
                st.error("Please select a valid product from the list.")
    else:
        st.warning("⚠️ Similarity matrix not found. Please run `train_models.py` first.")


elif page == "👥 Segmentation":
    st.title("👥 Customer Segmentation")
    st.write("Input RFM values to predict which segment a customer belongs to")

    c1, c2, c3 = st.columns(3)
    with c1:
        recency = st.slider("📅 Recency (days since last purchase)", 0, 400, 30)
    with c2:
        frequency = st.slider("🔄 Frequency (total purchases)", 1, 500, 10)
    with c3:
        monetary = st.slider("💵 Monetary (total spend $)", 0, 50000, 500, step=100)

    if st.button("🔍 Predict Segment"):
        if scaler is not None and kmeans is not None:
            input_data = pd.DataFrame([[recency, frequency, monetary]],
                                      columns=['Recency', 'Frequency', 'Monetary'])
            input_scaled = scaler.transform(input_data)
            cluster_id = kmeans.predict(input_scaled)[0]

            segment = label_map.get(cluster_id, 'Unknown')
            seg_colors = {'High-Value': '#10B981', 'Regular': '#1F6FEB', 'Occasional': '#F59E0B', 'At-Risk': '#EF4444'}
            seg_icons = {'High-Value': '🌟', 'Regular': '✅', 'Occasional': '⏳', 'At-Risk': '⚠️'}
            color = seg_colors.get(segment, '#1F6FEB')
            icon = seg_icons.get(segment, '📌')
            r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)

            st.success(f"{ icon } { segment } Shopper")
            st.write(f"Recency: { recency } days · Frequency: { frequency } purchases · Monetary: ${ monetary:, }")

            with st.container(border=True):

                st.subheader("Your Input vs Cluster Center")
                centers_df = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_),
                                          columns=['Recency', 'Frequency', 'Monetary'])
                categories = ['Recency', 'Frequency', 'Monetary']
                center = centers_df.iloc[cluster_id]

                fig = go.Figure()
                fig.add_trace(go.Scatterpolar(
                    r=[recency, frequency, monetary],
                    theta=categories, fill='toself', name='Your Input',
                    line=dict(color='#EC4899', width=2.5),
                    fillcolor='rgba(236,72,153,0.15)'
                ))
                fig.add_trace(go.Scatterpolar(
                    r=[center['Recency'], center['Frequency'], center['Monetary']],
                    theta=categories, fill='toself', name=f'{segment} Center',
                    line=dict(color=color, width=2.5),
                    fillcolor=f'rgba({r},{g},{b},0.15)'
                ))
                fig.update_layout(
                    polar=dict(
                        bgcolor='rgba(0,0,0,0)',
                        radialaxis=dict(visible=True, gridcolor='#21262D', color='#57606A'),
                        angularaxis=dict(gridcolor='#21262D', color='#1F2328'),
                    ),
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(family='Inter', color='#1F2328'),
                    margin=dict(l=40, r=40, t=20, b=40),
                    showlegend=True, legend=dict(font=dict(color='#1F2328'))
                )
                st.plotly_chart(fig, use_container_width=True)
            
        else:
            st.warning("⚠️ Models not found. Please run `train_models.py` first.")

elif page == "💡 Insights":
    st.title("💡 Insights & Conclusions")
    st.write("Data-driven conclusions and strategic recommendations derived from your customer data")

    if rfm is not None and eda is not None and summary is not None:
        high_value_pct = len(rfm[rfm['Segment'] == 'High-Value']) / len(rfm) * 100
        at_risk_pct = len(rfm[rfm['Segment'] == 'At-Risk']) / len(rfm) * 100
        regular_pct = len(rfm[rfm['Segment'] == 'Regular']) / len(rfm) * 100
        occasional_pct = len(rfm[rfm['Segment'] == 'Occasional']) / len(rfm) * 100
        top_country_rev = eda[eda['Country'] == summary['top_country']]['TotalAmount'].sum()
        country_dependency = (top_country_rev / summary['total_revenue']) * 100
        top_10_products_rev = eda.groupby('Description')['TotalAmount'].sum().nlargest(10).sum()
        product_concentration = (top_10_products_rev / summary['total_revenue']) * 100
        seg_counts = rfm['Segment'].value_counts()
        num_segments = len(seg_counts)
        biggest_seg = seg_counts.index[0]
        biggest_seg_pct = seg_counts.iloc[0] / len(rfm) * 100
        avg_recency = rfm['Recency'].mean()
        avg_frequency = rfm['Frequency'].mean()
        avg_monetary = rfm['Monetary'].mean()
        top_countries = eda.groupby('Country')['TotalAmount'].sum().nlargest(3)

        with st.container(border=True):
            st.subheader("📋 Executive Summary")
            st.markdown(f'''
**Total Revenue:** {format_metric(summary["total_revenue"], "&#36;")} &nbsp;|&nbsp; **Transactions:** {summary["total_transactions"]:,} &nbsp;|&nbsp; **AOV:** &#36;{summary["avg_order_value"]:,.2f}

The business serves **{summary["total_customers"]:,}** unique customers across **{eda["Country"].nunique()}** countries, selling **{summary["total_products"]:,}** distinct products. The dominant market is **{summary["top_country"]}** which accounts for **{country_dependency:.1f}%** of total revenue.
            ''', unsafe_allow_html=True)

        with st.container(border=True):
            st.subheader("👥 Customer Segmentation Health")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("🟢 High-Value", f"{high_value_pct:.1f}%", "Top spenders")
            c2.metric("🔵 Regular", f"{regular_pct:.1f}%", "Steady buyers")
            c3.metric("🟡 Occasional", f"{occasional_pct:.1f}%", "Infrequent buyers")
            c4.metric("🔴 At-Risk", f"{at_risk_pct:.1f}%", "Churning customers", delta_color="inverse")
            st.markdown(f'''
---
**Shopper Spectrum Conclusion:** The customer base has **{num_segments}** distinct behavioral segments identified via Shopper Spectrum's K-Means ML clustering on RFM features. The core segment is **"{biggest_seg}"**, driving **{biggest_seg_pct:.1f}%** of your retail traffic. Average customer recency is **{avg_recency:.0f} days**, purchase frequency is **{avg_frequency:.1f} orders**, and average monetary value is **${avg_monetary:,.2f}**.

**Shopper Spectrum Retail Recommendations:**
- 🟢 **High-Value ({high_value_pct:.1f}%):** These are your retail champions. Launch a Shopper Spectrum VIP loyalty tier offering early access to seasonal merchandising and exclusive e-commerce discounts to maximize LTV.
- 🔵 **Regular ({regular_pct:.1f}%):** Consistent, steady shoppers. Introduce a points-based reward ecosystem to incentivize larger basket sizes during checkout.
- 🟡 **Occasional ({occasional_pct:.1f}%):** Low-frequency seasonal buyers. Deploy Shopper Spectrum's AI-driven email campaigns featuring hyper-personalized product recommendations.
- 🔴 **At-Risk ({at_risk_pct:.1f}%):** Shoppers showing severe churn signals. Trigger automated win-back sequences with aggressive 15-20% discount incentives before they defect to competitors.
            ''')

        with st.container(border=True):
            st.subheader("🌍 Geographic Revenue Analysis")
            for i, (country, rev) in enumerate(top_countries.items()):
                pct = (rev / summary['total_revenue']) * 100
                icon = ["🥇", "🥈", "🥉"][i]
                st.markdown(f"{icon} **{country}** — {format_metric(rev, '$')} ({pct:.1f}% of revenue)")
            st.markdown(f'''
---
**Shopper Spectrum Conclusion:** E-commerce revenue is **{'dangerously concentrated' if country_dependency > 70 else 'moderately diversified'}**. {summary['top_country']} dominates your retail footprint with **{country_dependency:.1f}%** of all online sales, exposing the supply chain to significant single-market volatility.

**Shopper Spectrum Retail Recommendations:**
- Reallocate digital ad spend (Meta/Google Ads) toward **{top_countries.index[1]}** and **{top_countries.index[2]}** to rapidly scale secondary markets.
- Deploy localized pricing strategies and shipping subsidies to improve conversion rates outside of {summary['top_country']}.
- Set a corporate KPI to reduce primary market retail dependency below 60% by Q4.
            ''')

        with st.container(border=True):
            st.subheader("📦 Product Intelligence")
            top_5_products = eda.groupby('Description')['TotalAmount'].sum().nlargest(5)
            for i, (prod, rev) in enumerate(top_5_products.items()):
                st.markdown(f"**{i+1}.** {prod} — {format_metric(rev, '$')}")
            st.markdown(f'''
---
**Shopper Spectrum Conclusion:** Out of **{summary['total_products']:,}** active SKUs in the catalog, your Top 10 flagship items generate **{product_concentration:.1f}%** of total e-commerce revenue. This represents {'a severe' if product_concentration > 30 else 'a moderate'} inventory concentration risk.

**Shopper Spectrum Retail Recommendations:**
- Leverage the **Shopper Spectrum AI Recommendation Engine** (sidebar → 🛒 Recommendations) to dynamically inject cross-sell opportunities at checkout.
- Construct "Frequently Bought Together" merchandising bundles to force-pair slow-moving SKUs with these top 10 hero products.
- Fortify supply chain logistics for these hero SKUs—a stockout event here would catastrophically impact quarterly revenue.
            ''')

        with st.container(border=True):
            st.subheader("🏆 Overall Business Verdict")
            health_score = min(100, int(high_value_pct * 1.5 + (100 - at_risk_pct) * 0.5 + (100 - country_dependency) * 0.3))
            if health_score >= 70:
                verdict = "🟢 STRONG"
                verdict_text = "The business demonstrates strong fundamentals with a healthy high-value customer base and solid revenue generation."
            elif health_score >= 45:
                verdict = "🟡 MODERATE"
                verdict_text = "The business has room for improvement. Focus on customer retention and geographic diversification."
            else:
                verdict = "🔴 NEEDS ATTENTION"
                verdict_text = "Significant risks detected. Immediate action is required on customer churn and revenue diversification."
            st.markdown(f"### Shopper Spectrum Health Score: **{health_score}/100** — {verdict}")
            st.markdown(verdict_text)
            st.info("💡 Navigate to **📑 Pro Evaluation** in the sidebar to export this Shopper Spectrum retail analysis as a corporate PDF report.")
    else:
        st.warning("⚠️ Data not found. Please run `train_models.py` first.")

elif page == "📑 Pro Evaluation":
    st.title("📑 Pro Evaluation Report")
    st.write("Generate and download a professional PDF report with full business analysis")

    if rfm is not None and eda is not None and summary is not None:
        high_value_pct = len(rfm[rfm['Segment'] == 'High-Value']) / len(rfm) * 100
        at_risk_pct = len(rfm[rfm['Segment'] == 'At-Risk']) / len(rfm) * 100
        regular_pct = len(rfm[rfm['Segment'] == 'Regular']) / len(rfm) * 100
        occasional_pct = len(rfm[rfm['Segment'] == 'Occasional']) / len(rfm) * 100
        top_country_rev = eda[eda['Country'] == summary['top_country']]['TotalAmount'].sum()
        country_dependency = (top_country_rev / summary['total_revenue']) * 100
        top_10_products_rev = eda.groupby('Description')['TotalAmount'].sum().nlargest(10).sum()
        product_concentration = (top_10_products_rev / summary['total_revenue']) * 100
        seg_counts = rfm['Segment'].value_counts()
        num_segments = len(seg_counts)
        biggest_seg = seg_counts.index[0]
        biggest_seg_pct = seg_counts.iloc[0] / len(rfm) * 100
        avg_recency = rfm['Recency'].mean()
        avg_frequency = rfm['Frequency'].mean()
        avg_monetary = rfm['Monetary'].mean()
        top_countries = eda.groupby('Country')['TotalAmount'].sum().nlargest(5)
        top_5_products = eda.groupby('Description')['TotalAmount'].sum().nlargest(5)
        health_score = min(100, int(high_value_pct * 1.5 + (100 - at_risk_pct) * 0.5 + (100 - country_dependency) * 0.3))

        with st.container(border=True):
            st.subheader("Report Preview")
            st.markdown(f'''
| Metric | Value |
|---|---|
| Total Revenue | {format_metric(summary['total_revenue'], '$')} |
| Total Transactions | {summary['total_transactions']:,} |
| Unique Customers | {summary['total_customers']:,} |
| Average Order Value | ${summary['avg_order_value']:,.2f} |
| Unique Products | {summary['total_products']:,} |
| Top Market | {summary['top_country']} ({country_dependency:.1f}%) |
| High-Value Customers | {high_value_pct:.1f}% |
| Regular Customers | {regular_pct:.1f}% |
| Occasional Customers | {occasional_pct:.1f}% |
| At-Risk Customers | {at_risk_pct:.1f}% |
| Customer Segments | {num_segments} |
| Business Health Score | {health_score}/100 |
            ''')

        def generate_pdf():
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=20)

            pdf.add_page()
            pdf.set_fill_color(13, 17, 23)
            pdf.rect(0, 0, 210, 297, 'F')
            pdf.set_font('Helvetica', 'B', 36)
            pdf.set_text_color(230, 237, 243)
            pdf.ln(80)
            pdf.cell(0, 20, 'Shopper Spectrum', ln=True, align='C')
            pdf.set_font('Helvetica', '', 16)
            pdf.set_text_color(139, 148, 158)
            pdf.cell(0, 12, 'Pro Evaluation Report', ln=True, align='C')
            pdf.ln(10)
            pdf.set_draw_color(33, 38, 45)
            pdf.line(40, pdf.get_y(), 170, pdf.get_y())
            pdf.ln(10)
            pdf.set_font('Helvetica', '', 12)
            pdf.cell(0, 8, 'Customer Intelligence Platform', ln=True, align='C')
            pdf.cell(0, 8, f'Generated: {pd.Timestamp.now().strftime("%B %d, %Y at %I:%M %p")}', ln=True, align='C')

            pdf.add_page()
            pdf.set_fill_color(255, 255, 255)
            pdf.rect(0, 0, 210, 297, 'F')
            pdf.set_text_color(31, 35, 40)
            pdf.set_font('Helvetica', 'B', 22)
            pdf.cell(0, 14, '1. Executive Summary', ln=True)
            pdf.ln(4)
            pdf.set_draw_color(31, 111, 235)
            pdf.set_line_width(0.8)
            pdf.line(10, pdf.get_y(), 80, pdf.get_y())
            pdf.ln(8)
            pdf.set_font('Helvetica', '', 11)
            pdf.set_text_color(55, 65, 81)
            pdf.multi_cell(0, 7, f'Total Revenue: {format_metric(summary["total_revenue"], "$")}\nTotal Transactions: {summary["total_transactions"]:,}\nAverage Order Value: ${summary["avg_order_value"]:,.2f}\nUnique Customers: {summary["total_customers"]:,}\nUnique Products: {summary["total_products"]:,}\nCountries Served: {eda["Country"].nunique()}')
            pdf.ln(6)
            pdf.set_font('Helvetica', '', 10)
            pdf.set_text_color(75, 85, 99)
            pdf.multi_cell(0, 6, f'The business serves {summary["total_customers"]:,} unique customers across {eda["Country"].nunique()} countries, selling {summary["total_products"]:,} distinct products. The dominant market is {summary["top_country"]} which accounts for {country_dependency:.1f}% of total revenue.')

            pdf.ln(12)
            pdf.set_text_color(31, 35, 40)
            pdf.set_font('Helvetica', 'B', 22)
            pdf.cell(0, 14, '2. Customer Health (RFM Analysis)', ln=True)
            pdf.ln(4)
            pdf.set_draw_color(139, 92, 246)
            pdf.line(10, pdf.get_y(), 80, pdf.get_y())
            pdf.ln(8)
            pdf.set_font('Helvetica', '', 11)
            pdf.set_text_color(55, 65, 81)
            pdf.multi_cell(0, 7, f'High-Value: {high_value_pct:.1f}% of customers\nRegular: {regular_pct:.1f}% of customers\nOccasional: {occasional_pct:.1f}% of customers\nAt-Risk: {at_risk_pct:.1f}% of customers\nTotal Segments: {num_segments}\nLargest Segment: "{biggest_seg}" ({biggest_seg_pct:.1f}%)\nAvg Recency: {avg_recency:.0f} days\nAvg Frequency: {avg_frequency:.1f} orders\nAvg Monetary: ${avg_monetary:,.2f}')
            pdf.ln(6)
            pdf.set_font('Helvetica', 'B', 12)
            pdf.set_text_color(31, 35, 40)
            pdf.cell(0, 8, 'Conclusion:', ln=True)
            pdf.set_font('Helvetica', '', 10)
            pdf.set_text_color(75, 85, 99)
            pdf.multi_cell(0, 6, f'The customer base has {num_segments} distinct behavioral segments. {high_value_pct:.1f}% are High-Value top spenders, while {at_risk_pct:.1f}% are At-Risk and showing signs of churn. {regular_pct:.1f}% are Regular steady buyers and {occasional_pct:.1f}% are Occasional infrequent purchasers. Recommendation: Retain High-Value customers via a VIP loyalty program, re-engage At-Risk customers through targeted win-back campaigns with 15-20% discount incentives, and nurture Occasional buyers with personalized product recommendations.')

            pdf.add_page()
            pdf.set_fill_color(255, 255, 255)
            pdf.rect(0, 0, 210, 297, 'F')
            pdf.set_text_color(31, 35, 40)
            pdf.set_font('Helvetica', 'B', 22)
            pdf.cell(0, 14, '3. Geographic Revenue Analysis', ln=True)
            pdf.ln(4)
            pdf.set_draw_color(236, 72, 153)
            pdf.line(10, pdf.get_y(), 80, pdf.get_y())
            pdf.ln(8)
            pdf.set_font('Helvetica', '', 11)
            pdf.set_text_color(55, 65, 81)
            for country, rev in top_countries.items():
                pct = (rev / summary['total_revenue']) * 100
                pdf.cell(0, 7, f'{country}: {format_metric(rev, "$")} ({pct:.1f}% of revenue)', ln=True)
            pdf.ln(6)
            pdf.set_font('Helvetica', 'B', 12)
            pdf.set_text_color(31, 35, 40)
            pdf.cell(0, 8, 'Conclusion:', ln=True)
            pdf.set_font('Helvetica', '', 10)
            pdf.set_text_color(75, 85, 99)
            concentration = 'highly concentrated' if country_dependency > 70 else 'moderately diversified'
            pdf.multi_cell(0, 6, f'Revenue is {concentration}. {summary["top_country"]} dominates with {country_dependency:.1f}% of sales, creating a significant single-market risk. Recommendation: Increase digital marketing spend in secondary markets and explore localized pricing strategies to reduce geographic dependency below 60% within 12 months.')

            pdf.ln(12)
            pdf.set_text_color(31, 35, 40)
            pdf.set_font('Helvetica', 'B', 22)
            pdf.cell(0, 14, '4. Product Intelligence', ln=True)
            pdf.ln(4)
            pdf.set_draw_color(16, 185, 129)
            pdf.line(10, pdf.get_y(), 80, pdf.get_y())
            pdf.ln(8)
            pdf.set_font('Helvetica', '', 11)
            pdf.set_text_color(55, 65, 81)
            for i, (prod, rev) in enumerate(top_5_products.items()):
                name = prod[:40] + '...' if len(prod) > 40 else prod
                pdf.cell(0, 7, f'{i+1}. {name} - {format_metric(rev, "$")}', ln=True)
            pdf.ln(6)
            pdf.set_font('Helvetica', 'B', 12)
            pdf.set_text_color(31, 35, 40)
            pdf.cell(0, 8, 'Conclusion:', ln=True)
            pdf.set_font('Helvetica', '', 10)
            pdf.set_text_color(75, 85, 99)
            risk_level = 'dangerously high' if product_concentration > 30 else 'moderate'
            pdf.multi_cell(0, 6, f'Out of {summary["total_products"]:,} unique products, the Top 10 items drive {product_concentration:.1f}% of total revenue, indicating a {risk_level} product concentration risk. Recommendation: Build cross-sell bundles featuring top sellers paired with underperforming items and maintain safety stock for hero products.')

            pdf.add_page()
            pdf.set_fill_color(255, 255, 255)
            pdf.rect(0, 0, 210, 297, 'F')
            pdf.set_text_color(31, 35, 40)
            pdf.set_font('Helvetica', 'B', 22)
            pdf.cell(0, 14, '5. Overall Business Verdict', ln=True)
            pdf.ln(4)
            pdf.set_draw_color(245, 158, 11)
            pdf.line(10, pdf.get_y(), 80, pdf.get_y())
            pdf.ln(12)
            pdf.set_font('Helvetica', 'B', 48)
            if health_score >= 70:
                pdf.set_text_color(16, 185, 129)
                verdict = 'STRONG'
            elif health_score >= 45:
                pdf.set_text_color(245, 158, 11)
                verdict = 'MODERATE'
            else:
                pdf.set_text_color(239, 68, 68)
                verdict = 'NEEDS ATTENTION'
            pdf.cell(0, 24, f'{health_score}/100', ln=True, align='C')
            pdf.set_font('Helvetica', 'B', 20)
            pdf.cell(0, 14, verdict, ln=True, align='C')
            pdf.ln(12)
            pdf.set_font('Helvetica', '', 11)
            pdf.set_text_color(75, 85, 99)
            if health_score >= 70:
                pdf.multi_cell(0, 7, 'The business demonstrates strong fundamentals with a healthy champion customer base and solid revenue generation. Continue investing in customer retention and explore new market expansion.', align='C')
            elif health_score >= 45:
                pdf.multi_cell(0, 7, 'The business has room for improvement. Focus on customer retention programs, geographic diversification, and product portfolio optimization to strengthen overall performance.', align='C')
            else:
                pdf.multi_cell(0, 7, 'Significant risks detected in customer retention and revenue concentration. Immediate action is required on customer churn prevention and revenue stream diversification.', align='C')

            pdf.ln(30)
            pdf.set_draw_color(200, 200, 200)
            pdf.line(40, pdf.get_y(), 170, pdf.get_y())
            pdf.ln(8)
            pdf.set_font('Helvetica', 'I', 9)
            pdf.set_text_color(160, 160, 160)
            pdf.cell(0, 6, 'This report was auto-generated by Shopper Spectrum - Customer Intelligence Platform', ln=True, align='C')
            pdf.cell(0, 6, f'Report Date: {pd.Timestamp.now().strftime("%B %d, %Y")}', ln=True, align='C')

            buf = BytesIO()
            pdf.output(buf)
            return buf.getvalue()

        st.markdown("")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("📄 Generate Official Report", use_container_width=True, type="primary"):
                with st.spinner("Building your PDF report..."):
                    pdf_bytes = generate_pdf()
                    st.session_state['pdf_bytes'] = pdf_bytes
                    st.session_state['pdf_ready'] = True
                    st.success("✅ Report generated successfully!")

            if st.session_state.get('pdf_ready'):
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=st.session_state['pdf_bytes'],
                    file_name=f"Shopper_Spectrum_Report_{pd.Timestamp.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
    else:
        st.warning("⚠️ Data not found. Please run `train_models.py` first.")
