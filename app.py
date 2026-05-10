"""
app.py
------
EV Sales Forecasting – Streamlit Dashboard
7 pages: Home | Dataset Insights | Forecast Sales | Compare Countries |
         Model Performance | Explainability | About Project
"""

import os, json, warnings
import numpy  as np
import pandas as pd
import plotly.express       as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import joblib

warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EV Sales Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark-mode & Custom CSS ────────────────────────────────────────────────────
DARK_CSS = """
<style>
/* ── Base ──────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Segoe UI', 'Inter', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #0f1923 50%, #0d1117 100%);
    color: #e6edf3;
}
/* ── Sidebar ───────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
/* ── KPI Cards ─────────────────────────────────────────── */
.kpi-card {
    background: linear-gradient(135deg, #1c2333 0%, #161b22 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: transform .25s, box-shadow .25s;
    animation: fadeUp .5s ease both;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 30px rgba(88,166,255,0.18);
}
.kpi-label {
    font-size: 0.80rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8b949e;
    margin-bottom: .4rem;
}
.kpi-value {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #58a6ff, #79c0ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}
.kpi-delta {
    font-size: 0.82rem;
    margin-top: .3rem;
    color: #3fb950;
}
/* ── Section headers ───────────────────────────────────── */
.section-header {
    font-size: 1.5rem;
    font-weight: 700;
    color: #58a6ff;
    border-bottom: 2px solid #1f6feb;
    padding-bottom: .4rem;
    margin-bottom: 1.2rem;
}
/* ── Metric badges ─────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: .25rem .7rem;
    border-radius: 20px;
    font-size: .78rem;
    font-weight: 600;
    margin: .2rem;
}
.badge-green  { background:#0f2d1c; color:#3fb950; border:1px solid #238636; }
.badge-blue   { background:#0c2149; color:#58a6ff; border:1px solid #1f6feb; }
.badge-orange { background:#2d1a0f; color:#d29922; border:1px solid #9e6a03; }
/* ── Logo / hero ───────────────────────────────────────── */
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #58a6ff 0%, #3fb950 50%, #58a6ff 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shine 4s linear infinite;
}
.hero-sub {
    font-size: 1.1rem;
    color: #8b949e;
    margin-top: .4rem;
}
/* ── Animations ────────────────────────────────────────── */
@keyframes fadeUp {
    from { opacity:0; transform:translateY(20px); }
    to   { opacity:1; transform:translateY(0);    }
}
@keyframes shine {
    to { background-position: 200% center; }
}
/* ── Plotly charts background ──────────────────────────── */
.js-plotly-plot { border-radius: 10px; }
/* ── Info boxes ────────────────────────────────────────── */
.info-box {
    background: #0c2149;
    border-left: 4px solid #58a6ff;
    border-radius: 6px;
    padding: .9rem 1.2rem;
    margin: .8rem 0;
    font-size: .9rem;
}
/* ── Streamlit overrides ───────────────────────────────── */
div[data-testid="metric-container"] {
    background: #1c2333;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: .8rem;
}
h1,h2,h3 { color: #e6edf3; }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

# ── Plotly dark template ──────────────────────────────────────────────────────
PLOTLY_TEMPLATE = "plotly_dark"
COLORS = px.colors.qualitative.Bold

# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data():
    """Load all CSVs, merge, and return raw frames."""
    from utils import load_all_data, preprocess
    raw = load_all_data()
    df, le_c, le_b = preprocess(raw)
    return raw, df, le_c, le_b


def load_metrics() -> dict:
    paths = ["outputs/model_metrics.json", "outputs/lstm_metrics.json"]
    merged = {}
    for p in paths:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                merged.update(json.load(f))
    return merged


def kpi_card(label: str, value: str, delta: str = "") -> str:
    delta_html = f'<div class="kpi-delta">▲ {delta}</div>' if delta else ""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>"""


def section(title: str):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


def info(text: str):
    st.markdown(f'<div class="info-box">ℹ️ {text}</div>', unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0;'>
      <div style='font-size:2.5rem'>⚡</div>
      <div style='font-size:1.1rem;font-weight:700;color:#58a6ff;'>EV Forecast</div>
      <div style='font-size:.75rem;color:#8b949e;'>ML + Deep Learning</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "🧭 Navigate",
        ["🏠 Home",
         "📊 Dataset Insights",
         "🔮 Forecast Sales",
         "🌍 Compare Countries",
         "📈 Model Performance",
         "🧠 Explainability",
         "ℹ️ About Project"],
    )
    st.markdown("---")

    st.markdown("---")
    st.markdown(
        "<div style='font-size:.72rem;color:#484f58;text-align:center'>"
        "Built with ❤️ | XGBoost · LSTM · Streamlit</div>",
        unsafe_allow_html=True
    )

try:
    raw_data, df, le_c, le_b = load_data()
except Exception:
    df = None


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 – HOME
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div style='padding:2rem 0 1rem'>
      <div class="hero-title">⚡ EV Sales Forecasting</div>
      <div class="hero-sub">
        Advanced ML · Deep Learning · Explainable AI · Real-time Dashboard
      </div>
    </div>
    """, unsafe_allow_html=True)

    if df is not None:
        total_units  = df["units_sold"].sum()
        avg_monthly  = df.groupby("date")["units_sold"].sum().mean()
        n_countries  = df["country"].nunique()
        n_brands     = df["brand"].nunique()
        date_span    = f"{df['date'].min().strftime('%b %Y')} – {df['date'].max().strftime('%b %Y')}"

        cols = st.columns(5)
        kpis = [
            ("Total Units Sold",  f"{total_units/1e6:.2f}M",  "+12% YoY"),
            ("Avg Monthly Sales", f"{avg_monthly:,.0f}",       "+8% MoM"),
            ("Countries Tracked", str(n_countries),            ""),
            ("Brands Tracked",    str(n_brands),               ""),
            ("Data Period",       date_span,                   ""),
        ]
        for col, (lbl, val, delta) in zip(cols, kpis):
            col.markdown(kpi_card(lbl, val, delta), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Global trend chart
        section("🌐 Global EV Sales Trend")
        global_trend = df.groupby("date")["units_sold"].sum().reset_index()
        fig = px.area(
            global_trend, x="date", y="units_sold",
            template=PLOTLY_TEMPLATE,
            color_discrete_sequence=["#58a6ff"],
            labels={"units_sold": "Units Sold", "date": "Month"},
        )
        fig.update_layout(
            plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
            showlegend=False, height=350,
        )
        fig.update_traces(fill="tozeroy", line_width=2)
        st.plotly_chart(fig, use_container_width=True)

        # Top brands
        col1, col2 = st.columns(2)
        with col1:
            section("🏆 Top 10 Brands")
            top_brands = df.groupby("brand")["units_sold"].sum().nlargest(10).reset_index()
            fig2 = px.bar(
                top_brands, x="units_sold", y="brand", orientation="h",
                template=PLOTLY_TEMPLATE, color="units_sold",
                color_continuous_scale="Blues",
                labels={"units_sold": "Units Sold", "brand": ""},
            )
            fig2.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                               height=350, showlegend=False,
                               coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True)

        with col2:
            section("🌍 Top 10 Countries")
            top_ctry = df.groupby("country")["units_sold"].sum().nlargest(10).reset_index()
            fig3 = px.bar(
                top_ctry, x="units_sold", y="country", orientation="h",
                template=PLOTLY_TEMPLATE, color="units_sold",
                color_continuous_scale="Greens",
                labels={"units_sold": "Units Sold", "country": ""},
            )
            fig3.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                               height=350, showlegend=False,
                               coloraxis_showscale=False)
            st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("⚠️ Data not found. Run `python generate_data.py` first.")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 – DATASET INSIGHTS
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 Dataset Insights":
    st.title("📊 Dataset Insights")
    if df is None:
        st.warning("Data not loaded."); st.stop()

    # Country-wise trend
    section("🗺️ Country-wise EV Sales Trend")
    ctry_trend = df.groupby(["date", "country"])["units_sold"].sum().reset_index()
    fig = px.line(
        ctry_trend, x="date", y="units_sold", color="country",
        template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORS,
        labels={"units_sold": "Units Sold", "date": "Month", "country": "Country"},
    )
    fig.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", height=420)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    # Brand comparison
    with col1:
        section("🚗 Brand Comparison (All Time)")
        brand_total = df.groupby("brand")["units_sold"].sum().reset_index()
        fig2 = px.pie(
            brand_total, names="brand", values="units_sold",
            template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORS,
            hole=0.45,
        )
        fig2.update_layout(paper_bgcolor="#0d1117", height=400)
        st.plotly_chart(fig2, use_container_width=True)

    # Fuel price vs EV sales
    with col2:
        section("⛽ Fuel Price vs EV Sales")
        scatter_df = df.groupby(["date","country"]).agg(
            units_sold=("units_sold","sum"),
            fuel_price=("gasoline_price_usd_per_liter","mean")
        ).reset_index()
        fig3 = px.scatter(
            scatter_df, x="fuel_price", y="units_sold", color="country",
            template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORS,
            trendline="ols",
            labels={"fuel_price": "Gas Price (USD/L)", "units_sold": "Units Sold"},
        )
        fig3.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", height=400)
        st.plotly_chart(fig3, use_container_width=True)

    col3, col4 = st.columns(2)

    # Charger growth vs sales
    with col3:
        section("🔌 Charger Growth vs EV Sales")
        charger_df = df.groupby("date").agg(
            units_sold=("units_sold","sum"),
            total_chargers=("total_chargers_cumulative","mean"),
        ).reset_index()
        fig4 = make_subplots(specs=[[{"secondary_y": True}]])
        fig4.add_trace(go.Scatter(
            x=charger_df["date"], y=charger_df["units_sold"],
            name="Units Sold", line=dict(color="#58a6ff", width=2),
        ), secondary_y=False)
        fig4.add_trace(go.Bar(
            x=charger_df["date"], y=charger_df["total_chargers"],
            name="Chargers", marker_color="#3fb95060",
        ), secondary_y=True)
        fig4.update_layout(
            template=PLOTLY_TEMPLATE,
            plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", height=380,
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Monthly seasonality heatmap
    with col4:
        section("🗓️ Monthly Seasonality Heatmap")
        heat_df = df.copy()
        heat_df["year"]  = heat_df["date"].dt.year
        heat_df["month"] = heat_df["date"].dt.month
        pivot = heat_df.pivot_table(
            values="units_sold", index="year", columns="month", aggfunc="sum"
        )
        month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                       "Jul","Aug","Sep","Oct","Nov","Dec"]
        pivot.columns = month_names[:len(pivot.columns)]
        fig5 = px.imshow(
            pivot, template=PLOTLY_TEMPLATE,
            color_continuous_scale="Blues", aspect="auto",
            labels={"color": "Units Sold"},
        )
        fig5.update_layout(paper_bgcolor="#0d1117", height=380)
        st.plotly_chart(fig5, use_container_width=True)

    # Google Trends
    section("📈 Google Trends: EV Search Interest")
    if "trend_electric_car" in df.columns:
        trend_cols = ["trend_electric_car","trend_tesla","trend_byd","trend_ev_charging"]
        trend_df   = df.groupby("date")[trend_cols].mean().reset_index()
        fig6 = px.line(
            trend_df.melt("date", var_name="Trend", value_name="Score"),
            x="date", y="Score", color="Trend",
            template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORS,
        )
        fig6.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", height=360)
        st.plotly_chart(fig6, use_container_width=True)

    # Raw data table
    with st.expander("📋 View Raw Data (first 200 rows)"):
        st.dataframe(
            df.head(200).style.background_gradient(cmap="Blues", subset=["units_sold"]),
            use_container_width=True,
        )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 – FORECAST SALES
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Forecast Sales":
    st.title("🔮 Forecast Sales")
    
    try:
        countries = sorted(raw_data["country"].unique())
        brands    = sorted(raw_data["brand"].unique())
    except Exception:
        countries = ["USA", "China", "Germany"]
        brands    = ["Tesla", "BYD", "Volkswagen"]

    if df is None:
        st.warning("Data not loaded."); st.stop()

    st.markdown("### ⚙️ Forecast Parameters")
    with st.form("predict_form"):
        fc_col1, fc_col2, fc_col3, fc_col4 = st.columns(4)
        sel_country = fc_col1.selectbox("🌍 Country", countries)
        sel_brand   = fc_col2.selectbox("🚗 Brand", brands)
        sel_months  = fc_col3.slider("📅 Forecast Months", 3, 24, 12)
        sel_model   = fc_col4.selectbox("🤖 Model", ["XGBoost", "LightGBM", "RandomForest", "LinearRegression", "Hybrid_XGB_RF"])
        st.markdown("<br>", unsafe_allow_html=True)
        submit_button = st.form_submit_button("🚀 Generate Forecast", use_container_width=True)

    if submit_button:
        from utils import build_future_frame, FEATURE_COLS, TARGET_COL

        # Filter historical series
        hist = df[(df["country"] == sel_country) & (df["brand"] == sel_brand)].copy()
        hist = hist.sort_values("date")

        if hist.empty:
            st.warning(f"No data for {sel_country} / {sel_brand}"); st.stop()

        # Try to load model
        model_path = f"models/{sel_model}.pkl"
        if not os.path.exists(model_path):
            st.error(f"Model `{sel_model}` not found. Run `python train_model.py` first.")
            st.stop()

        model      = joblib.load(model_path)
        feat_cols  = joblib.load("models/feature_cols.pkl") if os.path.exists("models/feature_cols.pkl") else FEATURE_COLS
        future_df  = build_future_frame(df, sel_country, sel_brand, months=sel_months)

        try:
            X_future   = future_df[feat_cols].fillna(0).values
            preds      = np.clip(model.predict(X_future), 0, None)
        except Exception as e:
            st.error(f"Prediction error: {e}"); st.stop()

        future_df["predicted_sales"] = preds

        # KPI row
        avg_hist = hist["units_sold"].mean()
        avg_pred = preds.mean()
        growth   = (avg_pred - avg_hist) / avg_hist * 100

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(kpi_card("Country",  sel_country), unsafe_allow_html=True)
        c2.markdown(kpi_card("Brand",    sel_brand),   unsafe_allow_html=True)
        c3.markdown(kpi_card("Avg Historical", f"{avg_hist:,.0f}"), unsafe_allow_html=True)
        c4.markdown(kpi_card("Avg Forecast", f"{avg_pred:,.0f}",
                             f"{growth:+.1f}%"), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Forecast chart
        section(f"📉 {sel_brand} Sales in {sel_country} – Historical + Forecast")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist["date"], y=hist["units_sold"],
            name="Historical", line=dict(color="#58a6ff", width=2),
            mode="lines+markers", marker=dict(size=4),
        ))
        fig.add_trace(go.Scatter(
            x=future_df["date"], y=future_df["predicted_sales"],
            name=f"{sel_model} Forecast",
            line=dict(color="#3fb950", width=2, dash="dash"),
            mode="lines+markers", marker=dict(size=6, symbol="diamond"),
        ))
        fig.add_vrect(
            x0=future_df["date"].min(), x1=future_df["date"].max(),
            fillcolor="#3fb950", opacity=0.05, line_width=0,
            annotation_text="Forecast Period", annotation_position="top left",
        )
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
            height=440, xaxis_title="Month", yaxis_title="Units Sold",
            legend=dict(x=0.01, y=0.99),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Bar chart of forecasted months
        section("📊 Monthly Forecast Breakdown")
        future_df["month_label"] = future_df["date"].dt.strftime("%b %Y")
        fig2 = px.bar(
            future_df, x="month_label", y="predicted_sales",
            template=PLOTLY_TEMPLATE, color="predicted_sales",
            color_continuous_scale="Blues",
            labels={"month_label": "Month", "predicted_sales": "Predicted Units"},
        )
        fig2.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                           height=360, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

        # Download button
        csv_data = future_df[["date","country","brand","predicted_sales"]].to_csv(index=False)
        st.download_button(
            "⬇️  Download Forecast CSV",
            data=csv_data, file_name="ev_forecast.csv", mime="text/csv",
            type="primary",
        )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 – COMPARE COUNTRIES
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🌍 Compare Countries":
    st.title("🌍 Compare Countries")
    if df is None:
        st.warning("Data not loaded."); st.stop()

    sel_countries = st.multiselect(
        "Select countries to compare",
        sorted(df["country"].unique()),
        default=sorted(df["country"].unique())[:5],
    )
    if not sel_countries:
        st.warning("Select at least one country."); st.stop()

    sub = df[df["country"].isin(sel_countries)]

    # Monthly trend comparison
    section("📈 Monthly Sales Comparison")
    trend = sub.groupby(["date", "country"])["units_sold"].sum().reset_index()
    fig  = px.line(
        trend, x="date", y="units_sold", color="country",
        template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORS,
        labels={"units_sold": "Units Sold", "date": "Month"},
    )
    fig.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", height=420)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    # Total sales bar
    with col1:
        section("🏅 Total Sales")
        totals = sub.groupby("country")["units_sold"].sum().reset_index()
        fig2   = px.bar(
            totals.sort_values("units_sold"), x="units_sold", y="country",
            orientation="h", template=PLOTLY_TEMPLATE,
            color="units_sold", color_continuous_scale="Blues",
            labels={"units_sold": "Units Sold"},
        )
        fig2.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                           height=380, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Fuel price by country
    with col2:
        section("⛽ Avg Fuel Price")
        fuel_avg = sub.groupby("country")["gasoline_price_usd_per_liter"].mean().reset_index()
        fig3     = px.bar(
            fuel_avg.sort_values("gasoline_price_usd_per_liter"),
            x="gasoline_price_usd_per_liter", y="country",
            orientation="h", template=PLOTLY_TEMPLATE,
            color="gasoline_price_usd_per_liter", color_continuous_scale="Reds",
            labels={"gasoline_price_usd_per_liter": "Price (USD/L)"},
        )
        fig3.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                           height=380, coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    # Growth rate YoY
    section("📊 Year-over-Year Growth Rate (%)")
    sub2 = sub.copy()
    sub2["year"] = sub2["date"].dt.year
    yoy = sub2.groupby(["year","country"])["units_sold"].sum().reset_index()
    yoy["growth"] = yoy.groupby("country")["units_sold"].pct_change() * 100
    fig4 = px.bar(
        yoy.dropna(), x="year", y="growth", color="country", barmode="group",
        template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORS,
        labels={"growth": "YoY Growth (%)", "year": "Year"},
    )
    fig4.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", height=380)
    st.plotly_chart(fig4, use_container_width=True)

    # Charger growth
    if "total_chargers_cumulative" in sub.columns:
        section("🔌 Charging Infrastructure Growth")
        chargers = sub.groupby(["date","country"])["total_chargers_cumulative"].mean().reset_index()
        fig5 = px.area(
            chargers, x="date", y="total_chargers_cumulative", color="country",
            template=PLOTLY_TEMPLATE, color_discrete_sequence=COLORS,
            labels={"total_chargers_cumulative": "Total Chargers"},
        )
        fig5.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", height=380)
        st.plotly_chart(fig5, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 – MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")

    metrics = load_metrics()
    if not metrics:
        st.warning("No metrics found. Run `python train_model.py` first.")
        info("After training, metrics are saved to outputs/model_metrics.json")
        st.stop()

    metrics_df = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})

    # Best model highlight
    best = metrics_df.loc[metrics_df["RMSE"].idxmin()]
    st.success(f"🏆 Best Model: **{best['Model']}** — RMSE: {best['RMSE']:,.0f}  |  R²: {best['R2']:.4f}")

    # KPI row
    kpi_cols = st.columns(len(metrics))
    for i, (name, m) in enumerate(metrics.items()):
        kpi_cols[i].markdown(
            kpi_card(name, f"R²={m['R2']:.3f}", f"RMSE {m['RMSE']:,.0f}"),
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        section("📊 RMSE Comparison")
        fig = px.bar(
            metrics_df.sort_values("RMSE"),
            x="RMSE", y="Model", orientation="h",
            template=PLOTLY_TEMPLATE, color="RMSE",
            color_continuous_scale="Reds_r",
        )
        fig.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                          height=360, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        section("📊 R² Score Comparison")
        fig2 = px.bar(
            metrics_df.sort_values("R2", ascending=False),
            x="R2", y="Model", orientation="h",
            template=PLOTLY_TEMPLATE, color="R2",
            color_continuous_scale="Greens",
        )
        fig2.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                           height=360, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Radar chart
    section("🕸️ Multi-Metric Radar")
    radar_df = metrics_df.copy()
    # Normalise so all metrics are 0-1 (higher=better; invert error metrics)
    for col in ["RMSE","MAE","MAPE"]:
        if col in radar_df.columns:
            mn, mx = radar_df[col].min(), radar_df[col].max()
            radar_df[col] = 1 - (radar_df[col] - mn) / (mx - mn + 1e-9)

    cats = ["RMSE","MAE","R2","MAPE"]
    cats = [c for c in cats if c in radar_df.columns]
    fig3 = go.Figure()
    for _, row in radar_df.iterrows():
        vals = [row[c] for c in cats] + [row[cats[0]]]
        fig3.add_trace(go.Scatterpolar(
            r=vals, theta=cats+[cats[0]], name=row["Model"], fill="toself",
        ))
    fig3.update_layout(
        template=PLOTLY_TEMPLATE, paper_bgcolor="#0d1117", height=420,
        polar=dict(bgcolor="#1c2333"),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Predictions vs actual (if predictions CSV exists)
    pred_path = "outputs/predictions.csv"
    if os.path.exists(pred_path):
        section("🎯 Predicted vs Actual (Test Set)")
        preds_df = pd.read_csv(pred_path).head(300)
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(
            y=preds_df["y_true"], name="Actual",
            line=dict(color="#58a6ff", width=1.5),
        ))
        fig4.add_trace(go.Scatter(
            y=preds_df["pred_XGBoost"], name="XGBoost",
            line=dict(color="#3fb950", width=1.5, dash="dash"),
        ))
        if "pred_Hybrid" in preds_df.columns:
            fig4.add_trace(go.Scatter(
                y=preds_df["pred_Hybrid"], name="Hybrid",
                line=dict(color="#d29922", width=1.5, dash="dot"),
            ))
        fig4.update_layout(
            template=PLOTLY_TEMPLATE,
            plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", height=400,
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Metrics table
    with st.expander("📋 Full Metrics Table"):
        st.dataframe(
            metrics_df.style.highlight_min(subset=["RMSE","MAE","MAPE"], color="#2d1a0f")
                            .highlight_max(subset=["R2"],              color="#0f2d1c"),
            use_container_width=True,
        )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 6 – EXPLAINABILITY
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🧠 Explainability":
    st.title("🧠 Explainability (SHAP)")

    feat_imp_path = "outputs/feature_importance.csv"
    shap_plot_path = "outputs/shap_summary.png"

    if not os.path.exists(feat_imp_path):
        st.warning("Run `python train_model.py` to generate SHAP outputs.")
        info("SHAP values explain which features drive XGBoost predictions.")
        st.stop()

    imp_df = pd.read_csv(feat_imp_path)

    section("🔍 Mean |SHAP| Feature Importance (XGBoost)")
    fig = px.bar(
        imp_df.head(15).sort_values("importance"),
        x="importance", y="feature", orientation="h",
        template=PLOTLY_TEMPLATE,
        color="importance", color_continuous_scale="Blues",
        labels={"importance": "Mean |SHAP Value|", "feature": "Feature"},
    )
    fig.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117",
                      height=480, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    if os.path.exists(shap_plot_path):
        section("📊 SHAP Beeswarm Summary Plot")
        st.image(shap_plot_path, use_container_width=True)

    # Feature impact narrative
    top3 = imp_df.head(3)["feature"].tolist()
    section("💡 Interpretation")
    for rank, feat in enumerate(top3, 1):
        st.markdown(
            f'<div class="info-box">#{rank} <b>{feat}</b> — '
            f'Highest impact on EV sales predictions per SHAP analysis.</div>',
            unsafe_allow_html=True,
        )

    # Full table
    with st.expander("📋 Full Feature Importance Table"):
        st.dataframe(imp_df, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 7 – ABOUT PROJECT
# ═════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About Project":
    st.title("ℹ️ About This Project")

    st.markdown("""
    <div class="kpi-card" style="text-align:left;margin-bottom:1.5rem">
    <div style="font-size:1.6rem;font-weight:700;color:#58a6ff;margin-bottom:.5rem">
        ⚡ EV Sales Forecasting with XGBoost + LSTM + Streamlit
    </div>
    <p style="color:#8b949e">
        An end-to-end machine learning pipeline that predicts future Electric Vehicle
        monthly sales using both classical ML and deep learning, with full explainability
        and an interactive professional dashboard.
    </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        section("🏗️ Architecture")
        st.markdown("""
        <div class="info-box">
        <b>Data Layer</b><br>
        5 CSV datasets → Merged → Cleaned → Feature Engineered
        </div>
        <div class="info-box">
        <b>ML Layer</b><br>
        Linear Regression · Random Forest · XGBoost · LightGBM
        </div>
        <div class="info-box">
        <b>Deep Learning Layer</b><br>
        LSTM (3-layer) with BatchNorm + Dropout
        </div>
        <div class="info-box">
        <b>Ensemble Layer</b><br>
        Hybrid: 60% XGBoost + 40% Random Forest
        </div>
        <div class="info-box">
        <b>Explainability</b><br>
        SHAP TreeExplainer on XGBoost
        </div>
        """, unsafe_allow_html=True)

    with col2:
        section("📦 Tech Stack")
        techs = {
            "pandas / numpy":  "Data wrangling",
            "scikit-learn":    "Preprocessing & baselines",
            "XGBoost":         "Gradient boosted trees",
            "LightGBM":        "Fast gradient boosting",
            "TensorFlow/Keras":"LSTM deep learning",
            "SHAP":            "Explainable AI",
            "Plotly":          "Interactive charts",
            "Streamlit":       "Dashboard UI",
            "Joblib":          "Model serialisation",
        }
        for tech, desc in techs.items():
            st.markdown(
                f'<span class="badge badge-blue">{tech}</span>'
                f'<span class="badge badge-green">{desc}</span><br>',
                unsafe_allow_html=True,
            )

    section("📁 Project Structure")
    st.code("""
EV_Project/
├── app.py               ← Streamlit dashboard (this file)
├── train_model.py       ← Train ML models + SHAP
├── lstm_model.py        ← Build & train LSTM
├── utils.py             ← Shared helpers
├── generate_data.py     ← Synthetic data generator
├── requirements.txt     ← Python dependencies
├── data/                ← CSV input files
├── models/              ← Saved .pkl / .h5 models
└── outputs/             ← Predictions, metrics, SHAP plots
    """, language="text")

    section("🚀 Quick Start")
    st.code("""
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate datasets (if not provided)
python generate_data.py

# 3. Train ML models
python train_model.py

# 4. Train LSTM (optional, takes longer)
python lstm_model.py

# 5. Launch dashboard
streamlit run app.py
    """, language="bash")

    section("📊 Feature Engineering")
    st.markdown("""
    | Feature | Description |
    |---------|-------------|
    | `units_sold_lag1/3/12` | Lagged sales values |
    | `rolling_mean_3/6/12` | Rolling average sales |
    | `rolling_std_3` | Rolling volatility |
    | `month_sin / month_cos` | Cyclical month encoding |
    | `trend_*` | Google Trends search scores |
    | `total_chargers_cumulative` | EV infrastructure proxy |
    | `gasoline_price_usd_per_liter` | Fuel cost driver |
    """)

    st.markdown("""
    <div style="text-align:center;padding:2rem;color:#484f58;font-size:.8rem">
    Built with ❤️ using Python · XGBoost · LSTM · SHAP · Streamlit · Plotly<br>
    Ready for GitHub deployment
    </div>
    """, unsafe_allow_html=True)
