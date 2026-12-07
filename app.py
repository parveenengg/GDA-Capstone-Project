from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pytz
import streamlit as st

st.set_page_config(
    page_title="Google Play Store Analytics Dashboard",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_and_clean_data():
    """Load and clean the Play Store and User Reviews CSV datasets."""
    raw_apps = pd.read_csv("Play Store Data.csv")
    raw_reviews = pd.read_csv("User Reviews (1).csv")

    apps = raw_apps[
        (raw_apps["Installs"] != "Free") & (raw_apps["Price"] != "Everyone")
    ].copy()

    apps["Installs"] = (
        apps["Installs"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("+", "", regex=False)
    )
    apps["Installs"] = pd.to_numeric(apps["Installs"], errors="coerce").fillna(0).astype(int)
    apps["Reviews"] = pd.to_numeric(apps["Reviews"], errors="coerce").fillna(0).astype(int)

    apps["Price"] = (
        apps["Price"]
        .astype(str)
        .replace("Free", "0")
        .str.replace("$", "", regex=False)
    )
    apps["Price"] = pd.to_numeric(apps["Price"], errors="coerce").fillna(0.0)
    apps["Revenue"] = apps["Price"] * apps["Installs"]

    apps["Last Updated"] = pd.to_datetime(apps["Last Updated"], errors="coerce")
    apps["Rating"] = pd.to_numeric(apps["Rating"], errors="coerce")
    apps["Current Ver"] = apps["Current Ver"].ffill()
    apps["Android Ver"] = apps["Android Ver"].ffill()
    apps["Android_Ver_Num"] = (
        apps["Android Ver"].astype(str).str.extract(r"(\d+\.\d+)")[0].astype(float)
    )
    apps["Type"] = apps["Type"].fillna(apps["Type"].mode()[0])

    size_raw = apps["Size"].replace("Varies with device", np.nan).astype(str).str.strip()
    size_mb = pd.Series(np.nan, index=apps.index, dtype=float)
    mask_k = size_raw.str.endswith("k")
    mask_m = size_raw.str.endswith("M")
    size_mb.loc[mask_k] = pd.to_numeric(size_raw.loc[mask_k].str[:-1], errors="coerce") / 1024.0
    size_mb.loc[mask_m] = pd.to_numeric(size_raw.loc[mask_m].str[:-1], errors="coerce")
    apps["Size_MB_Raw"] = size_mb
    apps["Size_MB"] = size_mb.fillna(size_mb.median())

    apps_dedup = apps.drop_duplicates(subset="App", keep="first").copy()

    reviews = raw_reviews.copy()
    reviews["Sentiment_Polarity"] = pd.to_numeric(reviews["Sentiment_Polarity"], errors="coerce")
    reviews["Sentiment_Subjectivity"] = pd.to_numeric(
        reviews["Sentiment_Subjectivity"], errors="coerce"
    )
    reviews_clean = reviews.dropna(subset=["Sentiment_Subjectivity"]).copy()
    reviews_agg = (
        reviews_clean.groupby("App", as_index=False)
        .agg(
            Sentiment_Subjectivity=("Sentiment_Subjectivity", "mean"),
            Sentiment_Polarity=("Sentiment_Polarity", "mean"),
            Review_Count=("Sentiment_Subjectivity", "count"),
        )
    )

    return apps, apps_dedup, reviews_clean, reviews_agg


def format_large_number(num: float) -> str:
    """Format large counts into readable K/M/B strings."""
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    if num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    if num >= 1_000:
        return f"{num / 1_000:.1f}K"
    return f"{int(num):,}"


def check_ist_window(start_str: str, end_str: str, enforce: bool):
    """Return (allowed, current_ist_time_str) for optional IST time-window rules."""
    ist_now = datetime.now(pytz.timezone("Asia/Kolkata")).time()
    start_t = datetime.strptime(start_str, "%H:%M").time()
    end_t = datetime.strptime(end_str, "%H:%M").time()
    allowed = True if not enforce else (start_t <= ist_now <= end_t)
    return allowed, ist_now.strftime("%I:%M:%S %p IST")


apps_all, apps_unique, reviews_clean, reviews_agg = load_and_clean_data()

# Sidebar controls
st.sidebar.title("📱 Play Store Controls")
enforce_time_rules = st.sidebar.toggle(
    "Enforce Original IST Time Windows",
    value=False,
    help="Original notebooks restrict each task chart to specific IST hours. Leave off to view all charts anytime.",
)
_, current_ist_str = check_ist_window("00:00", "23:59", False)
st.sidebar.caption(f"Current IST Time: **{current_ist_str}**")

st.sidebar.divider()
st.sidebar.subheader("Overview Explorer Filters")
all_categories = sorted(apps_unique["Category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Categories",
    options=all_categories,
    default=[],
    placeholder="All categories",
)
selected_type = st.sidebar.radio("App Pricing Type", options=["All", "Free", "Paid"], horizontal=True)
min_rating = st.sidebar.slider("Minimum Rating", min_value=1.0, max_value=5.0, value=1.0, step=0.1)
search_query = st.sidebar.text_input("Search App Name", placeholder="e.g. WhatsApp, Candy...")

# Header
st.title("📱 Google Play Store Data Analytics Dashboard")
st.caption(
    "Interactive dashboard built from `Play Store Data.csv`, `User Reviews (1).csv`, "
    "`newsee.py`, and `GPA_TASK_1`–`GPA_TASK_5`."
)

tab_overview, tab_t1, tab_t2, tab_t3, tab_t4, tab_t5 = st.tabs(
    [
        "📊 Overview & Explorer",
        "📈 Task 1: Top Categories",
        "💰 Task 2: Free vs Paid",
        "📉 Task 3: Growth Trends",
        "🫧 Task 4: Bubble Chart",
        "📚 Task 5: Cumulative Installs",
    ]
)

# ---------------------------------------------------------------------------
# TAB 0: OVERVIEW & DATA EXPLORER
# ---------------------------------------------------------------------------
with tab_overview:
    filtered_ov = apps_unique.copy()
    if selected_categories:
        filtered_ov = filtered_ov[filtered_ov["Category"].isin(selected_categories)]
    if selected_type != "All":
        filtered_ov = filtered_ov[filtered_ov["Type"] == selected_type]
    filtered_ov = filtered_ov[
        filtered_ov["Rating"].isna() | (filtered_ov["Rating"] >= min_rating)
    ]
    if search_query.strip():
        filtered_ov = filtered_ov[
            filtered_ov["App"].str.contains(search_query.strip(), case=False, na=False)
        ]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Unique Apps", f"{filtered_ov['App'].nunique():,}")
    k2.metric("Categories", f"{filtered_ov['Category'].nunique():,}")
    k3.metric("Avg Rating", f"{filtered_ov['Rating'].mean():.2f}" if len(filtered_ov) else "N/A")
    k4.metric("Total Installs", format_large_number(filtered_ov["Installs"].sum()))
    k5.metric("Total Reviews", format_large_number(filtered_ov["Reviews"].sum()))

    col_left, col_right = st.columns([3, 2])
    with col_left:
        top_cats = (
            filtered_ov.groupby("Category", as_index=False)["Installs"]
            .sum()
            .sort_values("Installs", ascending=False)
            .head(15)
        )
        fig_cats = px.bar(
            top_cats.sort_values("Installs", ascending=True),
            x="Installs",
            y="Category",
            orientation="h",
            title="Top 15 Categories by Total Installs",
            color="Installs",
            color_continuous_scale="Tealgrn",
        )
        fig_cats.update_layout(height=430, coloraxis_showscale=False, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_cats, width="stretch")

    with col_right:
        type_counts = filtered_ov["Type"].value_counts().reset_index()
        type_counts.columns = ["Type", "Count"]
        fig_pie = px.pie(
            type_counts,
            values="Count",
            names="Type",
            hole=0.45,
            title="Free vs Paid Apps Share",
            color_discrete_sequence=["#00CC96", "#EF553B"],
        )
        fig_pie.update_layout(height=430, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_pie, width="stretch")

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        fig_hist = px.histogram(
            filtered_ov.dropna(subset=["Rating"]),
            x="Rating",
            nbins=25,
            title="App Rating Distribution",
            color_discrete_sequence=["#636EFA"],
        )
        fig_hist.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_hist, width="stretch")

    with col_r2:
        sentiment_counts = reviews_clean["Sentiment"].dropna().value_counts().reset_index()
        sentiment_counts.columns = ["Sentiment", "Count"]
        fig_sent = px.bar(
            sentiment_counts,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            title="User Reviews Sentiment Breakdown (User Reviews CSV)",
            color_discrete_map={"Positive": "#00CC96", "Neutral": "#FECB52", "Negative": "#EF553B"},
        )
        fig_sent.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_sent, width="stretch")

    st.subheader("Filtered Dataset Explorer")
    display_cols = [
        "App",
        "Category",
        "Rating",
        "Reviews",
        "Installs",
        "Size_MB",
        "Type",
        "Price",
        "Content Rating",
        "Last Updated",
    ]
    st.dataframe(
        filtered_ov[display_cols].sort_values("Installs", ascending=False).head(500),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download Filtered Data as CSV",
        data=filtered_ov[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="filtered_play_store_data.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# TAB 1: GPA TASK 1 — Grouped Bar Chart (Top 10 Categories)
# ---------------------------------------------------------------------------
with tab_t1:
    st.subheader("GPA Task 1: Top 10 Categories — Average Rating vs Total Reviews")
    st.caption(
        "Business Rules: Size ≥ 10 MB • Last Updated in January • Category Avg Rating ≥ 4.0 • "
        "Top 10 by Installs • Original window: 3 PM – 5 PM IST"
    )
    allowed, now_str = check_ist_window("15:00", "17:00", enforce_time_rules)
    if not allowed:
        st.warning(f"Graph is available only between 3:00 PM and 5:00 PM IST (Current: {now_str}).")
    else:
        t1_df = apps_all.copy()
        t1_df["Rating"] = t1_df["Rating"].ffill()
        t1_df = t1_df.drop_duplicates()
        t1_filtered = t1_df[(t1_df["Size_MB"] >= 10) & (t1_df["Last Updated"].dt.month == 1)]
        t1_summary = (
            t1_filtered.groupby("Category", as_index=False)
            .agg({"Rating": "mean", "Reviews": "sum", "Installs": "sum"})
        )
        t1_summary = (
            t1_summary[t1_summary["Rating"] >= 4.0]
            .sort_values("Installs", ascending=False)
            .head(10)
        )
        t1_summary["Rating"] = t1_summary["Rating"].round(2)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top Categories", f"{t1_summary['Category'].nunique()}")
        c2.metric(
            "Highest Install Category",
            t1_summary.loc[t1_summary["Installs"].idxmax(), "Category"] if len(t1_summary) else "N/A",
        )
        c3.metric("Mean Rating", f"{t1_summary['Rating'].mean():.2f}" if len(t1_summary) else "N/A")
        c4.metric("Total Reviews", format_large_number(t1_summary["Reviews"].sum()))

        fig_t1 = make_subplots(specs=[[{"secondary_y": True}]])
        fig_t1.add_trace(
            go.Bar(
                x=t1_summary["Category"],
                y=t1_summary["Rating"],
                name="Average Rating",
                marker_color="#636EFA",
                offsetgroup=0,
            ),
            secondary_y=False,
        )
        fig_t1.add_trace(
            go.Bar(
                x=t1_summary["Category"],
                y=t1_summary["Reviews"],
                name="Total Reviews",
                marker_color="#00CC96",
                offsetgroup=1,
            ),
            secondary_y=True,
        )
        fig_t1.update_layout(
            title="Top 10 App Categories: Average Rating vs Total Reviews",
            barmode="group",
            height=480,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_t1.update_yaxes(title_text="Average Rating", range=[0, 5.2], secondary_y=False)
        fig_t1.update_yaxes(title_text="Total Reviews", secondary_y=True)
        st.plotly_chart(fig_t1, width="stretch")
        st.dataframe(t1_summary, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 2: GPA TASK 2 — Free vs Paid (Average Installs vs Revenue)
# ---------------------------------------------------------------------------
with tab_t2:
    st.subheader("GPA Task 2: Average Installs vs Revenue — Free vs Paid Apps")
    st.caption(
        "Business Rules: Android Ver > 4.0 • Content Rating = Everyone • App Name ≤ 30 chars • "
        "Size > 15 MB • Installs ≥ 10,000 • Top 3 Categories • Original window: 1 PM – 2 PM IST"
    )
    allowed, now_str = check_ist_window("13:00", "14:00", enforce_time_rules)
    if not allowed:
        st.warning(f"Graph is available only between 1:00 PM and 2:00 PM IST (Current: {now_str}).")
    else:
        include_free = st.checkbox(
            "Include Free apps in comparison (apply Revenue ≥ $10,000 rule to Paid apps only)",
            value=True,
            help="When unchecked, strictly applies Revenue ≥ $10,000 to all apps (which leaves only Paid apps).",
        )
        t2_df = apps_all.copy()
        t2_df = t2_df[
            (t2_df["Android_Ver_Num"] > 4.0)
            & (t2_df["Content Rating"] == "Everyone")
            & (t2_df["App"].str.len() <= 30)
            & (t2_df["Size_MB"] > 15)
            & (t2_df["Installs"] >= 10_000)
        ]
        if include_free:
            t2_df = t2_df[(t2_df["Type"] == "Free") | (t2_df["Revenue"] >= 10_000)]
        else:
            t2_df = t2_df[t2_df["Revenue"] >= 10_000]

        top3_cats = (
            t2_df.groupby("Category", as_index=False)["Installs"]
            .sum()
            .sort_values("Installs", ascending=False)
            .head(3)["Category"]
        )
        t2_df = t2_df[t2_df["Category"].isin(top3_cats)]
        comparison = (
            t2_df.groupby("Type", as_index=False)
            .agg({"Installs": "mean", "Revenue": "mean"})
        )
        comparison["Installs"] = comparison["Installs"].round(0)
        comparison["Revenue"] = comparison["Revenue"].round(2)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Filtered Apps", f"{t2_df['App'].nunique():,}")
        c2.metric(
            "Top Category",
            t2_df.groupby("Category")["Installs"].sum().idxmax() if len(t2_df) else "N/A",
        )
        c3.metric("Avg Installs", format_large_number(t2_df["Installs"].mean()) if len(t2_df) else "N/A")
        c4.metric("Avg Revenue", f"${t2_df['Revenue'].mean():,.2f}" if len(t2_df) else "N/A")

        fig_t2 = make_subplots(specs=[[{"secondary_y": True}]])
        fig_t2.add_trace(
            go.Bar(
                x=comparison["Type"],
                y=comparison["Installs"],
                name="Average Installs",
                marker_color="#636EFA",
                offsetgroup=0,
            ),
            secondary_y=False,
        )
        fig_t2.add_trace(
            go.Bar(
                x=comparison["Type"],
                y=comparison["Revenue"],
                name="Average Revenue ($)",
                marker_color="#FFA15A",
                offsetgroup=1,
            ),
            secondary_y=True,
        )
        fig_t2.update_layout(
            title="Average Installs vs Average Revenue: Free vs Paid Apps (Top 3 Categories)",
            barmode="group",
            height=450,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_t2.update_yaxes(title_text="Average Installs", secondary_y=False)
        fig_t2.update_yaxes(title_text="Average Revenue ($)", secondary_y=True)
        st.plotly_chart(fig_t2, width="stretch")
        st.dataframe(comparison, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 3: GPA TASK 3 — Monthly Installs Growth (>20% MoM)
# ---------------------------------------------------------------------------
with tab_t3:
    st.subheader("GPA Task 3: Monthly Installs Trend & >20% MoM Growth")
    st.caption(
        "Business Rules: Categories starting with B, C, E • App name excludes X/Y/Z prefix & letter 'S' • "
        "Reviews > 500 • Multilingual labels (Beauty→Hindi, Business→Tamil, Dating→German) • "
        "Original window: 6 PM – 9 PM IST"
    )
    allowed, now_str = check_ist_window("18:00", "21:00", enforce_time_rules)
    if not allowed:
        st.warning(f"Graph is available only between 6:00 PM and 9:00 PM IST (Current: {now_str}).")
    else:
        t3_df = apps_all.copy()
        t3_df = t3_df[
            t3_df["Category"].str.startswith(("E", "C", "B"), na=False)
            & ~t3_df["App"].str.startswith(("X", "Y", "Z"), na=False)
            & (t3_df["Reviews"] > 500)
            & ~t3_df["App"].str.contains("S", case=False, na=False)
        ].dropna(subset=["Last Updated"])

        t3_df["Month"] = t3_df["Last Updated"].dt.to_period("M").astype(str)
        monthly = t3_df.groupby(["Month", "Category"], as_index=False)["Installs"].sum()
        monthly = monthly.sort_values(["Category", "Month"])
        monthly["MoM_Growth"] = (monthly.groupby("Category")["Installs"].pct_change() * 100).round(2)
        translation_t3 = {
            "BEAUTY": "सौंदर्य (Beauty)",
            "BUSINESS": "வணிகம் (Business)",
            "DATING": "Partnersuche (Dating)",
        }
        monthly["Category_Label"] = monthly["Category"].replace(translation_t3)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Categories", f"{monthly['Category'].nunique()}")
        c2.metric(
            "Top Category",
            monthly.groupby("Category_Label")["Installs"].sum().idxmax() if len(monthly) else "N/A",
        )
        c3.metric("Total Installs", format_large_number(monthly["Installs"].sum()))
        c4.metric("High Growth Periods (>20%)", f"{int((monthly['MoM_Growth'] > 20).sum())}")

        fig_t3 = px.line(
            monthly,
            x="Month",
            y="Installs",
            color="Category_Label",
            markers=True,
            hover_data={"MoM_Growth": ":.2f"},
            title="Monthly Installs Trend by App Category (with >20% MoM Growth Markers)",
        )
        high_growth_pts = monthly[monthly["MoM_Growth"] > 20]
        fig_t3.add_trace(
            go.Scatter(
                x=high_growth_pts["Month"],
                y=high_growth_pts["Installs"],
                mode="markers",
                name="MoM Growth > 20%",
                marker=dict(size=12, symbol="star", color="#FECB52", line=dict(width=1, color="black")),
                text=high_growth_pts["Category_Label"] + " (" + high_growth_pts["MoM_Growth"].astype(str) + "%)",
                hovertemplate="%{text}<br>Month: %{x}<br>Installs: %{y:,}<extra></extra>",
            )
        )
        fig_t3.update_layout(height=480)
        st.plotly_chart(fig_t3, width="stretch")
        st.dataframe(
            monthly.sort_values(["Month", "Installs"], ascending=[False, False]),
            width="stretch",
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# TAB 4: GPA TASK 4 / newsee.py — Bubble Chart
# ---------------------------------------------------------------------------
with tab_t4:
    st.subheader("GPA Task 4 (newsee.py): App Size vs Rating Bubble Chart")
    st.caption(
        "Business Rules: Merged with User Reviews (Sentiment Subjectivity > 0.5) • Rating > 3.5 • "
        "Reviews > 500 • Installs > 50,000 • App excludes letter 'S' • Selected Categories • "
        "Original window: 5 PM – 7 PM IST"
    )
    allowed, now_str = check_ist_window("17:00", "19:00", enforce_time_rules)
    if not allowed:
        st.warning(f"Graph is available only between 5:00 PM and 7:00 PM IST (Current: {now_str}).")
    else:
        required_categories = [
            "GAME",
            "BEAUTY",
            "BUSINESS",
            "COMICS",
            "COMMUNICATION",
            "DATING",
            "ENTERTAINMENT",
            "SOCIAL",
            "EVENTS",
        ]
        merged = pd.merge(
            apps_unique.dropna(subset=["Rating", "Reviews", "Installs", "Size_MB_Raw"]),
            reviews_agg,
            on="App",
            how="inner",
        )
        t4_df = merged[
            (merged["Rating"] > 3.5)
            & (merged["Reviews"] > 500)
            & (merged["Installs"] > 50_000)
            & (merged["Sentiment_Subjectivity"] > 0.5)
            & (~merged["App"].str.contains("S", case=False, na=False))
            & (merged["Category"].isin(required_categories))
        ].copy()

        translation_t4 = {
            "BEAUTY": "सौंदर्य (Beauty)",
            "BUSINESS": "வணிகம் (Business)",
            "DATING": "Partnersuche (Dating)",
        }
        t4_df["Category_Display"] = t4_df["Category"].map(lambda x: translation_t4.get(x, x))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Qualifying Apps", f"{t4_df['App'].nunique()}")
        c2.metric("Categories", f"{t4_df['Category_Display'].nunique()}")
        c3.metric("Avg Rating", f"{t4_df['Rating'].mean():.2f}" if len(t4_df) else "N/A")
        c4.metric("Avg Size (MB)", f"{t4_df['Size_MB_Raw'].mean():.1f}" if len(t4_df) else "N/A")

        color_map = {
            "GAME": "pink",
            "सौंदर्य (Beauty)": "gold",
            "வணிகம் (Business)": "green",
            "COMICS": "orange",
            "COMMUNICATION": "#4C78A8",
            "Partnersuche (Dating)": "red",
            "ENTERTAINMENT": "purple",
            "SOCIAL": "cyan",
            "EVENTS": "gray",
        }
        fig_t4 = px.scatter(
            t4_df,
            x="Size_MB_Raw",
            y="Rating",
            size="Installs",
            color="Category_Display",
            color_discrete_map=color_map,
            hover_name="App",
            hover_data={
                "Installs": ":,",
                "Reviews": ":,",
                "Sentiment_Subjectivity": ":.3f",
                "Size_MB_Raw": ":.1f",
            },
            size_max=55,
            title="Bubble Chart: App Size (MB) vs Average Rating (Bubble Size = Installs)",
            labels={"Size_MB_Raw": "App Size (MB)", "Rating": "Average Rating", "Category_Display": "Category"},
        )
        fig_t4.update_layout(height=520)
        st.plotly_chart(fig_t4, width="stretch")
        st.dataframe(
            t4_df[["App", "Category_Display", "Rating", "Reviews", "Installs", "Size_MB_Raw", "Sentiment_Subjectivity"]],
            width="stretch",
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# TAB 5: GPA TASK 5 — Cumulative Installs Stacked Area
# ---------------------------------------------------------------------------
with tab_t5:
    st.subheader("GPA Task 5: Cumulative Installs Over Time (Stacked Area)")
    st.caption(
        "Business Rules: Rating ≥ 4.2 • Reviews > 1,000 • Size 20–80 MB • App Name without digits • "
        "Categories starting with T or P (Travel→French, Productivity→Spanish, Photography→Japanese) • "
        "Original window: 4 PM – 6 PM IST"
    )
    allowed, now_str = check_ist_window("16:00", "18:00", enforce_time_rules)
    if not allowed:
        st.warning(f"Graph is available only between 4:00 PM and 6:00 PM IST (Current: {now_str}).")
    else:
        t5_df = apps_unique.copy()
        t5_df = t5_df[
            (t5_df["Rating"] >= 4.2)
            & (t5_df["Reviews"] > 1000)
            & (t5_df["Size_MB"].between(20, 80))
            & (~t5_df["App"].str.contains(r"\d", regex=True, na=False))
            & (t5_df["Category"].str.startswith(("T", "P"), na=False))
        ].dropna(subset=["Last Updated"]).copy()

        translation_t5 = {
            "TRAVEL_AND_LOCAL": "Voyage et Local (Travel)",
            "PRODUCTIVITY": "Productividad (Productivity)",
            "PHOTOGRAPHY": "写真 (Photography)",
        }
        t5_df["Category_Display"] = t5_df["Category"].replace(translation_t5)
        t5_df["Month"] = t5_df["Last Updated"].dt.strftime("%b")

        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        install_pivot = (
            t5_df.pivot_table(
                index="Month",
                columns="Category_Display",
                values="Installs",
                aggfunc="sum",
                fill_value=0,
            )
            .reindex(month_order)
            .fillna(0)
        )
        cumulative_installs = install_pivot.cumsum()
        growth = cumulative_installs.replace(0, np.nan).pct_change() * 100
        high_growth_months = growth.gt(25).any(axis=1)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Qualifying Apps", f"{t5_df['App'].nunique()}")
        c2.metric("Categories", f"{t5_df['Category_Display'].nunique()}")
        c3.metric("Total Cumulative Installs", format_large_number(cumulative_installs.iloc[-1].sum()))
        c4.metric("High Growth Months (>25%)", f"{int(high_growth_months.sum())}")

        cum_long = cumulative_installs.reset_index().melt(
            id_vars="Month", var_name="Category", value_name="Cumulative Installs"
        )
        fig_t5 = px.area(
            cum_long,
            x="Month",
            y="Cumulative Installs",
            color="Category",
            category_orders={"Month": month_order},
            title="Cumulative Installs by App Category Over Time (Yellow Bands = >25% MoM Growth)",
        )
        for idx_pos, (m_name, is_high) in enumerate(high_growth_months.items()):
            if is_high:
                fig_t5.add_vrect(
                    x0=idx_pos - 0.35,
                    x1=idx_pos + 0.35,
                    fillcolor="yellow",
                    opacity=0.18,
                    line_width=0,
                )
        fig_t5.update_layout(height=480)
        st.plotly_chart(fig_t5, width="stretch")
        st.dataframe(cumulative_installs, width="stretch")
