# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import os

st.set_page_config(page_title="Real Estate Investment Dashboard", layout="wide")

# --------------------------
# Utilities / Helpers
# --------------------------

@st.cache_data(show_spinner=False)
def load_data(path):
    """
    Load dataset from a path. Supports plain CSV and gzip-compressed CSV (.gz).
    We let pandas infer compression but manually choose when necessary.
    Returns a DataFrame.
    """
    # safety: expand user & absolute path
    path = os.path.expanduser(path)

    if not os.path.exists(path):
        # try alternate extensions if available
        alt_csv = None
        if path.endswith(".csv"):
            alt_csv = path + ".gz"
        elif path.endswith(".csv.gz") or path.endswith(".gz"):
            alt_csv = path.replace(".gz", "")  # try removing .gz
        else:
            alt_csv = path + ".gz"

        if alt_csv and os.path.exists(alt_csv):
            path = alt_csv
        else:
            raise FileNotFoundError(path)

    # let pandas auto-detect compression (compression='infer')
    df = pd.read_csv(path, compression='infer')
    return df

def classify_investment(score):
    # same thresholds as your notebook
    if score >= 0.75:
        return "Excellent"
    elif score >= 0.50:
        return "Good"
    elif score >= 0.30:
        return "Moderate"
    else:
        return "Risky"

def calc_future_price(current_price_lakhs, r=0.08, t=5):
    """Compound growth: Future = current * (1+r)^t"""
    return current_price_lakhs * ((1 + r) ** t)

def download_df_as_csv(df, filename="export.csv"):
    """
    Return CSV bytes for Streamlit download:
    st.download_button(label, data=download_df_as_csv(df), file_name="export.csv")
    """
    return df.to_csv(index=False).encode('utf-8')


# --------------------------
# Load dataset
# --------------------------
# Prefer gzip if present — set to your preferred default filename (we'll detect)
CSV_NAME = "India_housing_Prices.csv"
GZ_NAME = "India_housing_Prices.csv.gz"

# choose the path that exists (prefer gz)
if os.path.exists(GZ_NAME):
    DATA_PATH = GZ_NAME
elif os.path.exists(CSV_NAME):
    DATA_PATH = CSV_NAME
else:
    # fallback to CSV (load_data will attempt to find neighbors if possible)
    DATA_PATH = CSV_NAME

try:
    df = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(
        f"Dataset not found. Looking for:\n• {GZ_NAME}\n• {CSV_NAME}\n\n"
        "Please place one of these files into the project folder "
        "or update DATA_PATH to point to your dataset."
    )
    st.stop()

# ensure expected columns exist (safe defaults)
expected_cols = [
    'ID','State','City','Locality','Property_Type','BHK','Size_in_SqFt','Price_in_Lakhs','Price_per_SqFt',
    'Year_Built','Furnished_Status','Floor_No','Total_Floors','Age_of_Property','Nearby_Schools','Nearby_Hospitals',
    'Public_Transport_Accessibility','Parking_Space','Security','Amenities','Facing','Owner_Type','Availability_Status',
    'Amenities_Count','Floor_Category','Log_Price_per_SqFt','Future_Price_5Y_fixed','composite_score','Good_Investment',
    'Investment_Reason','Locality_Median_PPSQFT','ROI_5Y_percent','Composite_Score','Investment_Rating'
]
# not all need to be present; we will check and fallback in code

# --------------------------
# Header
# --------------------------
st.title("🏠 Real Estate Investment Dashboard")
st.markdown(
    """
    Analyze price trends, locality performance, and investment potential across India.
    Use the **EDA** tab (left filters appear only there) for exploratory analysis.
    Use **Predict** tab to let a customer evaluate a particular property (City -> Locality).
    """
)

# --------------------------
# Tabs (main navigation)
# --------------------------
tabs = st.tabs(["Overview", "EDA", "Investment Scores", "Top Portfolios", "Predict", "Export"])

# --------------------------
# Overview Tab
# --------------------------
with tabs[0]:
    st.header("Overview")
    st.markdown(f"**Total properties in dataset:** {len(df):,}")
    st.markdown("**Quick dataset preview (first 5 rows):**")
    st.dataframe(df.head(5), use_container_width=True)

    # Basic numeric stats
    st.subheader("Basic numeric statistics")
    numeric_cols = ["Price_in_Lakhs", "Size_in_SqFt", "Price_per_SqFt", "Future_Price_5Y_fixed"]
    available_numeric = [c for c in numeric_cols if c in df.columns]
    if available_numeric:
        st.table(df[available_numeric].describe().T.round(3))
    else:
        st.info("Numeric columns for basic stats are missing.")

    st.subheader("Price distribution (sample visual + text)")
    col1, col2 = st.columns([2,1])
    with col1:
        if "Price_in_Lakhs" in df.columns:
            fig, ax = plt.subplots(figsize=(8,4))
            sns.histplot(df["Price_in_Lakhs"], bins=50, kde=True, ax=ax)
            ax.set_xlabel("Price (Lakhs)")
            ax.set_ylabel("Count")
            st.pyplot(fig)
        else:
            st.info("Column 'Price_in_Lakhs' not found.")
    with col2:
        if "Price_in_Lakhs" in df.columns:
            desc = df["Price_in_Lakhs"].describe()
            st.write("**Price_in_Lakhs stats**")
            st.write(desc.round(3))
        else:
            st.write("No price column.")

# --------------------------
# EDA Tab (sidebar filters should appear only here)
# --------------------------
with tabs[1]:
    st.header("Exploratory Data Analysis (EDA)")

    # --- Sidebar controls only when inside this block ---
    st.sidebar.header("Filters (EDA only)")
    # Basic filters: City, Property_Type, BHK, Price range, Size range, Furnished
    cities_all = sorted(df["City"].dropna().unique())
    selected_cities = st.sidebar.multiselect("City", cities_all, default=None)

    prop_types = sorted(df["Property_Type"].dropna().unique()) if "Property_Type" in df.columns else []
    selected_pt = st.sidebar.multiselect("Property Type", prop_types, default=None)

    bhk_vals = sorted(df["BHK"].dropna().unique()) if "BHK" in df.columns else []
    selected_bhk = st.sidebar.multiselect("BHK", bhk_vals, default=None)

    # Price range slider only if Price column exists
    if "Price_in_Lakhs" in df.columns:
        pmin = int(df["Price_in_Lakhs"].min())
        pmax = int(df["Price_in_Lakhs"].max())
        price_range = st.sidebar.slider("Price Range (Lakhs)", pmin, pmax, (pmin, pmax))
    else:
        price_range = None

    # Size range
    if "Size_in_SqFt" in df.columns:
        smin = int(df["Size_in_SqFt"].min())
        smax = int(df["Size_in_SqFt"].max())
        size_range = st.sidebar.slider("Size Range (SqFt)", smin, smax, (smin, smax))
    else:
        size_range = None

    # Furnished
    furnished_opts = sorted(df["Furnished_Status"].dropna().unique()) if "Furnished_Status" in df.columns else []
    selected_furnished = st.sidebar.multiselect("Furnished Status", furnished_opts, default=None)

    # Parking / Security / Availability
    ps_opts = sorted(df["Parking_Space"].dropna().unique()) if "Parking_Space" in df.columns else []
    selected_parking = st.sidebar.multiselect("Parking", ps_opts, default=None)
    sec_opts = sorted(df["Security"].dropna().unique()) if "Security" in df.columns else []
    selected_security = st.sidebar.multiselect("Security", sec_opts, default=None)
    avail_opts = sorted(df["Availability_Status"].dropna().unique()) if "Availability_Status" in df.columns else []
    selected_avail = st.sidebar.multiselect("Availability", avail_opts, default=None)

    # Apply filters to a working copy
    eda_df = df.copy()
    if selected_cities:
        eda_df = eda_df[eda_df["City"].isin(selected_cities)]
    if selected_pt:
        eda_df = eda_df[eda_df["Property_Type"].isin(selected_pt)]
    if selected_bhk:
        eda_df = eda_df[eda_df["BHK"].isin(selected_bhk)]
    if price_range and "Price_in_Lakhs" in eda_df.columns:
        eda_df = eda_df[(eda_df["Price_in_Lakhs"] >= price_range[0]) & (eda_df["Price_in_Lakhs"] <= price_range[1])]
    if size_range and "Size_in_SqFt" in eda_df.columns:
        eda_df = eda_df[(eda_df["Size_in_SqFt"] >= size_range[0]) & (eda_df["Size_in_SqFt"] <= size_range[1])]
    if selected_furnished:
        eda_df = eda_df[eda_df["Furnished_Status"].isin(selected_furnished)]
    if selected_parking:
        eda_df = eda_df[eda_df["Parking_Space"].isin(selected_parking)]
    if selected_security:
        eda_df = eda_df[eda_df["Security"].isin(selected_security)]
    if selected_avail:
        eda_df = eda_df[eda_df["Availability_Status"].isin(selected_avail)]

    st.markdown(f"**Filtered properties:** {len(eda_df):,}")

    # --- EDA visuals + text (concise set) ---
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Price distribution (filtered)")
        if "Price_in_Lakhs" in eda_df.columns:
            fig, ax = plt.subplots(figsize=(8,3.5))
            sns.histplot(eda_df["Price_in_Lakhs"], bins=40, kde=True, ax=ax)
            ax.set_xlabel("Price (Lakhs)")
            st.pyplot(fig)
        else:
            st.info("Price_in_Lakhs not found.")

    with col2:
        st.subheader("Price per SqFt (log) by State — median")
        if "Log_Price_per_SqFt" in eda_df.columns and "State" in eda_df.columns:
            state_med = eda_df.groupby("State")["Log_Price_per_SqFt"].median().sort_values(ascending=False).head(10)
            st.table(state_med.to_frame("median_log_ppsqft").round(4))
        else:
            st.info("Log_Price_per_SqFt / State columns missing.")

    st.subheader("Top localities by Price per SqFt (filtered)")
    if "Price_per_SqFt" in eda_df.columns:
        top_local = eda_df.groupby(["City","Locality"])["Price_per_SqFt"].mean().reset_index().sort_values("Price_per_SqFt", ascending=False).head(10)
        st.dataframe(top_local, use_container_width=True)
    else:
        st.info("Price_per_SqFt missing.")

    st.subheader("BHK distribution by city (filtered)")
    if "City" in eda_df.columns and "BHK" in eda_df.columns:
        city_bhk = eda_df.groupby(["City","BHK"]).size().unstack(fill_value=0)
        # display top 10 cities by total
        top_city_names = eda_df["City"].value_counts().head(10).index
        st.bar_chart(city_bhk.loc[top_city_names])
    else:
        st.info("City or BHK missing.")

    # Provide textual summary that can be copied
    st.markdown("**Quick textual summary (copyable)**")
    try:
        median_price = eda_df["Price_in_Lakhs"].median()
        median_ppsqft = eda_df["Price_per_SqFt"].median()
        st.code(f"Filtered count: {len(eda_df)}\nMedian Price (Lakhs): {median_price:.2f}\nMedian Price_per_SqFt: {median_ppsqft:.2f}")
    except Exception:
        st.info("Not enough columns for text summary.")

# --------------------------
# Investment Scores Tab
# --------------------------
with tabs[2]:
    st.header("Investment Scores")
    st.markdown("This section shows composite scores and ratings. These scores come from your dataset (column `composite_score` / `Composite_Score`).")

    # Check composite columns
    if "composite_score" not in df.columns and "Composite_Score" not in df.columns:
        st.warning("Composite score column missing. Run preprocessing to add 'composite_score' or 'Composite_Score' to the dataset.")
    else:
        comp_col = "composite_score" if "composite_score" in df.columns else "Composite_Score"
        st.subheader("Composite Score distribution")
        fig, ax = plt.subplots(figsize=(8,3.5))
        sns.histplot(df[comp_col].dropna(), bins=40, kde=True, ax=ax)
        ax.set_xlabel("Composite Score")
        st.pyplot(fig)

        st.subheader("Investment Rating counts")
        if "Investment_Rating" in df.columns:
            st.table(df["Investment_Rating"].value_counts())
        else:
            # produce ratings from composite
            rating_series = df[comp_col].apply(classify_investment)
            st.table(rating_series.value_counts())

        st.subheader("Top examples (High composite score)")
        top_examples = df.sort_values(by=comp_col, ascending=False).head(10)[
            ["State","City","Locality","Property_Type","BHK","Price_in_Lakhs","Price_per_SqFt", comp_col, "Good_Investment"]
            ].reset_index(drop=True)
        st.dataframe(top_examples, use_container_width=True)

# --------------------------
# Top Portfolios Tab
# --------------------------
with tabs[3]:
    st.header("Top Portfolios (Top 10% / Top 5%)")
    st.markdown("Inspect 'Top 10%' and 'Top 5%' portfolios based on composite score.")

    if "composite_score" in df.columns or "Composite_Score" in df.columns:
        comp_col = "composite_score" if "composite_score" in df.columns else "Composite_Score"
        top10_threshold = df[comp_col].quantile(0.90)
        top5_threshold = df[comp_col].quantile(0.95)

        top10_df = df[df[comp_col] >= top10_threshold]
        top5_df = df[df[comp_col] >= top5_threshold]

        st.subheader("Top 10% summary")
        st.markdown(f"Total properties in Top 10%: {len(top10_df):,}")
        st.dataframe(top10_df[["State","City","Locality","Property_Type","BHK","Price_in_Lakhs", comp_col, "Future_Price_5Y_fixed"]].head(20), use_container_width=True)

        st.subheader("Top 5% summary")
        st.markdown(f"Total properties in Top 5%: {len(top5_df):,}")
        st.dataframe(top5_df[["State","City","Locality","Property_Type","BHK","Price_in_Lakhs", comp_col, "Future_Price_5Y_fixed"]].head(20), use_container_width=True)

        st.subheader("Top cities by Top10% portfolio count")
        top10_city = top10_df["City"].value_counts().head(10)
        st.bar_chart(top10_city)
    else:
        st.info("Composite score column not found; cannot compute top portfolios.")

# --------------------------
# Predict Tab - customer input + rating
# --------------------------
with tabs[4]:
    st.header("Predict: Customer-friendly Investment Check")
    st.markdown(
        """
        Customer enters property details (City only, locality removed)  
        along with proposed price & size.  
        The dashboard will estimate an investment rating using **city-level medians**.
        """
    )

    # ----------------------------
    # City Selection (Locality Removed)
    # ----------------------------
    city_list = sorted(df["City"].dropna().unique())
    selected_city = st.selectbox("Select City", options=["-- Select City --"] + city_list)

    # ----------------------------
    # Other Inputs
    # ----------------------------
    col1, col2, col3 = st.columns([1,1,1])
    with col1:
        input_bhk = st.selectbox("BHK", options=sorted(df["BHK"].dropna().unique()))
        input_property_type = st.selectbox("Property Type", options=sorted(df["Property_Type"].dropna().unique()))
    with col2:
        input_size = st.number_input("Size (SqFt)", min_value=100, value=1000, step=50)
        input_price = st.number_input("Proposed Price (Lakhs)", min_value=0.0, value=100.0, step=1.0)
    with col3:
        st.write(" ")
        predict_button = st.button("Predict Investment Rating")

    # ----------------------------
    # Prediction Logic
    # ----------------------------
    if predict_button:

        if selected_city == "-- Select City --":
            st.error("Please select a City.")
        else:

            # Compute PPSQFT
            input_ppsqft = (input_price * 100000) / max(1, input_size)

            # ----------------------------
            # City median PPSQFT (locality removed)
            # ----------------------------
            city_med_ppsqft = df.loc[df["City"] == selected_city, "Price_per_SqFt"].median()
            if np.isnan(city_med_ppsqft):
                city_med_ppsqft = df["Price_per_SqFt"].median()

            # ----------------------------
            # Composite Score Median (City-level)
            # ----------------------------
            if "composite_score" in df.columns:
                city_comp_med = df.loc[df["City"] == selected_city, "composite_score"].median()
                if np.isnan(city_comp_med):
                    city_comp_med = df["composite_score"].median()

            elif "Composite_Score" in df.columns:
                city_comp_med = df["Composite_Score"].median()

            else:
                city_comp_med = 0.55

            # Price advantage
            price_advantage_score = 1.0 if input_ppsqft < city_med_ppsqft else 0.0

            # Final Composite
            est_composite = (city_comp_med * 0.7) + (price_advantage_score * 0.3)
            est_composite = float(np.clip(est_composite, 0.0, 1.0))

            # Rating
            est_rating = classify_investment(est_composite)

            # Future price (5y @ 8%)
            future_price = calc_future_price(input_price, r=0.08, t=5)
            roi_percent = ((future_price - input_price) / input_price) * 100 if input_price > 0 else np.nan

            # ----------------------------
            # Output
            # ----------------------------
            st.subheader("Prediction Result")
            st.metric("Estimated Investment Rating", est_rating)
            st.write(f"Composite Score (estimated): **{est_composite:.3f}**")
            st.write(f"Input Price per SqFt: **{input_ppsqft:.2f}**")
            st.write(f"City median Price per SqFt: **{city_med_ppsqft:.2f}**")
            st.write(f"Price Advantage: **{'Yes' if price_advantage_score==1.0 else 'No'}**")
            st.write(f"Projected Future Price (5Y, r=8%): **{future_price:.2f} Lakhs**")
            st.write(f"Estimated ROI over 5 years: **{roi_percent:.2f}%**")

            # reasons
            reasons = []
            if price_advantage_score == 1.0:
                reasons.append("Cheaper than city median (price advantage)")
            else:
                reasons.append("Priced at/above city median")

            if est_composite >= 0.75:
                reasons.append("High composite quality (amenities, transport, safety proxy)")
            elif est_composite >= 0.50:
                reasons.append("Moderate composite quality")
            else:
                reasons.append("Lower composite score - higher risk")

            st.write("**Why this rating?**")
            st.write(", ".join(reasons))

            st.info(
                "Note: Locality selection removed due to linking issues. "
                "Prediction now uses **city-level medians** for estimation."
            )

# --------------------------
# Export Tab
# --------------------------
with tabs[5]:
    st.header("Export / Save")
    st.markdown("Download cleaned dataset or top portfolios for reporting.")
    # Save current df to CSV
    csv = download_df_as_csv(df)
    st.download_button("Download full dataset (CSV)", data=csv, file_name="india_housing_prices_export.csv", mime="text/csv")

    # top 10% & 5% bundles
    if "composite_score" in df.columns or "Composite_Score" in df.columns:
        comp_col = "composite_score" if "composite_score" in df.columns else "Composite_Score"
        top10 = df.nlargest(int(len(df)*0.10), comp_col)
        top5 = df.nlargest(int(len(df)*0.05), comp_col)
        st.download_button("Download Top 10% (CSV)", data=download_df_as_csv(top10), file_name="top10_percent.csv")
        st.download_button("Download Top 5% (CSV)", data=download_df_as_csv(top5), file_name="top5_percent.csv")
    else:
        st.info("Composite score missing — cannot export top portfolios.")

    st.markdown("You can also copy textual summaries from other tabs for reporting.")

# --------------------------
# End
# --------------------------
st.markdown("---")
st.caption("App generated: Predict uses locality medians + simple heuristics. For production-grade predictions integrate a trained model (classification/regression) and MLflow to track experiments.")
