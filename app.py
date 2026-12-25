
import streamlit as st
import pandas as pd
from pathlib import Path
from krr_crop_system import load_knowledge, recommend

# Page Configuration
st.set_page_config(
    page_title="Agriculture Crop Selection",
    page_icon="🌱",
    layout="wide"
)

# Application Title
st.title("🌱 Agriculture Crop Selection Rule System")

st.caption(
    "Developed by Samreen Saboor | 16217 | KRR-A23"
)

st.write(
    "An intelligent crop recommendation system using "
    "Knowledge Representation and Logical Reasoning."
)

# Load Dataset and Knowledge Base
data_path = Path(__file__).parent / "Crop_recommendation.csv"

df, profiles, spans = load_knowledge(data_path)

# Dashboard Metrics
st.subheader("System Dashboard")

c1, c2, c3 = st.columns(3)

c1.metric("Dataset Records", len(df))
c2.metric("Crop Types", len(profiles))
c3.metric("Production Rules", 24)

st.divider()

# Sidebar Inputs
st.sidebar.header("🌾 Enter Crop Conditions")

N = st.sidebar.number_input(
    "Nitrogen (N)", 0, 300, 80
)

P = st.sidebar.number_input(
    "Phosphorus (P)", 0, 300, 47
)

K = st.sidebar.number_input(
    "Potassium (K)", 0, 300, 40
)

temperature = st.sidebar.number_input(
    "Temperature (°C)", -10.0, 60.0, 23.0
)

humidity = st.sidebar.number_input(
    "Humidity (%)", 0.0, 100.0, 82.0
)

ph = st.sidebar.number_input(
    "Soil pH", 0.0, 14.0, 6.4
)

rainfall = st.sidebar.number_input(
    "Rainfall (mm)", 0.0, 1000.0, 210.0
)

# Pakistani Agricultural Seasons
season_options = {
    "Kharif (خریف) - June to October": "Kharif",
    "Rabi (ربیع) - October to April": "Rabi",
    "Zaid (زید) - March to June": "Zaid"
}

selected_season = st.sidebar.selectbox(
    "🇵🇰 Pakistani Agricultural Season",
    list(season_options.keys()),
    index=1
)

season = season_options[selected_season]

# Season Information
season_information = {
    "Kharif": "Summer/Monsoon season. Major crops include Rice, Maize and Cotton.",
    "Rabi": "Winter season. Major crops include Wheat, Barley and Gram.",
    "Zaid": "Short summer season. Major crops include Watermelon, Melon and Cucumber."
}

st.sidebar.info(season_information[season])

# Irrigation Availability
irrigation = st.sidebar.selectbox(
    "Irrigation Available",
    ["No", "Yes"]
)

# Recommendation Button
if st.sidebar.button("🌱 Recommend Crop", use_container_width=True):

    facts = {
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall,
        "season": season,
        "irrigation": irrigation == "Yes"
    }

    # Generate Recommendations
    results = recommend(facts, profiles, spans)

    st.subheader("🌱 Crop Recommendation Results")

    if results["status"] != "VALID":

        st.error("Invalid input conditions.")

    elif results["shortlist"]:

        best = results["shortlist"][0]

        # Best Recommended Crop
        st.success(
            f"Best Recommended Crop: {best['crop'].title()}"
        )

        # Suitability Score
        st.metric(
            "Suitability Score",
            f"{best['pct']}%"
        )

        st.write(
            f"Selected Pakistani Season: **{selected_season}**"
        )

        # Ranked Recommendations
        st.subheader("🏆 Ranked Crop Recommendations")

        ranking = pd.DataFrame([
            {
                "Crop": e["crop"].title(),
                "Suitability (%)": e["pct"]
            }
            for e in results["shortlist"]
        ])

        st.dataframe(
            ranking,
            use_container_width=True,
            hide_index=True
        )

        # Suitability Chart
        st.subheader("📊 Crop Suitability Comparison")

        st.bar_chart(
            ranking.set_index("Crop")
        )

        # Explanation
        with st.expander("🔍 Why Was This Crop Recommended?"):

            st.write("**Recommendation Explanation:**")

            for line in best["trace"]:
                st.write("•", line)

            st.write("**Agricultural Advice:**")

            for line in best["advice"]:
                st.info(line)

    else:

        st.warning("No suitable crop found.")

        st.write(results["advisory"])

    # Rule Firing Trace
    with st.expander("⚙️ Rule-Firing Trace"):

        for line in results["ctx"]["trace"]:
            st.write(line)

    # Warnings
    if results["ctx"]["warnings"]:

        st.subheader("⚠️ System Warnings")

        for warning in results["ctx"]["warnings"]:
            st.warning(warning)

    # Rejected Crops
    with st.expander("❌ Rejected Crops and Reasons"):

        for crop in results["rejected"]:

            st.write(
                crop["crop"].title(),
                ":",
                "; ".join(crop["reasons"])
            )

# Dataset Analysis
st.divider()

st.header("📊 Dataset Analysis")

tab1, tab2, tab3, tab4 = st.tabs([
    "Dataset",
    "Crop Distribution",
    "Average Rainfall",
    "Average Temperature"
])

# Complete Dataset
with tab1:

    st.subheader("Agriculture Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )

# Crop Distribution
with tab2:

    st.subheader("Crop Distribution")

    crop_distribution = df["label"].value_counts()

    st.bar_chart(crop_distribution)

# Average Rainfall
with tab3:

    st.subheader("Average Rainfall by Crop")

    rainfall_data = (
        df.groupby("label")["rainfall"].mean()
    )

    st.bar_chart(rainfall_data)

# Average Temperature
with tab4:

    st.subheader("Average Temperature by Crop")

    temperature_data = (
        df.groupby("label")["temperature"].mean()
    )

    st.bar_chart(temperature_data)

# Footer
st.divider()

st.caption(
    "KRR Final Project | BS Artificial Intelligence | "
    "5th Semester | Samreen Saboor"
)

st.caption(
    "Pakistani Agricultural Seasons: "
    "Kharif | Rabi | Zaid"
)

