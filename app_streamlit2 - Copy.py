import streamlit as st
import pandas as pd
import joblib

# Background image
st.markdown(
    """
    <style>
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1501785888041-af3ef285b470");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load model files
model = joblib.load("tourism_model.pkl")
le = joblib.load("label_encoder.pkl")

# Load dataset
df = pd.read_csv("Top Indian Places to Visit.csv")
states = sorted(df["State"].unique())

st.title("🇮🇳 Indian Tourism Recommendation System")

st.write("Select a state to predict the type of tourist place.")

# User input
state = st.selectbox("Select State", states)

if st.button("Predict Place Type"):

    state_encoded = le.transform([state])[0]

    input_df = pd.DataFrame({
        "State": [state_encoded]
    })

    prediction = model.predict(input_df)

    st.success(f"Recommended Place Type: **{prediction[0]}**")

    st.markdown(
        """
        <style>
        .stApp {
            background: url("https://images.unsplash.com/photo-1501785888041-af3ef285b470");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }

        .stApp::before {
            content: "";
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: inherit;
            filter: blur(8px);
            z-index: -1;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


