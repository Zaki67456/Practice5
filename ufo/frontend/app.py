import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8001"

st.set_page_config(page_title="UFO Sighting Predictor", page_icon="🛸", layout="centered")

st.title("🛸 UFO Sighting Country Predictor")
st.markdown(
    "Enter the details of a UFO sighting and we'll predict which country it was reported from."
)

# --- Check backend health ---
@st.cache_data(ttl=30)
def get_countries():
    try:
        r = requests.get(f"{BACKEND_URL}/", timeout=5)
        r.raise_for_status()
        return r.json().get("countries", [])
    except Exception:
        return []

countries = get_countries()
if not countries:
    st.warning(
        f"Cannot reach the backend at {BACKEND_URL}. "
        "Start it first:\n\n"
        "`uvicorn main:app --port 8001 --reload` in the `ufo/backend/` folder."
    )

# --- Input form ---
st.subheader("Sighting Details")

with st.form("predict_form"):
    col1, col2 = st.columns(2)

    with col1:
        seconds = st.number_input(
            "Duration (seconds)",
            min_value=1,
            max_value=100000,
            value=300,
            step=10,
            help="How long the sighting lasted in seconds (e.g. 300 = 5 minutes)",
        )
        latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=40.0,
            step=0.1,
            format="%.4f",
        )

    with col2:
        longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=-75.0,
            step=0.1,
            format="%.4f",
        )
        st.markdown("")
        st.markdown("")
        st.markdown("#### Quick location presets")
        preset = st.selectbox(
            "Use a preset location",
            ["(none)", "New York, USA", "London, UK", "Toronto, Canada",
             "Sydney, Australia", "Berlin, Germany"],
        )

    submitted = st.form_submit_button("🔍 Predict Country", use_container_width=True)

# Apply preset
presets = {
    "New York, USA":       (40.7128, -74.0060),
    "London, UK":          (51.5074,  -0.1278),
    "Toronto, Canada":     (43.6532, -79.3832),
    "Sydney, Australia":   (-33.8688, 151.2093),
    "Berlin, Germany":     (52.5200,  13.4050),
}

# --- Prediction ---
if submitted:
    lat, lon = latitude, longitude
    if preset != "(none)" and preset in presets:
        lat, lon = presets[preset]

    with st.spinner("Predicting..."):
        try:
            response = requests.post(
                f"{BACKEND_URL}/predict",
                json={"seconds": seconds, "latitude": lat, "longitude": lon},
                timeout=10,
            )
            response.raise_for_status()
            result = response.json()

            country = result["country"].upper()
            confidence = result["confidence"]
            all_probs = result["all_probabilities"]

            st.success(f"## Predicted Country: **{country}**")
            st.metric("Confidence", f"{confidence * 100:.1f}%")

            st.subheader("Probability by country")
            for item in all_probs:
                label = f"{item['country'].upper()}  —  {item['probability']*100:.1f}%"
                st.progress(item["probability"], text=label)

        except requests.exceptions.ConnectionError:
            st.error(
                f"Cannot connect to backend at {BACKEND_URL}. "
                "Make sure it is running."
            )
        except requests.exceptions.HTTPError as e:
            detail = response.json().get("detail", str(e))
            st.error(f"Backend error: {detail}")
        except Exception as e:
            st.error(f"Unexpected error: {e}")

# --- Map hint ---
st.markdown("---")
st.subheader("Tip: Pick coordinates on a map")
st.markdown(
    "Use [latlong.net](https://www.latlong.net/) or Google Maps "
    "(right-click → 'What's here?') to get latitude/longitude for any location."
)
st.caption("Backend: FastAPI + Uvicorn | Model: Logistic Regression on NUFORC dataset")
