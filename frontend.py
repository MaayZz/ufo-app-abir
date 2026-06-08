import streamlit as st
import requests
import pickle
import numpy as np
import os

st.set_page_config(
    page_title="UFO Appearance Predictor", 
    page_icon="🛸", 
    layout="centered"
)

# Résolution de l'URL du Backend
def resolve_backend_url() -> str:
    secret_url = None
    try:
        secret_url = st.secrets.get("BACKEND_URL")
    except Exception:
        pass
    env_url = os.getenv("BACKEND_URL")
    return (secret_url or env_url or "Standalone (Local Model)").rstrip("/")

if "backend_url" not in st.session_state:
    st.session_state.backend_url = resolve_backend_url()

# Chargement local du modèle de prédiction UFO (mis en cache)
@st.cache_resource
def load_local_model():
    try:
        with open("ufo-model.pkl", "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.sidebar.error(f"Could not load local model for standalone: {e}")
        return None

# Interface utilisateur
st.title("🛸 UFO Appearance Sighting Predictor 👽")
st.markdown(
    "Enter the sighting duration in seconds, the latitude, and the longitude "
    "to predict the country where the UFO was likely seen."
)

# Barre latérale
st.sidebar.header("⚙️ Configuration")
mode = st.sidebar.selectbox(
    "Execution Mode", 
    ["Standalone (Local Model)", "FastAPI Backend API"],
    index=0 if st.session_state.backend_url == "Standalone (Local Model)" else 1
)

backend_input = "Standalone (Local Model)"
if mode == "FastAPI Backend API":
    backend_input = st.sidebar.text_input(
        "Backend URL", 
        value=st.session_state.backend_url if st.session_state.backend_url != "Standalone (Local Model)" else "http://127.0.0.1:8000"
    )
st.session_state.backend_url = backend_input

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Info")
st.sidebar.info("""
**Logistic Regression Model:**
- Trained on 80,000 NUFORC sightings.
- Input Features: Sighting duration (1-60s), Latitude, Longitude.
- Target: 5 possible countries (Australia, Canada, Germany, UK, US).
""")

# Formulaire d'entrées
seconds = st.number_input("Sighting Duration (seconds)", min_value=1, max_value=60, value=10, step=1)
latitude = st.number_input("Latitude (e.g. 51.5 for London, 31.2 for Shanghai)", value=50.0, format="%.6f")
longitude = st.number_input("Longitude (e.g. -0.1 for London, 121.4 for Shanghai)", value=-12.0, format="%.6f")

predict_btn = st.button("🔮 Predict Country", use_container_width=True)

if predict_btn:
    with st.spinner("Analyzing coordinates..."):
        if mode == "Standalone (Local Model)":
            local_model = load_local_model()
            if local_model is None:
                st.error("Could not load local model. Check if ufo-model.pkl exists in the app root.")
            else:
                try:
                    prediction = local_model.predict([[seconds, latitude, longitude]])
                    countries = ["Australia", "Canada", "Germany", "UK", "US"]
                    output_idx = int(prediction[0])
                    country_name = countries[output_idx] if 0 <= output_idx < len(countries) else "Unknown"
                    
                    st.success(f"### 👽 Likely country: **{country_name}**")
                    st.info(f"Geographical coordinates mapped to encoded class label index: {output_idx}")
                except Exception as e:
                    st.error(f"Error during local prediction: {e}")
        else:
            payload = {"seconds": seconds, "latitude": latitude, "longitude": longitude}
            try:
                res = requests.post(
                    f"{st.session_state.backend_url}/predict",
                    json=payload,
                    timeout=8
                )
                res.raise_for_status()
                result = res.json()
                
                if "error" in result:
                    st.error(result["error"])
                else:
                    country_name = result["country"]
                    st.success(f"### 👽 Likely country: **{country_name}**")
                    st.info(f"FastAPI Backend class index returned: {result['class_idx']}")
            except Exception as e:
                st.error(f"Could not connect to FastAPI backend at {st.session_state.backend_url} : {e}")

st.markdown("---")
st.caption("Backend: FastAPI | Frontend: Streamlit | Deploy on Streamlit Cloud using the Standalone mode.")
