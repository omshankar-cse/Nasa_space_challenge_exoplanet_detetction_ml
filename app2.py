import streamlit as st
import pandas as pd
import joblib

# --- LOAD SAVED ARTIFACTS ---
# We load the model, the scaler, and the list of model columns.

@st.cache_resource
def load_artifacts(model_path, scaler_path, columns_path):
    """Loads the pre-trained model, scaler, and column names."""
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        model_columns = joblib.load(columns_path)
        return model, scaler, model_columns
    except FileNotFoundError as e:
        st.error(f"Error loading files: {e}. Please ensure model.joblib, scaler.joblib, and model_columns.joblib are in the correct directory.")
        return None, None, None
    except Exception as e:
        st.error(f"An error occurred: {e}")
        return None, None, None

# Load the artifacts
model, scaler, model_columns = load_artifacts(
    'exoplanet_classifier.joblib',
    'scaler.joblib',
    'model_columns.joblib'
)


# --- APP LAYOUT ---

st.title('Exoplanet Classification App')
st.write("""
This app predicts whether a Kepler Object of Interest (KOI) is a **Confirmed Exoplanet** or a **False Positive**.
Input the parameters of the KOI in the sidebar to get a prediction.
""")

# Sidebar for user input
st.sidebar.header('Input Parameters')

def user_input_features():
    # Create sliders and number inputs for all features
    koi_score = st.sidebar.slider('KOI Score (Composite value)', 0.0, 1.0, 0.95, 0.01)
    koi_fpflag_nt = st.sidebar.selectbox('Not Transit-Like Flag', (0, 1))
    koi_fpflag_ss = st.sidebar.selectbox('Stellar Eclipse Flag', (0, 1))
    koi_fpflag_co = st.sidebar.selectbox('Centroid Offset Flag', (0, 1))
    koi_fpflag_ec = st.sidebar.selectbox('Ephemeris Match Flag', (0, 1))
    koi_period = st.sidebar.number_input('Orbital Period (days)', value=50.0, format="%.4f")
    koi_time0bk = st.sidebar.number_input('Transit Epoch (BJD-2454833)', value=135.0, format="%.4f")
    koi_impact = st.sidebar.slider('Impact Parameter', 0.0, 1.5, 0.5)
    koi_duration = st.sidebar.number_input('Transit Duration (hours)', value=3.0, format="%.4f")
    koi_depth = st.sidebar.number_input('Transit Depth (ppm)', value=1000.0)
    koi_prad = st.sidebar.number_input('Planetary Radius (Earth radii)', value=2.0, format="%.2f")
    koi_teq = st.sidebar.number_input('Equilibrium Temperature (K)', value=1000)
    koi_insol = st.sidebar.number_input('Insolation Flux (Earth flux)', value=100.0, format="%.2f")
    koi_model_snr = st.sidebar.number_input('Transit Signal-to-Noise Ratio', value=25.0, format="%.1f")
    koi_tce_plnt_num = st.sidebar.selectbox('TCE Planet Number', (1, 2, 3, 4, 5))
    koi_steff = st.sidebar.number_input('Stellar Effective Temperature (K)', value=5500)
    koi_slogg = st.sidebar.number_input('Stellar Surface Gravity (log10(g))', value=4.5, format="%.2f")
    koi_srad = st.sidebar.number_input('Stellar Radius (Solar radii)', value=1.0, format="%.2f")
    ra = st.sidebar.number_input('Right Ascension (degrees)', value=290.0, format="%.4f")
    dec = st.sidebar.number_input('Declination (degrees)', value=45.0, format="%.4f")
    koi_kepmag = st.sidebar.number_input('Kepler-band Magnitude', value=15.0, format="%.2f")

    # Collect data into a dictionary
    data = {'koi_score': koi_score, 'koi_fpflag_nt': koi_fpflag_nt, 'koi_fpflag_ss': koi_fpflag_ss,
            'koi_fpflag_co': koi_fpflag_co, 'koi_fpflag_ec': koi_fpflag_ec, 'koi_period': koi_period,
            'koi_time0bk': koi_time0bk, 'koi_impact': koi_impact, 'koi_duration': koi_duration,
            'koi_depth': koi_depth, 'koi_prad': koi_prad, 'koi_teq': koi_teq, 'koi_insol': koi_insol,
            'koi_model_snr': koi_model_snr, 'koi_tce_plnt_num': koi_tce_plnt_num, 'koi_steff': koi_steff,
            'koi_slogg': koi_slogg, 'koi_srad': koi_srad, 'ra': ra, 'dec': dec, 'koi_kepmag': koi_kepmag}
    
    # Convert dictionary to a pandas DataFrame with the correct index
    features = pd.DataFrame(data, index=[0])
    return features

# Get user input
input_df = user_input_features()

# Display the user input
st.subheader('User Input Parameters')
st.write(input_df)

# Prediction button
if st.sidebar.button('Predict'):
    if model is not None and scaler is not None and model_columns is not None:
        # Ensure the input DataFrame has columns in the same order as the model expects
        input_df = input_df[model_columns]

        # --- SCALING ---
        # Scale the user input features using the loaded scaler
        input_scaled = scaler.transform(input_df)

        # Make prediction on the scaled data
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)

        st.subheader('Prediction')
        # Assuming 1 is 'CONFIRMED' and 0 is 'FALSE POSITIVE'
        if prediction[0] == 1:
            st.success('**Result: Confirmed Exoplanet** ✅')
        else:
            st.info('**Result: False Positive** ❌')

        st.subheader('Prediction Probability')
        st.write(f"Probability of being a **False Positive**: {prediction_proba[0][0]:.2%}")
        st.write(f"Probability of being a **Confirmed Exoplanet**: {prediction_proba[0][1]:.2%}")

# --- FEATURE IMPORTANCES ---
if model is not None and model_columns is not None:
    with st.expander("View Feature Importances"):
        st.write("The chart below shows the relative importance of each feature in the model's decision-making process.")
        
        # Get feature importances from the model
        feature_importances = pd.DataFrame(model.feature_importances_, index=model_columns, columns=['importance'])
        feature_importances = feature_importances.sort_values('importance', ascending=False)
        
        # Create a bar chart
        st.bar_chart(feature_importances)
