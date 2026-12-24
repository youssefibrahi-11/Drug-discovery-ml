import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

MODEL_PATH = Path(__file__).parent / "bbbp_best_model_pipeline.joblib"

st.set_page_config(
    page_title="BBBP Drug Prediction System",
    page_icon="💊",
    layout="wide"
)

st.markdown("""
<style>
    .main { background-color: #f7f9fc; }
    .stButton > button {
        background-color: #2563eb; color: white; border-radius: 8px;
        min-height: 45px; width: 100%; font-weight: bold;
    }
    .stButton > button:hover { background-color: #1d4ed8; color: white; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. Run the final notebook cell first."
        )
    return joblib.load(MODEL_PATH)


def calculate_descriptors(mol):
    """Return the same RDKit descriptor names and order used in the notebook."""
    values = {}
    for name, function in Descriptors.descList:
        try:
            value = function(mol)
            if value is None or not np.isfinite(value):
                value = np.nan
            values[name] = float(value)
        except Exception:
            # Keep failed descriptor values missing; the fitted pipeline imputes them.
            values[name] = np.nan
    return values


def calculate_basic_properties(mol):
    return {
        "Molecular Weight": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "H-Bond Donors": Descriptors.NumHDonors(mol),
        "H-Bond Acceptors": Descriptors.NumHAcceptors(mol),
    }


st.sidebar.title("💊 Drug Prediction")
st.sidebar.markdown("---")
st.sidebar.subheader("Project Information")
st.sidebar.write("Predicts the BBB penetration class from a molecular SMILES representation.")
st.sidebar.markdown("---")
st.sidebar.subheader("Final Model")
st.sidebar.write("Tuned Random Forest Classifier")
st.sidebar.markdown("---")
st.sidebar.subheader("Dataset")
st.sidebar.write("BBBP — cleaned dataset used in the executed notebook")
st.sidebar.info("Educational ML project; not a clinical decision tool.")

st.title("💊 Drug Prediction System")
st.subheader("Blood-Brain Barrier (BBB) Penetration Prediction")
st.write(
    "Enter a molecule's SMILES representation to calculate molecular descriptors "
    "and predict whether it is classified as BBB-penetrating."
)
st.markdown("---")

smiles = st.text_input("Enter SMILES Structure", placeholder="Example: CCO")
predict_button = st.button("🔍 Predict BBB Penetration")

if predict_button:
    if not smiles.strip():
        st.warning("Please enter a SMILES structure.")
    else:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            st.error("Invalid SMILES. Please check the molecular representation.")
        else:
            st.success("Valid SMILES structure.")
            st.markdown("---")
            st.subheader("📊 Molecular Properties")
            properties = calculate_basic_properties(mol)
            cols = st.columns(4)
            for col, (label, value) in zip(cols, properties.items()):
                col.metric(label, f"{value:.2f}" if isinstance(value, float) else value)

            st.markdown("---")
            st.subheader("🧬 Molecular Descriptors")
            descriptor_df = pd.DataFrame([calculate_descriptors(mol)])
            st.write(f"Generated descriptors: {descriptor_df.shape[1]}")
            with st.expander("View all molecular descriptors"):
                st.dataframe(descriptor_df.T.rename(columns={0: "Value"}), use_container_width=True)

            st.markdown("---")
            st.subheader("🤖 Prediction Result")
            try:
                model = load_model()
                expected_features = getattr(model, "feature_names_in_", None)
                if expected_features is None:
                    st.error(
                        "The saved model does not expose feature_names_in_. "
                        "Please export the fitted notebook Pipeline trained with a pandas DataFrame."
                    )
                else:
                    # Match the training feature names and exact order; absent descriptors stay NaN.
                    model_input = descriptor_df.reindex(columns=list(expected_features))
                    prediction = int(model.predict(model_input)[0])
                    labels = {0: "BBB Negative", 1: "BBB Positive"}
                    result = labels.get(prediction, str(prediction))
                    if prediction == 1:
                        st.success(f"Prediction: {result}")
                        st.write("The model predicts the molecule belongs to the BBB-penetrating class.")
                    else:
                        st.info(f"Prediction: {result}")
                        st.write("The model predicts the molecule belongs to the non-penetrating class.")

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(model_input)[0]
                        st.subheader("Model-estimated class probabilities")
                        for class_value, probability in zip(model.classes_, probabilities):
                            class_name = labels.get(int(class_value), str(class_value))
                            st.write(f"{class_name}: {probability * 100:.2f}%")
                            st.progress(float(np.clip(probability, 0.0, 1.0)))
                    st.caption(
                        "Probabilities are model estimates, not clinical certainty. "
                        "This system is for educational demonstration only."
                    )
            except FileNotFoundError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

st.markdown("---")
st.caption("BBBP Drug Discovery | Machine Learning Course Project")
