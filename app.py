"""Streamlit app: check one customer's churn risk and ask the retention assistant.

    streamlit run app.py
"""
import os

import streamlit as st
from dotenv import load_dotenv

from src.assistant import Assistant, GeminiClient
from src.data import PROJECT_ROOT
from src.predict import load_bundle, predict_churn, validate_customer
from src.tools import Dispatcher, PlaybookSearch
from src.train import MODEL_PATH

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_QUESTION = "What retention actions should I consider for this customer?"
NUMBER_DEFAULTS = {"SeniorCitizen": 0, "tenure": 12, "MonthlyCharges": 70.0, "TotalCharges": 840.0}


@st.cache_resource(show_spinner="Loading the models (first time only)...")
def load_real_components():
    """Load the saved churn model, the search models and, if there is a key, Gemini.

    The key is only read from the environment. It is never shown or logged.
    """
    client = GeminiClient() if os.getenv("GEMINI_API_KEY") else None
    return Dispatcher(load_bundle(), PlaybookSearch()), client


def get_components():
    # The tests put a ready-made dispatcher (and a fake client) into session_state
    # so they run without the real models and without a key.
    if "test_dispatcher" in st.session_state:
        return st.session_state["test_dispatcher"], st.session_state.get("test_client")
    return load_real_components()


def customer_form(bundle):
    """One input per model column, using the values the model was trained on."""
    customer = {}
    columns = st.columns(3)
    for i, name in enumerate(bundle["feature_columns"]):
        with columns[i % 3]:
            if name in bundle["categorical_values"]:
                customer[name] = st.selectbox(name, bundle["categorical_values"][name], key=f"field_{name}")
            else:
                low, high = bundle["numeric_ranges"][name]
                whole = float(low).is_integer() and float(high).is_integer()
                default = min(max(NUMBER_DEFAULTS.get(name, low), low), high)
                if whole:
                    customer[name] = st.number_input(name, int(low), int(high), int(default), step=1, key=f"field_{name}")
                else:
                    customer[name] = st.number_input(name, float(low), float(high), float(default), key=f"field_{name}")
    return customer


st.set_page_config(page_title="Churn risk assistant", layout="wide")
st.title("Customer churn risk assistant")
st.caption("For the retention team. The playbook documents are synthetic examples.")

if "test_dispatcher" not in st.session_state and not MODEL_PATH.exists():
    st.error("The churn model has not been trained yet. Run `python -m src.train` in the terminal, then reload this page.")
    st.stop()

dispatcher, client = get_components()
has_key = client is not None

with st.sidebar:
    st.header("Settings")
    use_llm = st.toggle(
        "Use the language model (Gemini)",
        value=has_key,
        disabled=not has_key,
        help="Needs GEMINI_API_KEY in the local .env file.",
    )
    if not has_key:
        st.info("No Gemini key found, so answers are quoted straight from the playbook.")

bundle = dispatcher.bundle
st.subheader("Customer")
customer = customer_form(bundle)
question = st.text_input("Question", DEFAULT_QUESTION)

if st.button("Check customer", type="primary"):
    problems = validate_customer(bundle, customer)
    if problems:
        st.error("The customer data has problems: " + "; ".join(problems))
        st.stop()

    risk = predict_churn(bundle, customer)
    st.subheader("Churn risk")
    st.metric("Risk level", risk["risk_level"].upper())
    st.write(f"Estimated churn probability: {risk['churn_probability']:.0%}")
    if risk["top_factors_raising_risk"]:
        st.write("Top reasons raising the risk:")
        for factor in risk["top_factors_raising_risk"]:
            st.write(f"- {factor}")

    with st.spinner("Asking the assistant..."):
        result = Assistant(dispatcher, client=client, use_llm=use_llm).ask(question, customer=customer)

    st.subheader("Assistant's answer")
    if result["mode"] == "fallback":
        st.warning(f"fallback: {result['fallback_reason']}")
    st.write(result["answer"])

    # A fallback answer already quotes its passages, so sources are listed only for model answers.
    if result["mode"] == "llm" and result["cited_documents"]:
        st.subheader("Sources")
        for document in result["cited_documents"]:
            with st.expander(document):
                st.write(result["sources"].get(document, "(passage not available)"))

    seconds = result["stage_seconds"]
    st.caption(
        f"mode: {result['mode']} | tokens: {result['tokens']['total']} | cost: ${result['cost_usd']:.2f} | "
        f"total time: {seconds['total']:.1f}s (language model {seconds['llm']:.1f}s)"
    )
