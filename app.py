"""Streamlit app: an overview of all customers you can drill into, and a single-customer check.

    streamlit run app.py
"""
import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.assistant import Assistant, GeminiClient
from src.data import DATA_PATH, PROJECT_ROOT, load_raw
from src.overview import (
    ActionCache, Step, apply_path, available_options, band_counts, breadcrumb, build_frame, check_file,
    customer_table, describe_group, factor_counts, filter_unseen, group_stats, group_summary,
    normalize, overall_churn_rate, rate_sentence, still_here, tiles, training_ids,
)
from src.predict import load_bundle, predict_churn, validate_customer
from src.tools import Dispatcher, PlaybookSearch
from src.train import MODEL_PATH

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_QUESTION = "What retention actions should I consider for this customer?"
NUMBER_DEFAULTS = {"SeniorCitizen": 0, "tenure": 12, "MonthlyCharges": 70.0, "TotalCharges": 840.0}
ACTIONS_SHOWN = 3  # how many of the most common reasons get a recommended action
BAR_COLOR, LINE_COLOR = "#8fb8de", "#e6b17e"


# --- loading ----------------------------------------------------------------------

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


@st.cache_data(show_spinner=False)
def load_bundled_file():
    return load_raw() if DATA_PATH.exists() else None


def bundled_raw():
    if "test_data" in st.session_state:
        return st.session_state["test_data"]
    return load_bundled_file()


# --- small helpers ----------------------------------------------------------------

def python_values(row, columns):
    """One customer as plain Python values (numpy numbers cannot be sent as JSON)."""
    return {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in columns}


def clickable_bars(summary, show_rate, overall, key):
    """Horizontal bars, one per group. Returns the group the user clicked, or None.

    With show_rate the bars are churn rates with a dashed line at the overall rate;
    otherwise they are customer counts. The group size is written beside each bar.
    """
    data = summary.copy()
    if show_rate:
        data["value"] = data["churn_rate"]
        data["label"] = [f"{r:.1%}  (n={n:,})" for r, n in zip(data["churn_rate"], data["customers"])]
    else:
        data["value"] = data["customers"]
        data["label"] = [f"n={n:,}" for n in data["customers"]]
    order = data["group"].tolist()
    pick = alt.selection_point(name="pick", fields=["group"])
    x = alt.X("value:Q", title="Churn rate" if show_rate else "Customers",
              axis=alt.Axis(format="%" if show_rate else ",d"),
              scale=alt.Scale(domain=[0, max(float(data["value"].max()) * 1.4, 0.01)]))
    y = alt.Y("group:N", sort=order, title=None, scale=alt.Scale(paddingInner=0.3),
              axis=alt.Axis(labelOverlap=False, labelLimit=320, labelFontSize=13))
    bars = (alt.Chart(data).mark_bar(color=BAR_COLOR, cursor="pointer")
            .encode(y=y, x=x, opacity=alt.condition(pick, alt.value(1.0), alt.value(0.85)),
                    tooltip=["group", "customers", "label"])
            .add_params(pick))
    text = alt.Chart(data).mark_text(align="left", dx=5, color="#d8d8d8", fontSize=13).encode(y=y, x="value:Q", text="label:N")
    layers = [bars, text]
    if show_rate and overall is not None:
        rule = (alt.Chart(pd.DataFrame({"overall": [overall]}))
                .mark_rule(strokeDash=[6, 4], color=LINE_COLOR, strokeWidth=2).encode(x="overall:Q"))
        layers.append(rule)
    chart = alt.layer(*layers).properties(height=max(150, 62 * len(data)))
    event = st.altair_chart(chart, key=key, on_select="rerun", selection_mode="pick", width="stretch")
    chosen = event.selection.get("pick", []) if event is not None else []
    return chosen[0]["group"] if chosen else None


def go(path, at_why=False):
    """Move to another place in the drill-down and redraw."""
    st.session_state["path"] = path
    st.session_state["at_why"] = at_why
    st.session_state["generation"] += 1  # fresh chart keys, so an old click cannot fire again
    st.rerun()


def render_result(risk, result):
    """Risk level and reasons, then the assistant's answer with a visible fallback flag and its sources."""
    st.subheader("Churn risk")
    st.metric("Risk level", risk["risk_level"].upper())
    st.write(f"Estimated churn probability: {risk['churn_probability']:.0%}")
    if risk["top_factors_raising_risk"]:
        st.write("Top reasons raising the risk:")
        for factor in risk["top_factors_raising_risk"]:
            st.write(f"- {factor}")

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


# --- tab 2: one customer ----------------------------------------------------------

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


def check_one_customer(dispatcher, client, use_llm):
    bundle = dispatcher.bundle
    st.subheader("Customer")
    customer = customer_form(bundle)
    question = st.text_input("Question", DEFAULT_QUESTION, key="question")

    if st.button("Check customer", type="primary", key="check_customer"):
        problems = validate_customer(bundle, customer)
        if problems:
            st.error("The customer data has problems: " + "; ".join(problems))
            return
        risk = predict_churn(bundle, customer)
        with st.spinner("Asking the assistant..."):
            result = Assistant(dispatcher, client=client, use_llm=use_llm).ask(question, customer=customer)
        render_result(risk, result)


# --- tab 1: overview --------------------------------------------------------------

def load_dataset(bundle):
    """The data source section: bundled file or upload, checked, then scored by the saved model."""
    st.subheader("Data")
    uploaded = st.file_uploader("Upload a CSV with the 19 customer columns (optional)", type="csv", key="upload")
    bundled = bundled_raw()

    if uploaded is not None:
        raw, source = pd.read_csv(uploaded), f"uploaded file ({uploaded.name})"
    elif bundled is not None:
        raw, source = bundled, "the bundled Telco file"
    else:
        st.info("The bundled Telco file is not in this copy of the project. Upload a CSV to see the overview.")
        return None

    table = normalize(raw)
    is_upload = uploaded is not None
    problems = check_file(bundle, table) if is_upload else []
    if problems:
        st.error("This file cannot be used:\n\n" + "\n".join(f"- {p}" for p in problems))
        return None

    key = (source, len(table), int(pd.util.hash_pandas_object(table, index=False).sum()))
    if st.session_state.get("dataset_key") != key:   # new data: score once, start again from the top
        # Which customers the model trained on can only be told for the Telco customers.
        if "test_training_ids" in st.session_state:
            known_ids = st.session_state["test_training_ids"]
        else:
            known_ids = training_ids(bundled) if bundled is not None else None
        st.session_state["dataset"] = build_frame(table, bundle, known_ids, validate=is_upload)
        st.session_state["dataset_key"] = key
        st.session_state.update(path=[], at_why=False)
        st.session_state["generation"] += 1
    data = st.session_state["dataset"]

    note = "Churn = Yes counts as already left, Churn = No as still here." if data.has_churn else \
        "This file has no Churn column, so everyone counts as still here and churn rates are not shown."
    st.caption(f"Using {source}: {len(data.frame):,} customers. {note}")
    return data


def breadcrumb_bar(path, at_why):
    labels = breadcrumb(path)
    widths = []
    for i in range(len(labels)):
        widths += [4, 0.5] if i < len(labels) - 1 else [4]
    columns = st.columns(widths)
    for i, label in enumerate(labels):
        here = i == len(labels) - 1
        if columns[2 * i].button(label, key=f"crumb_{i}", disabled=here and not at_why, width="stretch"):
            go(path[:i])
        if not here:
            columns[2 * i + 1].markdown("**›**")
    if at_why:
        st.caption("You are looking at why these customers may leave and what to do.")


def look_at_buttons(summary, show_rate, step_for, key_prefix):
    """Buttons that do the same as clicking a bar. Handy with a keyboard."""
    st.caption("Or look at a group:")
    columns = st.columns(min(len(summary), 6))
    for i, row in enumerate(summary.itertuples()):
        if columns[i % len(columns)].button(f"{row.group} ({row.customers:,})", key=f"{key_prefix}_{i}"):
            return step_for(row.group)
    return None


def level_1(data, universe):
    gen = st.session_state["generation"]
    t = tiles(universe, data.threshold, data.has_churn)
    a, b, c, d = st.columns(4)
    a.metric("Total customers", f"{t['total']:,}")
    if data.has_churn:
        b.metric("Already left", f"{t['left']:,}", f"{t['churn_rate']:.1%} churn rate", delta_arrow="off", delta_color="off")
    else:
        b.metric("Already left", "not in file")
    c.metric("Still here", f"{t['still_here']:,}")
    share = f"{t['flagged_share']:.1%} of those still here" if t["flagged_share"] is not None else "no one still here"
    d.metric("Flagged at risk", f"{t['flagged']:,}", share, delta_arrow="off", delta_color="off")

    st.subheader("Churn by group" if data.has_churn else "Customers by group")
    options = available_options(universe)
    option = st.selectbox("Group by", options, key="group_by")
    summary = group_summary(universe, option, data.has_churn)
    overall = overall_churn_rate(universe) if data.has_churn else None
    if not data.has_churn:
        st.caption("Churn-rate charts are hidden because the file has no Churn column. Bars show customer counts.")
    clicked = clickable_bars(summary, data.has_churn, overall, key=f"bars_{gen}_{option}")
    if data.has_churn and len(summary):
        st.write(rate_sentence(summary, overall))
    pressed = look_at_buttons(summary, data.has_churn, lambda g: g, f"look_{gen}")
    chosen = clicked or pressed
    if chosen:
        go([Step("group", option, chosen)])

    st.subheader("Risk of customers who are still here")
    bands = band_counts(universe)
    bands["group"] = bands["group"].str.capitalize()
    st.caption("Low: below half the risk threshold. Medium: from half the threshold up to the threshold. High: at or above the threshold.")
    clicked_band = clickable_bars(bands, False, None, key=f"bands_{gen}")
    pressed_band = look_at_buttons(bands, False, lambda g: g, f"band_{gen}")
    chosen_band = clicked_band or pressed_band
    if chosen_band:
        go([Step("risk", "", chosen_band.lower())])


def level_2(data, universe, path, dispatcher):
    gen = st.session_state["generation"]
    selected = apply_path(universe, path)
    risk_group = path[0].kind == "risk"          # these customers are all still here
    show_rate = data.has_churn and not risk_group
    stats = group_stats(selected, universe, data.has_churn)

    a, b, c, d = st.columns(4)
    a.metric("Customers in this group", f"{stats['customers']:,}",
             f"{stats['share_of_all']:.1%} of all customers" if stats["share_of_all"] is not None else None,
             delta_arrow="off", delta_color="off")
    if show_rate and stats["churn_rate"] is not None:
        b.metric("Churn rate", f"{stats['churn_rate']:.1%}",
                 f"{stats['points_vs_overall']:+.1f} points vs overall {stats['overall_rate']:.1%}",
                 delta_arrow="off", delta_color="off")
    else:
        b.metric("Churn rate", "not applicable", "these customers are all still here" if risk_group else None,
                 delta_arrow="off", delta_color="off")
    c.metric("Average tenure", f"{stats['avg_tenure']:.1f} months" if stats["avg_tenure"] is not None else "n/a")
    d.metric("Average monthly bill", f"${stats['avg_monthly']:.2f}" if stats["avg_monthly"] is not None else "n/a")

    categorical = list(dispatcher.bundle["categorical_values"])
    st.write(describe_group(selected, universe, categorical))

    st.subheader("Split further by")
    used = [s.option for s in path if s.kind == "group"]
    options = available_options(universe, exclude=used)
    if not options or selected.empty:
        st.caption("There is nothing left to split by.")
    else:
        option = st.selectbox("Split further by", options, key="split_by", label_visibility="collapsed")
        summary = group_summary(selected, option, show_rate)
        overall = overall_churn_rate(universe) if show_rate else None
        clicked = clickable_bars(summary, show_rate, overall, key=f"split_{gen}_{option}")
        if show_rate and len(summary):
            st.write(rate_sentence(summary, overall))
        pressed = look_at_buttons(summary, show_rate, lambda g: g, f"sub_{gen}")
        chosen = clicked or pressed
        if chosen:
            go(path + [Step("group", option, chosen)], at_why=True)
    if st.button("No further split: show why and what to do", type="primary", key="no_split"):
        go(path, at_why=True)


def level_3(data, universe, path, dispatcher, client, use_llm):
    selected = apply_path(universe, path)
    here = still_here(selected)
    group_name = " > ".join(breadcrumb(path))
    st.write(f"**{len(selected):,} customers** in this group, **{len(here):,}** of them still here.")

    # WHY
    st.subheader("Why")
    counts = factor_counts(here)
    if counts.empty:
        st.write("No reasons to show: none of the customers still here has a risk-raising reason.")
    else:
        for row in counts.itertuples():
            st.write(f"- {row.factor}: {row.customers:,} of {row.group_size:,} ({row.share:.0%})")
    st.caption("These are patterns the model links to leaving, not proven causes.")

    # WHAT TO DO
    st.subheader("What to do")
    if counts.empty:
        st.write("No actions to suggest.")
    else:
        assistant = Assistant(dispatcher, client=client, use_llm=use_llm)
        cache = st.session_state["actions"]
        unseen_flag = bool(st.session_state.get("unseen"))
        gemini_failed = False   # once Gemini fails, do not wait for it again on the next reasons
        for number, row in enumerate(counts.head(ACTIONS_SHOWN).itertuples(), start=1):
            key = (group_name + ("|unseen" if unseen_flag else ""), row.factor, use_llm)
            st.markdown(f"**{number}. {row.factor}** (reaches {row.customers:,} customers)")
            if key not in cache:
                with st.spinner("Writing a recommended action..."):
                    cache.get_or_create(key, lambda: assistant.suggest_action(row.factor, group_name, try_llm=not gemini_failed))
            action = cache.get(key)
            reason = action["fallback_reason"] or ""
            if reason.startswith(("API busy", "API error")):
                gemini_failed = True
            if action["mode"] == "fallback":
                st.warning(f"fallback: {action['fallback_reason']}")
            elif action["mode"] == "no_guidance":
                st.info("No matching playbook guidance.")
            st.write(action["action"])
            if action["mode"] == "llm":
                for document in action["cited_documents"]:
                    with st.expander(f"Source: {document}"):
                        st.write(action["sources"].get(document, "(passage not available)"))
            if action["mode"] == "fallback" and client is not None and use_llm:
                if st.button("Try the language model again", key=f"retry_{number}_{st.session_state['generation']}"):
                    cache.discard(key)
                    st.rerun()

    # The customers
    st.subheader("Customers in this group")
    include_left = False
    if data.has_churn:
        include_left = st.checkbox("Include customers who already left", key="include_left")
    table = customer_table(selected, include_left)
    st.caption(f"{len(table):,} customers, riskiest first. Select a row to see what the system did for that customer.")
    event = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row",
                         key=f"table_{st.session_state['generation']}_{include_left}", width="stretch")
    st.download_button("Download as CSV", table.to_csv(index=False), file_name="customers.csv", mime="text/csv", key="download")

    rows = event.selection.rows if event is not None else []
    if rows:
        customer_id = table.loc[rows[0], "ID"]
        system_panel(data, customer_id, dispatcher, client, use_llm)


def system_panel(data, customer_id, dispatcher, client, use_llm):
    """What the system did for one customer: the risk score, the reasons, the assistant's answer and its steps."""
    bundle = dispatcher.bundle
    row = data.frame[data.frame["ID"] == customer_id].iloc[0]
    customer = python_values(row, bundle["feature_columns"])
    st.subheader(f"What the system did for customer {customer_id}")
    with st.expander("Customer details"):
        st.json(customer)
    risk = predict_churn(bundle, customer)
    cache = st.session_state["panel_cache"]
    key = (customer_id, use_llm)
    if key not in cache:
        with st.spinner("Asking the assistant..."):
            cache.get_or_create(key, lambda: Assistant(dispatcher, client=client, use_llm=use_llm).ask(DEFAULT_QUESTION, customer=customer))
    result = cache.get(key)
    render_result(risk, result)
    st.markdown("**Steps**")
    st.write(f"1. Scored the customer with the saved churn model: {risk['risk_level']} risk ({risk['churn_probability']:.0%}).")
    st.write(f"2. Tools the assistant used: {', '.join(result['tools_called']) or 'none'}. Model calls: {result['rounds']}.")
    st.write(f"3. Answer mode: {result['mode']}. Documents quoted or cited: {', '.join(result['cited_documents']) or 'none'}.")


def overview_tab(dispatcher, client, use_llm):
    bundle = dispatcher.bundle
    data = load_dataset(bundle)
    if data is None:
        return

    unseen = st.toggle("Only customers the model has not seen", key="unseen", disabled=not data.can_tell_seen)
    st.caption("The model learned from the training customers, so its flags on those are flattering; "
               "this keeps only customers it never saw."
               + ("" if data.can_tell_seen else " I cannot tell which customers it saw in this file, so the switch is off."))
    universe = filter_unseen(data.frame) if unseen and data.can_tell_seen else data.frame
    if universe.empty:
        st.warning("No customers to show with these settings.")
        return

    path, at_why = st.session_state["path"], st.session_state["at_why"]
    breadcrumb_bar(path, at_why)
    if not path:
        level_1(data, universe)
    elif not at_why:
        level_2(data, universe, path, dispatcher)
    else:
        level_3(data, universe, path, dispatcher, client, use_llm)


# --- page -------------------------------------------------------------------------

st.set_page_config(page_title="Churn risk assistant", layout="wide")
st.title("Customer churn risk assistant")
st.caption("For the retention team. The playbook documents are synthetic examples.")

if "test_dispatcher" not in st.session_state and not MODEL_PATH.exists():
    st.error("The churn model has not been trained yet. Run `python -m src.train` in the terminal, then reload this page.")
    st.stop()

for name, default in (("path", []), ("at_why", False), ("generation", 0)):
    st.session_state.setdefault(name, default)
st.session_state.setdefault("actions", ActionCache())
st.session_state.setdefault("panel_cache", ActionCache())

dispatcher, client = get_components()
has_key = client is not None

with st.sidebar:
    st.header("Settings")
    use_llm = st.toggle(
        "Use the language model (Gemini)",
        value=has_key,
        disabled=not has_key,
        key="use_llm",
        help="Needs GEMINI_API_KEY in the local .env file.",
    )
    if not has_key:
        st.info("No Gemini key found, so answers are quoted straight from the playbook.")

overview, single = st.tabs(["Overview", "Check one customer"])
with overview:
    overview_tab(dispatcher, client, use_llm)
with single:
    check_one_customer(dispatcher, client, use_llm)
