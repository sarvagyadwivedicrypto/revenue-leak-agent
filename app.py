"""The salesman's screen. Start with: streamlit run app.py"""

import altair as alt
import pandas as pd
import streamlit as st

from leak_agent.investigate import SHORT_CAUSES, money
from leak_agent.llm import LABELS, service
from leak_agent.pipeline import DATASETS, analyse_dataset, run
from leak_agent.store import Store

BLUE, GRAY = "#257de0", "#8a8a8a"
KIND_LABEL = {"stopped": "Stopped buying", "shrinking": "Buying less", "lost_group": "Dropped a product"}

st.set_page_config(page_title="Revenue Leak Agent", page_icon="💧", layout="wide")


@st.cache_resource
def get_store() -> Store:
    return Store()


@st.cache_data(show_spinner="Checking every shop...")
def get_analysis(name: str):
    return analyse_dataset(name)[0]


def history_chart(history: pd.DataFrame, currency: str) -> alt.Chart:
    """What the shop bought against what was expected, per four weeks."""
    long = history.rename(columns={"bought": "Bought", "expected": "Expected"}).melt(
        "period", var_name="Line", value_name="amount")
    x = alt.X("period:T", title=None, axis=alt.Axis(format="%b %Y", grid=False, labelOverlap=True))
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x,
        y=alt.Y("amount:Q", title=f"{currency} per 4 weeks", axis=alt.Axis(format="~s", tickCount=5)),
        color=alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Bought", "Expected"], range=[BLUE, GRAY])),
        strokeDash=alt.StrokeDash("Line:N", legend=None,
                                  scale=alt.Scale(domain=["Bought", "Expected"], range=[[1, 0], [5, 4]])),
    )
    hover = alt.selection_point(on="pointermove", nearest=True, fields=["period"], empty=False)
    rule = alt.Chart(history).mark_rule(color=GRAY).encode(
        x=x,
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("period:T", title="4 weeks from", format="%d %b %Y"),
                 alt.Tooltip("bought:Q", title="Bought", format=",.0f"),
                 alt.Tooltip("expected:Q", title="Expected", format=",.0f")],
    ).add_params(hover)
    return (lines + rule).properties(height=280)


def show_evidence(case: dict, currency: str) -> None:
    evidence = case["evidence"]
    if "group_changes" in evidence:
        table = pd.DataFrame(evidence["group_changes"]["groups"])
        for column in ("expected_per_month", "actual_per_month"):
            table[column] = table[column].map(lambda amount: money(amount, currency))
        table.columns = ["Product group", "Expected / month", "Actual / month", "Change %"]
        st.markdown("**By product group since the leak began**")
        st.dataframe(table, hide_index=True, width="stretch")
    if "overdue_bills" in evidence:
        for bill in evidence["overdue_bills"]["overdue_bills"]:
            st.markdown(f"**Overdue bill:** {money(bill['amount'], currency)}, due "
                        f"{bill['due_date']} ({bill['days_overdue']} days ago)")
    pattern = evidence.get("order_pattern", {})
    if "bill_size_change_pct" in pattern:
        st.markdown(f"**Bill size:** {pattern['bill_size_change_pct']:+d}% &nbsp;·&nbsp; "
                    f"**Number of bills:** {pattern['order_count_change_pct']:+d}%")
    nearby = evidence.get("nearby_shops", {})
    if nearby.get("city"):
        st.markdown(f"**{nearby['city']}:** {nearby['leaks_starting_within_45_days']} of "
                    f"{nearby['other_shops_in_city']} other shops began leaking around the same time")


def show_decision(case: dict, store: Store) -> None:
    key = f"case{case['id']}"
    if case["status"] != "pending":
        if case["status"] == "approved":
            st.success("Approved. Copy the message and send it yourself.", icon="✅")
            st.code(case["final_message"], language=None, wrap_lines=True)
        else:
            st.info("Rejected. No message for this shop.", icon="🚫")
        if case["note"]:
            st.caption(f"Note: {case['note']}")
        if st.button("Undo", key=f"{key}-undo"):
            store.decide(case["id"], "pending")
            st.rerun()
        return
    language = st.radio("Language", ["English", "Hinglish"], horizontal=True, key=f"{key}-lang")
    draft = case["message_en"] if language == "English" else case["message_hi"]
    text = st.text_area("Message (edit it if you like)", draft, height=200, key=f"{key}-{language}")
    note = st.text_input("Note for yourself (optional)", key=f"{key}-note")
    yes, no = st.columns(2)
    if yes.button("Approve", type="primary", key=f"{key}-yes", width="stretch",
                  disabled=not text.strip()):
        store.decide(case["id"], "approved", text, note or None)
        st.rerun()
    if no.button("Reject", key=f"{key}-no", width="stretch"):
        store.decide(case["id"], "rejected", note=note or None)
        st.rerun()
    st.caption("Approving only saves the message. This app never sends anything.")


store = get_store()
with st.sidebar:
    st.title("💧 Revenue Leak Agent")
    name = st.selectbox("Data", list(DATASETS), format_func=lambda n: DATASETS[n].label)
    source = DATASETS[name]
    use_ai = 0
    if ai := service():
        use_ai = st.slider(f"Leaks for {LABELS[ai]} to investigate", 0, 10, 0,
                           help="Uses your API key. The built-in rules handle the rest.")
    if st.button("Find leaks", type="primary", width="stretch"):
        with st.spinner("Investigating..."):
            result = run(name, store, use_ai)
        for warning in result.warnings:
            st.warning(warning)
        done = result.saved
        st.success(f"{len(result.cases)} leaks: {done['new']} new, {done['updated']} refreshed, "
                   f"{done['kept_decision']} already decided")
    if name == "simulated":
        st.caption("This data is simulated. It is not a real client.")
    else:
        st.caption("Real data: Chen, D. (2015), Online Retail, UCI, CC BY 4.0. Changed for this project.")

analysis = get_analysis(name)
cases = store.cases(name)
st.header("Shops that are buying less")
st.caption(f"{source.label} · data up to {analysis.grid.as_of:%d %b %Y}")

if not cases:
    st.info("Click **Find leaks** on the left to check every shop.")
    st.stop()

waiting = [c for c in cases if c["status"] == "pending"]
one, two, three = st.columns(3)
one.metric("Leaking shops", len(cases))
two.metric("Lost each month (estimate)", money(sum(c["monthly_loss"] for c in cases), source.currency))
three.metric("Waiting for you", len(waiting))

tab_cases, tab_watch = st.tabs(["Leaks", "Watch list"])
with tab_cases:
    left, right = st.columns(2)
    status = left.segmented_control("Show", ["Waiting", "Approved", "Rejected", "All"], default="Waiting")
    kinds = right.multiselect("Type of leak", list(KIND_LABEL), format_func=KIND_LABEL.get,
                              placeholder="All types")
    wanted = {"Waiting": "pending", "Approved": "approved", "Rejected": "rejected"}.get(status)
    shown = [c for c in cases
             if (wanted is None or c["status"] == wanted) and (not kinds or c["kind"] in kinds)]
    if not shown:
        st.info("Nothing here.")
    else:
        table = pd.DataFrame({
            "Shop": [c["party"] for c in shown],
            "Problem": [KIND_LABEL[c["kind"]] for c in shown],
            "Since": [c["started"] for c in shown],
            "Lost per month": [money(c["monthly_loss"], source.currency) for c in shown],
            "Likely reason": [SHORT_CAUSES[c["cause"]] for c in shown],
        })
        picked = st.dataframe(table, hide_index=True, width="stretch", height=250,
                              on_select="rerun", selection_mode="single-row").selection.rows
        row = picked[0] if picked and picked[0] < len(shown) else 0
        if not picked:
            st.caption("Tick a row to open that shop. Showing the biggest leak.")
        case = shown[row]
        st.subheader(case["party"])
        st.write(case["summary"])
        facts, action = st.columns([3, 2], gap="large")
        with facts:
            history = analysis.history(case["party"])
            st.altair_chart(history_chart(history, source.currency), width="stretch")
            with st.expander("Evidence", expanded=True):
                show_evidence(case, source.currency)
            with st.expander("Chart numbers"):
                st.dataframe(history.round({"bought": 0, "expected": 0}), hide_index=True, width="stretch")
        with action:
            st.markdown(f"**Ask the shop:** {case['question']}")
            st.caption(f"Confidence in the reason: {case['confidence']}. Written by: "
                       f"{LABELS.get(case['written_by'], 'built-in rules')}.")
            show_decision(case, store)
with tab_watch:
    st.write("These shops look slightly weak, but not enough to be sure. Most will be fine.")
    st.dataframe(pd.DataFrame([
        {"Shop": f.party, "Bill size change %": round(-100 * f.features["size_drop"]),
         "Number of bills change %": round(-100 * f.features["bills_drop"]),
         "Days since last bill": f.days_silent, "Usual gap (days)": f.usual_gap_days}
        for f in analysis.watchlist()
    ]), hide_index=True, width="stretch")
