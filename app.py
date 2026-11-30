from datetime import datetime, timezone

import duckdb
import pandas as pd
import splink.comparison_library as cl
import streamlit as st
from splink import DuckDBAPI, Linker, SettingsCreator


def demo_catalogues():
    columns = [
        "unique_id", "test_name", "material", "unit",
        "method_version", "lower_limit", "upper_limit",
    ]
    legacy = pd.DataFrame(
        [
            ("L01", "Average Thickness", "Polymer", "mm", "v1", 1.8, 2.2),
            ("L02", "Spacer Width", "Polymer", "mm", "v1", 19.5, 20.5),
            ("L03", "Sample Mass", "Alloy", "g", "v1", 9.5, 10.5),
            ("L04", "Surface Gloss", "Polymer", "GU", "v1", 40.0, 50.0),
        ],
        columns=columns,
    )
    target = pd.DataFrame(
        [
            ("T01", "Average Thicknes", "Polymer", "mm", "v2", 1.9, 2.1),
            ("T02", "Spacer Width", "Polymer", "mm", "v1", 19.5, 20.5),
            ("T03", "Sample Mass", "Alloy", "mg", "v1", 9500, 10500),
            ("T04", "Spacer Length", "Polymer", "mm", "v1", 19.5, 20.5),
        ],
        columns=columns,
    )
    for catalogue in (legacy, target):
        catalogue["normalized_name"] = (
            catalogue["test_name"].str.casefold().str.split().str.join(" ")
        )
    return legacy, target


@st.cache_data
def build_review_queue():
    legacy, target = demo_catalogues()

    database = DuckDBAPI()
    left = database.register(legacy, dataset_display_name="legacy")
    right = database.register(target, dataset_display_name="target")

    # Fixed demonstration parameters. These have not been fitted to lab data.
    settings = SettingsCreator(
        link_type="link_only",
        probability_two_random_records_match=0.10,
        blocking_rules_to_generate_predictions=["1 = 1"],
        comparisons=[
            cl.JaroWinklerAtThresholds("normalized_name", [0.90, 0.75]).configure(
                m_probabilities=[0.46, 0.37, 0.15, 0.02],
                u_probabilities=[0.02, 0.08, 0.20, 0.70],
            ),
            cl.ExactMatch("material").configure(
                m_probabilities=[0.95, 0.05],
                u_probabilities=[0.50, 0.50],
            ),
        ],
    )

    predictions = (
        Linker([left, right], settings)
        .inference.predict(threshold_match_probability=0.0)
        .as_pandas_dataframe()
    )

    # Resolve catalogues by ID prefix regardless of Splink's pair ordering.
    left_is_legacy = predictions["unique_id_l"].str.startswith("L")
    pairs = pd.DataFrame(
        {
            "legacy_id": predictions["unique_id_l"].where(
                left_is_legacy, predictions["unique_id_r"]
            ),
            "target_id": predictions["unique_id_r"].where(
                left_is_legacy, predictions["unique_id_l"]
            ),
            "match_score": predictions["match_probability"],
        }
    )

    with duckdb.connect() as connection:
        connection.register("pairs", pairs)
        connection.register("legacy", legacy)
        connection.register("target", target)
        queue = connection.sql("""
            SELECT
                p.legacy_id, p.target_id, p.match_score,
                l.test_name AS legacy_test,
                t.test_name AS target_test,
                l.normalized_name = t.normalized_name AS exact_name_match,
                l.unit AS legacy_unit,
                t.unit AS target_unit,
                l.method_version AS legacy_method,
                t.method_version AS target_method,
                l.lower_limit AS legacy_lower,
                l.upper_limit AS legacy_upper,
                t.lower_limit AS target_lower,
                t.upper_limit AS target_upper,
                l.unit IS DISTINCT FROM t.unit AS unit_mismatch,
                l.method_version IS DISTINCT FROM t.method_version AS method_conflict,
                CASE WHEN l.unit = t.unit THEN
                    l.lower_limit IS DISTINCT FROM t.lower_limit OR
                    l.upper_limit IS DISTINCT FROM t.upper_limit
                ELSE NULL END AS limit_conflict
            FROM pairs p
            JOIN legacy l ON l.unique_id = p.legacy_id
            JOIN target t ON t.unique_id = p.target_id
            ORDER BY p.legacy_id, p.match_score DESC, p.target_id
        """).df()
    return legacy, target, queue


st.set_page_config(page_title="Lab Master Data Reconciliation", layout="wide")
st.title("Lab Master Data Reconciliation")
st.write("Review proposed mappings from a legacy test catalogue to a target LIMS.")
st.caption("Synthetic materials-testing data. Splink uses fixed demo parameters.")

legacy, target, queue = build_review_queue()

with st.expander("Source catalogues"):
    left_column, right_column = st.columns(2)
    left_column.subheader("Legacy catalogue")
    left_column.dataframe(legacy, hide_index=True)
    right_column.subheader("Target catalogue")
    right_column.dataframe(target, hide_index=True)

legacy_id = st.selectbox(
    "Legacy test",
    legacy["unique_id"],
    format_func=lambda value: legacy.set_index("unique_id").loc[value, "test_name"],
)
candidates = queue.loc[queue["legacy_id"] == legacy_id]
st.dataframe(candidates, hide_index=True)
st.caption("If units differ, the limits stay unchecked until an analyst reconciles the units.")

if "decisions" not in st.session_state:
    st.session_state.decisions = []

with st.form("review"):
    target_id = st.selectbox("Candidate mapping", candidates["target_id"])
    reviewer = st.text_input("Reviewer")
    decision = st.selectbox("Decision", ["Defer", "Reject", "Approve"])
    reason = st.text_area("Reason")
    submitted = st.form_submit_button("Record decision")

if submitted:
    if not reviewer.strip() or not reason.strip():
        st.error("Enter a reviewer name and a reason.")
    else:
        selected = candidates.loc[candidates["target_id"] == target_id].iloc[0]
        st.session_state.decisions.append(
            {
                "legacy_id": legacy_id,
                "target_id": target_id,
                "match_score": float(selected["match_score"]),
                "reviewer": reviewer.strip(),
                "decision": decision,
                "reason": reason.strip(),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        st.success("Decision recorded for this session.")

if st.session_state.decisions:
    audit = pd.DataFrame(st.session_state.decisions)
    st.subheader("Review history")
    st.dataframe(audit, hide_index=True)

    export = audit.copy()
    for field in ("reviewer", "reason"):
        export[field] = export[field].map(
            lambda value: "'" + value
            if value.lstrip().startswith(("=", "+", "-", "@"))
            else value
        )
    st.download_button(
        "Download review history",
        data=export.to_csv(index=False),
        file_name="review_audit.csv",
        mime="text/csv",
    )

st.caption("Matching engine: Splink, UK Ministry of Justice.")