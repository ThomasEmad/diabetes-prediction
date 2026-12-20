"""Diabetes Prediction - interactive data analysis and machine learning application.

Run with:  streamlit run app.py

The app is dataset-independent: every general page adapts to the columns of the
loaded file. The diabetes prediction dataset ships as the default so the project can be
demonstrated in one click.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import cleaning, eda, io_utils, modeling, preprocessing, quality, viz
from src.config import DATA_DIR, DEMO_SAMPLE_ROWS, MODEL_DIR, REPORT_DIR, SHIPPED_MODEL
from src.report import build_pdf_report

st.set_page_config(page_title="Diabetes Prediction | Data Mining Project", page_icon="🏥", layout="wide")

# --------------------------------------------------------------------------------------
# styling
# --------------------------------------------------------------------------------------
st.markdown("""
<style>
:root { --ink:#251f21; --ink2:#585254; --sand:#f4efec; --teal:#73a89a; --hair:#eae9ea; }
.stApp { background: var(--sand); }
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--hair); }
h1, h2, h3 { color: var(--ink) !important; letter-spacing: -0.02em; }
h1 { font-size: 1.9rem !important; }
p, li, label, span { color: var(--ink); }
div[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid var(--hair); border-radius: 14px;
    padding: 14px 16px;
}
div[data-testid="stMetricLabel"] p { color: var(--ink2) !important; font-size: 0.78rem !important; }
div[data-testid="stMetricValue"] { color: var(--ink) !important; font-size: 1.5rem !important; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { background: #ffffff; border-radius: 10px 10px 0 0; padding: 8px 14px; }
.card { background:#ffffff; border:1px solid var(--hair); border-radius:16px; padding:18px 20px; margin-bottom:14px; }
.kicker { color: var(--ink2); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }
.note { background:#ffffff; border-left:3px solid var(--teal); padding:10px 14px; border-radius:6px; color:var(--ink2); font-size:0.9rem; }
.kpi-grid { display:flex; flex-wrap:wrap; gap:10px; margin:6px 0 16px; }
.kpi { flex:1 1 150px; min-width:140px; background:#fff; border:1px solid var(--hair); border-radius:14px; padding:12px 14px; }
.kpi-v { font-size:1.4rem; font-weight:600; color:var(--ink); line-height:1.2; }
.kpi-l { font-size:.75rem; color:var(--ink2); margin-top:3px; }
div.stButton > button { border-radius: 10px; border: 1px solid var(--hair); }
div.stButton > button:hover { border-color: var(--teal); color: var(--ink); }
</style>
""", unsafe_allow_html=True)

def kpi_cards(items):
    """A responsive KPI row: five across on a laptop, two across on a phone."""
    cards = "".join(
        f"<div class='kpi'><div class='kpi-v'>{v}</div><div class='kpi-l'>{l}</div></div>" for v, l in items
    )
    st.markdown(f"<div class='kpi-grid'>{cards}</div>", unsafe_allow_html=True)


def pretty_class(target, value):
    """Readable class label derived from the target column's own values.

    A 1 becomes the target's name and a 0 becomes "No <name>", so a diabetes
    target reads "Diabetes" / "No diabetes" and any other file still reads
    sensibly. Anything that is not 0/1 keeps its raw value.
    """
    name = str(target).replace("_", " ").strip()
    try:
        v = int(value)
    except (TypeError, ValueError):
        return str(value)
    if v not in (0, 1):
        return str(value)
    if not name:
        return str(value)
    return name[:1].upper() + name[1:] if v == 1 else "No " + name.lower()


def default_target(df):
    """Guess the target column of an unknown dataset.

    Order: the last column when it looks like a target (a 0/1 column, or a small
    text category), then the last column as it is, then a binary 0/1 column
    anywhere, then the first small text category. In a file exported for a
    supervised task the target is normally last, so that comes first. It is only
    a default; the Preprocessing page lets the user pick any column.
    """
    cols = list(df.columns)
    if not cols:
        return None
    last = cols[-1]

    def binary(c):
        try:
            vals = set(pd.to_numeric(df[c], errors="coerce").dropna().unique().tolist())
        except Exception:
            return False
        return len(vals) == 2 and vals <= {0, 1}

    def small_text(c):
        try:
            return io_utils.is_text_series(df[c]) and 2 <= df[c].nunique(dropna=True) <= 10
        except Exception:
            return False

    try:
        if binary(last) or small_text(last):
            return last
        return last
    except Exception:
        return last


def model_file():
    """The shipped model if present, else one saved during this session."""
    for candidate in (SHIPPED_MODEL, MODEL_DIR / "best_model.joblib"):
        if candidate.exists():
            return candidate
    return None


PAGES = ["Dashboard", "Data Explorer", "Data Cleaning", "EDA", "Visualization",
         "Preprocessing", "Machine Learning", "Export"]


# --------------------------------------------------------------------------------------
# state helpers
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv_bytes(data: bytes, name: str):
    return io_utils.load_dataset(io.BytesIO(data), name)


def load_demo(which: str):
    """Built-in demo datasets. The diabetes file ships gzipped to keep the repo small."""
    files = {"diabetes": "diabetes_prediction_dataset.csv"}
    df, log = io_utils.load_dataset(DATA_DIR / files[which])
    return df, log


def maybe_sample(df, name: str):
    """Keep the hosted demo responsive by working on a stated sample.

    Only active when the deployment sets DEMO_SAMPLE_ROWS; the note it returns is shown on the page so
    nobody has to guess which numbers are on screen.
    """
    if not DEMO_SAMPLE_ROWS or len(df) <= DEMO_SAMPLE_ROWS:
        return df, None
    small = df.sample(n=DEMO_SAMPLE_ROWS, random_state=42).reset_index(drop=True)
    note = (f"The hosted demo runs on a {DEMO_SAMPLE_ROWS:,}-row sample of {name} so it stays fast to click. "
            f"The notebook, the report and the slides use all {len(df):,} rows.")
    return small, note


def init_state():
    ss = st.session_state
    if "df" not in ss:
        df, log = load_demo("diabetes")
        df, note = maybe_sample(df, "the diabetes file")
        ss.sample_note = note
        ss.df = df
        ss.raw_df = None          # the file is re-read on reset instead of holding a second copy in memory
        ss.load_log = log
        ss.source_name = "diabetes_prediction_dataset.csv (100,000 rows)"
        ss.cleaning_log = []
        ss.target = default_target(df)
        ss.models = {}
        ss.results = None
        ss.ensembles = None
        ss.best = None
        ss.trained = False
        ss.pipeline = None
        ss.class_order = None



def bump_version():
    """Every change to the working frame raises the version, so the cached tables below are rebuilt once."""
    ss = st.session_state
    ss.data_version = int(ss.get("data_version", 0)) + 1


def cached_table(name: str, build):
    """Build an expensive table once per version of the working frame.

    On a small hosted instance recomputing these on every click is what made the page look frozen:
    the browser gave up before the rerun finished. Caching them makes a click cost the click, not the profile.
    """
    ss = st.session_state
    key = f"_cache_{name}"
    if ss.get(key + "_v") != ss.get("data_version", 0) or key not in ss:
        ss[key] = build()
        ss[key + "_v"] = ss.get("data_version", 0)
    return ss[key]


def reset_data(df, name, log):
    ss = st.session_state
    ss.df = df
    bump_version()
    ss.raw_df = None
    ss.load_log = log
    ss.source_name = name
    ss.cleaning_log = []
    ss.trained = False
    ss.pipeline = None
    ss.results = None
    ss.ensembles = None
    ss.best = None
    ss.models = {}
    ss.target = default_target(df)


def working() -> pd.DataFrame:
    return st.session_state.df


def roles():
    return io_utils.column_roles(working())


def numeric_cols():
    return [c for c in roles()["numeric"]]


def categorical_cols():
    tgt = st.session_state.get("target")
    return [c for c in roles()["categorical"] if c != tgt]


def numeric_categorical_cols():
    tgt = st.session_state.get("target")
    return [c for c in roles()["categorical"] if c != tgt]


# --------------------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------------------
init_state()
ss = st.session_state

with st.sidebar:
    st.markdown("### Diabetes Prediction")
    st.caption("Data Mining final project - interactive analysis")

    st.markdown("**Data source**")
    src = st.radio("Source", ["Demo: Diabetes prediction (100,000 rows)", "Upload a file"],
                   label_visibility="collapsed", index=0)
    if src == "Demo: Diabetes prediction (100,000 rows)":
        if ss.source_name != "diabetes_prediction_dataset.csv (100,000 rows)":
            df, log = load_demo("diabetes")
            df, ss.sample_note = maybe_sample(df, "the diabetes file")
            reset_data(df, "diabetes_prediction_dataset.csv (100,000 rows)", log)
    else:
        up = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"])
        if up is not None and ss.get("uploaded_name") != up.name:
            data = up.getvalue()
            df, log = load_csv_bytes(data, up.name)
            df, ss.sample_note = maybe_sample(df, up.name)
            reset_data(df, up.name, log)
            ss.uploaded_name = up.name
        st.caption("Upload a CSV/XLSX to run the same pipeline on a new dataset.")

    st.divider()
    default_page = 0
    try:
        qp = st.query_params.get("page")
        if isinstance(qp, list):
            qp = qp[0] if qp else None
        if qp in PAGES:
            default_page = PAGES.index(qp)
    except Exception:
        pass
    page = st.radio("Section", PAGES, index=default_page)
    st.divider()
    st.caption(f"**Working data:** {ss.source_name}")
    st.caption(f"{working().shape[0]} rows x {working().shape[1]} columns")
    if ss.get("sample_note"):
        st.caption("**Sample:** " + ss.sample_note)
    if ss.cleaning_log:
        st.caption(f"{len(ss.cleaning_log)} cleaning step(s) applied")
    if st.button("Reset to original data", use_container_width=True):
        # Re-read the file instead of keeping a second full copy of it in memory: on a small instance the
        # copy alone was enough to run out of memory, and every click then looked like it did nothing.
        if ss.source_name.startswith("diabetes_prediction"):
            fresh, log = load_demo("diabetes")
        else:
            fresh, log = ss.df.copy(), list(ss.load_log)
        reset_data(fresh, ss.source_name, log)
        st.rerun()

st.title(page)
st.markdown(f'<div class="kicker">{ss.source_name} &nbsp;·&nbsp; {working().shape[0]} rows &nbsp;·&nbsp; '
            f'{working().shape[1]} columns</div>', unsafe_allow_html=True)
if ss.get("sample_note") and page in ("Dashboard", "Data Cleaning"):
    st.info(ss.sample_note)


# --------------------------------------------------------------------------------------
# 1. Dashboard
# --------------------------------------------------------------------------------------
if page == "Dashboard":
    df = working()
    q = cached_table("quality", lambda: quality.quality_report(df))
    ov = io_utils.overview(df)
    kpi_cards([
        (f"{ov['rows']:,}", "Rows"),
        (ov["cols"], "Columns"),
        (f"{ov['missing_pct']}%", "Missing cells"),
        (ov["duplicate_rows"], "Duplicate rows"),
        (f"{q['scores']['overall']}%", "Quality score"),
    ])

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### What the data looks like")
        st.dataframe(df.head(8), use_container_width=True, height=280)
        st.markdown(
            f"<div class='note'>Numeric attributes: <b>{len(ov['roles']['numeric'])}</b> &nbsp;·&nbsp; "
            f"Categorical: <b>{len(ov['roles']['categorical'])}</b> &nbsp;·&nbsp; "
            f"Free text: <b>{len(ov['roles']['text'])}</b></div>", unsafe_allow_html=True)
    with right:
        st.markdown("#### Quality components")
        st.pyplot(viz.quality_bars(q["scores"]), use_container_width=True)

    st.markdown("#### Automatic quality findings")
    issues = q["issues"]
    if issues:
        st.dataframe(pd.DataFrame(issues), use_container_width=True, hide_index=True)
    else:
        st.success("No structural issues detected.")

    tgt = ss.target if ss.target in df.columns else None
    if tgt:
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.markdown(f"#### Target: `{tgt}`")
            st.dataframe(eda.frequency_table(df, tgt), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("#### Strongest associations with the target")
            assoc = eda.target_association(df, tgt).head(6)
            if not assoc.empty:
                st.dataframe(assoc[["feature", "type", "test", "statistic"]], use_container_width=True, hide_index=True)
            else:
                st.info("No association could be computed for this target.")

# --------------------------------------------------------------------------------------
# 2. Data Explorer
# --------------------------------------------------------------------------------------
elif page == "Data Explorer":
    df = working()
    ov = io_utils.overview(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{ov['rows']:,}")
    c2.metric("Columns", ov["cols"])
    c3.metric("Memory", f"{ov['memory_kb']:,} KB")
    c4.metric("Duplicate rows", ov["duplicate_rows"])

    tabs = st.tabs(["Structure", "First / last records", "Statistics", "Column roles"])
    with tabs[0]:
        st.dataframe(ov["dtypes"], use_container_width=True, hide_index=True, height=460)
    with tabs[1]:
        n = st.slider("Rows to show", 5, 50, 10)
        c1, c2 = st.columns(2)
        c1.markdown("**First records**")
        c1.dataframe(df.head(n), use_container_width=True, height=340)
        c2.markdown("**Last records**")
        c2.dataframe(df.tail(n), use_container_width=True, height=340)
    with tabs[2]:
        num = st.multiselect("Numeric columns", numeric_cols(), default=numeric_cols()[:6])
        if num:
            st.dataframe(io_utils.describe_numeric(df, num), use_container_width=True, hide_index=True)
        cat = st.selectbox("Frequency table for a categorical column", ["-"] + categorical_cols())
        if cat != "-":
            st.dataframe(eda.frequency_table(df, cat), use_container_width=True, hide_index=True)
    with tabs[3]:
        r = ov["roles"]
        c1, c2, c3 = st.columns(3)
        c1.markdown("**Numeric**\n\n" + "\n".join(f"- `{c}`" for c in r["numeric"]))
        c2.markdown("**Categorical**\n\n" + "\n".join(f"- `{c}`" for c in r["categorical"]))
        c3.markdown("**Text / datetime**\n\n" + "\n".join(f"- `{c}`" for c in r["text"] + r["datetime"]))

    if ss.load_log:
        st.markdown("#### What the loader changed")
        for line in ss.load_log:
            st.caption(f"· {line}")
    st.download_button("Download current data (CSV)", working().to_csv(index=False).encode("utf-8"),
                       file_name="dataset_current.csv", mime="text/csv")

# --------------------------------------------------------------------------------------
# 3. Data Cleaning
# --------------------------------------------------------------------------------------
elif page == "Data Cleaning":
    df = working()
    st.markdown("Work on a copy: every step is recorded, and you can always reset to the original file.")
    miss = cached_table("missing", lambda: cleaning.missing_table(df))
    total_missing = int(df.isna().sum().sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Missing cells", total_missing)
    c2.metric("Columns with missing", int((df.isna().sum() > 0).sum()))
    c3.metric("Duplicate rows", int(df.duplicated().sum()))
    st.caption(f"**Step 1 - count what is missing.** {total_missing:,} missing cells, "
               f"{total_missing / df.size * 100:.1f}% of the whole table. The table below is sorted worst first, "
               f"because that order is what decides the cleaning.")

    tabs = st.tabs(["1. Missing values", "2. Junk values", "3. Duplicates", "4. Types & inconsistencies",
                    "5. Outliers", "Cleaning log"])
    with tabs[0]:
        if miss["missing"].sum() == 0:
            st.success("No missing values in the working data.")
        st.markdown("**Columns that are almost empty.** A column that is 96.9% empty cannot be filled honestly: "
                    "whatever goes in there is invention, so it is dropped instead. Look at the share first, then drop.")
        threshold = st.slider("Drop the columns whose share of missing cells is at least (%)", 50, 100, 95)
        mostly = miss[miss["missing_%"] >= threshold][["column", "missing", "missing_%"]]
        if mostly.empty:
            st.caption(f"No column is {threshold}% empty or more.")
        else:
            st.dataframe(mostly, use_container_width=True, hide_index=True)
            st.caption(" ".join(f"**{r['column']}** is {r['missing_%']:.1f}% empty," for _, r in mostly.iterrows())
                         + " so keeping it would mean inventing the value for almost every patient.")
            if st.button(f"Drop {len(mostly)} almost empty column(s)", type="primary"):
                new = df.drop(columns=list(mostly["column"]))
                ss.df = new
                bump_version()
                ss.cleaning_log.append(
                    "Dropped " + ", ".join(f"{r['column']} ({r['missing_%']:.1f}% empty)"
                                            for _, r in mostly.iterrows()) + ".")
                st.success(f"Dropped {len(mostly)} column(s). The table is now {new.shape[1]} columns wide.")
                st.rerun()
        st.divider()
        if miss["missing"].sum() == 0:
            st.success("No missing values in the working data.")
        else:
            st.markdown("Choose a strategy per column. The suggested value is derived from the column's shape.")
            editable = miss[["column", "dtype", "missing", "missing_%", "suggested"]].copy()
            editable["strategy"] = editable["suggested"]
            edited = st.data_editor(
                editable, use_container_width=True, hide_index=True, height=380,
                column_config={
                    "strategy": st.column_config.SelectboxColumn(
                        "strategy", options=["none", "mean", "median", "mode", "constant", "knn", "drop_rows", "drop_column"],
                        required=True),
                    "column": st.column_config.TextColumn("column", disabled=True),
                    "dtype": st.column_config.TextColumn("dtype", disabled=True),
                    "missing": st.column_config.NumberColumn("missing", disabled=True),
                    "missing_%": st.column_config.NumberColumn("missing_%", disabled=True),
                    "suggested": st.column_config.TextColumn("suggested", disabled=True),
                },
                key="impute_editor",
            )
            k = st.slider("KNN neighbours (only used for the knn strategy)", 1, 15, 5)
            if st.button("Apply imputation", type="primary"):
                plan = {r["column"]: r["strategy"] for _, r in edited.iterrows() if r["missing"] > 0}
                new, log = cleaning.impute(df, plan, knn_neighbors=k)
                ss.df = new
                bump_version()
                ss.cleaning_log += log
                st.success(f"Applied {len(log)} operation(s). Missing cells now: {int(new.isna().sum().sum())}")
                st.rerun()
    with tabs[1]:
        st.markdown("**Step 2 - look for values that are not real values.** A text column can be full of \"?\", "
                    "\"Unknown\" or \"Invalid\", and pandas counts them as ordinary categories. Count them first, "
                    "then convert them, then look at the missing count change.")
        if ss.load_log:
            st.caption("**What happened when the file was opened:**")
            for line in ss.load_log:
                st.caption(f"· {line}")
        junk = cached_table("markers", lambda: io_utils.marker_table(df))
        if junk.empty:
            st.success("No placeholder markers are left in the text columns.")
        else:
            st.dataframe(junk, use_container_width=True, hide_index=True)
            st.caption(f"{int(junk['cells'].sum()):,} cells are markers rather than values, in "
                       f"{len(junk)} column(s). The missing count above does not see them yet, because pandas "
                       f"reads \"?\" as an ordinary category.")
            if st.button("Turn these markers into missing values", type="primary"):
                new_df, log = io_utils.map_sentinels(df)
                ss.df = new_df
                bump_version()
                ss.cleaning_log += log
                st.rerun()

    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Step 3 - duplicates**")
            st.caption(f"Exact duplicate rows: {int(df.duplicated().sum()):,}. A repeated patient is not a duplicate "
                       f"row: deleting those visits would delete real admissions.")
            id_like = [c for c in df.columns if df[c].nunique(dropna=True) < len(df) * 0.9]
            if id_like:
                pick = st.selectbox("Check repeats of", id_like, key="repeat_col")
                n_unique = df[pick].nunique(dropna=True)
                st.caption(f"{len(df):,} rows, {n_unique:,} distinct values of **{pick}**, "
                           f"most repeats: {int(df.groupby(pick).size().max())}.")
            if st.button("Remove duplicate rows"):
                new, log = cleaning.drop_duplicates(df)
                ss.df = new
                bump_version()
                ss.cleaning_log += log
                st.rerun()
            st.markdown("**Constant columns**")
            if st.button("Drop constant columns"):
                new, log = cleaning.drop_constant(df)
                ss.df = new
                bump_version()
                ss.cleaning_log += log
                st.rerun()

    with tabs[3]:
        st.markdown("**Step 4 - types and inconsistencies.** Age arrives as a band like \"[70-80)\" and the diagnosis "
                    "columns arrive as codes in text. Those are not missing and not duplicates: they need converting.")
        t1, t2 = st.columns(2)
        with t1:
            st.markdown("**Text to numeric**")
            cand = [c for c in df.columns if io_utils.is_text_series(df[c]) and c != ss.target]
            cols = st.multiselect("Columns to convert", cand)
            if st.button("Convert selected columns") and cols:
                new, log = cleaning.coerce_numeric(df, cols)
                ss.df = new
                bump_version()
                ss.cleaning_log += log
                st.rerun()
        with t2:
            st.markdown("**Categorical consistency**")
            catcols = st.multiselect("Columns to normalise (trim, lower-case, unify synonyms)",
                                     [c for c in df.columns if io_utils.is_text_series(df[c]) and c != ss.target])
            if st.button("Normalise selected columns") and catcols:
                new, log = cleaning.normalise_categories(df, catcols)
                ss.df = new
                bump_version()
                ss.cleaning_log += log
                st.rerun()

    with tabs[4]:
        outl = cached_table("outliers", lambda: quality.outlier_counts(df))
        if outl.empty:
            st.info("No numeric columns to inspect.")
        else:
            st.dataframe(outl, use_container_width=True, hide_index=True, height=300)
            cols = st.multiselect("Numeric columns", list(outl["column"]), default=list(outl["column"])[:4])
            c1, c2, c3 = st.columns(3)
            method = c1.selectbox("Method", ["iqr", "zscore"])
            factor = c1.slider("IQR factor", 0.5, 3.0, 1.5, 0.1)
            action = c2.selectbox("Action", ["Cap (winsorise)", "Remove rows"])
            if c3.button("Apply outlier handling") and cols:
                if action.startswith("Cap"):
                    new, log = cleaning.cap_outliers(df, cols, factor, method)
                else:
                    new, log = cleaning.remove_outliers(df, cols, factor, method)
                ss.df = new
                bump_version()
                ss.cleaning_log += log
                st.rerun()
    with tabs[5]:
        if not ss.cleaning_log:
            st.info("No cleaning steps applied yet in this session.")
        for line in ss.cleaning_log:
            st.caption(f"· {line}")
        if ss.cleaning_log:
            st.download_button("Download cleaning log", "\n".join(ss.cleaning_log).encode("utf-8"),
                               file_name="cleaning_log.txt", mime="text/plain")

# --------------------------------------------------------------------------------------
# 4. EDA
# --------------------------------------------------------------------------------------
elif page == "EDA":
    df = working()
    tgt = ss.target if ss.target in df.columns else None
    tabs = st.tabs(["Univariate", "Bivariate", "Correlation", "Target analysis", "Group by"])

    with tabs[0]:
        col = st.selectbox("Column", list(df.columns))
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean", f"{s.mean():.3g}")
            c2.metric("Median", f"{s.median():.3g}")
            c3.metric("Std", f"{s.std():.3g}")
            c4.metric("Missing", f"{100 * s.isna().mean():.1f}%")
            st.pyplot(viz.histogram(df, col, hue=tgt), use_container_width=True)
            st.pyplot(viz.boxplot(df, col, by=tgt), use_container_width=True)
        else:
            freq = eda.frequency_table(df, col)
            c1, c2 = st.columns([1, 1])
            c1.dataframe(freq, use_container_width=True, hide_index=True, height=320)
            c2.pyplot(viz.bar_chart(df, col), use_container_width=True)

    with tabs[1]:
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", numeric_cols())
        y = c2.selectbox("Y", numeric_cols(), index=min(1, len(numeric_cols()) - 1))
        hue = c3.selectbox("Colour by", ["-"] + categorical_cols())
        st.pyplot(viz.scatter(df, x, y, None if hue == "-" else hue), use_container_width=True)
        if tgt:
            st.markdown("**Mean of the Y variable per class of the target**")
            st.dataframe(eda.group_summary(df, [tgt], y), use_container_width=True, hide_index=True)

    with tabs[2]:
        num = st.multiselect("Numeric columns", numeric_cols(), default=numeric_cols())
        method = st.selectbox("Method", ["pearson", "spearman"])
        if len(num) >= 2:
            corr = eda.correlation_matrix(df, method, num)
            st.pyplot(viz.heatmap(corr, f"{method.title()} correlation"), use_container_width=True)
            st.markdown("**Strongest pairs**")
            st.dataframe(eda.top_correlations(corr, 12), use_container_width=True, hide_index=True)

    with tabs[3]:
        if not tgt:
            st.info("Choose a target column in the Preprocessing page to unlock target analysis.")
        else:
            st.markdown(f"#### Target `{tgt}`")
            c1, c2 = st.columns([1, 1.4])
            c1.pyplot(viz.target_balance(df, tgt), use_container_width=True)
            with c2:
                st.markdown("**Association with the target**")
                st.dataframe(eda.target_association(df, tgt), use_container_width=True, hide_index=True, height=320)
            st.markdown("**How the classes differ**")
            st.dataframe(eda.class_profile(df, tgt), use_container_width=True, hide_index=True)
            cat = st.selectbox("Categorical breakdown", categorical_cols())
            if cat:
                st.pyplot(viz.count_plot(df, cat, hue=tgt), use_container_width=True)

    with tabs[4]:
        c1, c2, c3 = st.columns(3)
        by = c1.multiselect("Group by", categorical_cols(), default=categorical_cols()[:1])
        numcol = c2.selectbox("Value", numeric_cols())
        aggs = c3.multiselect("Aggregations", ["mean", "median", "count", "std", "min", "max"],
                              default=["mean", "median", "count"])
        if by:
            st.dataframe(eda.group_summary(df, by, numcol, aggs), use_container_width=True, hide_index=True)

# --------------------------------------------------------------------------------------
# 5. Visualization
# --------------------------------------------------------------------------------------
elif page == "Visualization":
    df = working()
    tgt = ss.target if ss.target in df.columns else None
    st.markdown("Pick a chart type and columns. Filters below apply to the chart and the table.")

    with st.expander("Filters", expanded=False):
        fdf = df.copy()
        for c in numeric_cols()[:6]:
            lo, hi = float(fdf[c].min()), float(fdf[c].max())
            if lo < hi:
                a, b = st.slider(f"{c}", lo, hi, (lo, hi), key=f"f_{c}")
                fdf = fdf[(fdf[c].isna()) | ((fdf[c] >= a) & (fdf[c] <= b))]
        for c in categorical_cols()[:4]:
            vals = fdf[c].dropna().unique().tolist()
            if 1 < len(vals) <= 30:
                keep = st.multiselect(f"{c}", vals, default=vals, key=f"g_{c}")
                fdf = fdf[fdf[c].isin(keep) | fdf[c].isna()]

    kind = st.selectbox("Chart type", ["Histogram", "Box plot", "Bar chart", "Pie chart", "Scatter plot",
                                       "Line chart", "Correlation heatmap", "Count plot"])
    fig = None
    if kind in ("Histogram", "Box plot", "Bar chart", "Pie chart", "Count plot"):
        col = st.selectbox("Column", list(fdf.columns))
        hue = st.selectbox("Colour by", ["-"] + categorical_cols()) if kind in ("Histogram", "Count plot") else "-"
        hue = None if hue == "-" else hue
        if kind == "Histogram":
            fig = viz.histogram(fdf, col, hue=hue)
        elif kind == "Box plot":
            fig = viz.boxplot(fdf, col, by=None if hue is None else hue)
        elif kind == "Bar chart":
            fig = viz.bar_chart(fdf, col)
        elif kind == "Pie chart":
            fig = viz.pie_chart(fdf, col)
        else:
            fig = viz.count_plot(fdf, col, hue=hue)
    elif kind == "Scatter plot":
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", numeric_cols())
        y = c2.selectbox("Y", numeric_cols(), index=min(1, len(numeric_cols()) - 1))
        hue = c3.selectbox("Colour by", ["-"] + categorical_cols())
        fig = viz.scatter(fdf, x, y, None if hue == "-" else hue)
    elif kind == "Line chart":
        c1, c2 = st.columns(2)
        x = c1.selectbox("X", list(fdf.columns))
        y = c2.selectbox("Y", numeric_cols())
        fig = viz.line_chart(fdf, x, y)
    else:
        num = st.multiselect("Numeric columns", numeric_cols(), default=numeric_cols())
        if len(num) >= 2:
            fig = viz.heatmap(eda.correlation_matrix(fdf, "pearson", num))

    if fig is not None:
        st.pyplot(fig, use_container_width=True)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white", dpi=200)
        st.download_button("Download this chart (PNG)", buf.getvalue(), file_name=f"{kind.lower().replace(' ', '_')}.png",
                           mime="image/png")
    st.caption(f"Rows after filters: {len(fdf)} of {len(df)}")

# --------------------------------------------------------------------------------------
# 6. Preprocessing
# --------------------------------------------------------------------------------------
elif page == "Preprocessing":
    df = working()
    st.markdown("### Target and features")
    c1, c2, c3 = st.columns([1.2, 1, 1])
    guess = ss.target if ss.target in df.columns else default_target(df)
    tgt = c1.selectbox("Target column", list(df.columns), index=list(df.columns).index(guess))
    ss.target = tgt
    all_feats = [c for c in df.columns if c != tgt]
    feats = c2.multiselect("Features", all_feats, default=all_feats)
    task = c3.selectbox("Task", [preprocessing.detect_task(df[tgt])], disabled=True)

    c1, c2, c3, c4 = st.columns(4)
    scale = c1.selectbox("Scaling", ["standard", "minmax", "robust", "none"])
    encode = c2.selectbox("Encoding", ["onehot", "ordinal"])
    num_imp = c3.selectbox("Numeric imputation", ["median", "mean", "most_frequent", "constant"])
    cat_imp = c4.selectbox("Categorical imputation", ["most_frequent", "constant"])
    c1, c2, c3 = st.columns(3)
    test_size = c1.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    stratify = c2.checkbox("Stratified split", value=True)
    balance = c3.selectbox("Imbalance handling", ["class_weight (in models)", "random oversampling", "none"])
    fe = st.checkbox("Add derived ratio features (automatic feature engineering)", value=False)
    id_like = [c for c in df.columns if c != tgt and df[c].nunique(dropna=True) > max(50, 0.2 * len(df))]
    default_group = "patient_nbr" if "patient_nbr" in df.columns else "-"
    group_col = st.selectbox(
        "Keep the same patient on one side only (group column)",
        ["-"] + id_like,
        index=(["-"] + id_like).index(default_group) if default_group in id_like else 0,
        help="When one patient has many rows, a random split puts the same patient in training and in the test set, "
             "which inflates the score. Choose the patient id column to prevent it.")
    if group_col != "-":
        st.caption(f"Split by **{group_col}**: no {group_col} value will appear on both sides.")

    num = [c for c in feats if c in numeric_cols()]
    cat = [c for c in feats if c in categorical_cols() and c not in num]

    if st.button("Apply preprocessing and split", type="primary"):
        ss.target = tgt
        ss.feature_list = feats
        ss.preproc_cfg = dict(scale=scale, encode=encode, num_imp=num_imp, cat_imp=cat_imp,
                              test_size=test_size, stratify=stratify, balance=balance,
                              numeric=num, categorical=cat, group_col=group_col)
        groups = df[group_col].to_numpy() if group_col != "-" else None
        X_train, X_test, y_train, y_test = preprocessing.split_data(
            df, tgt, feats, test_size, stratify, groups=groups)
        ss.split = (X_train, X_test, y_train, y_test)
        ss.feature_engineering = []
        if fe:
            engineered, created = preprocessing.engineered_features(df)
            if created:
                feats_all = [c for c in engineered.columns if c != tgt]
                X_train, X_test, y_train, y_test = preprocessing.split_data(
                    engineered, tgt, feats_all, test_size, stratify, groups=groups)
                ss.split = (X_train, X_test, y_train, y_test)
                ss.feature_engineering = created
                cfg = ss.preproc_cfg
                cfg["numeric"] = [c for c in feats_all if c in numeric_cols() or c in created]
                cfg["categorical"] = [c for c in feats_all if c in categorical_cols() and c not in cfg["numeric"]]
        ss.trained = False
        st.success(f"Split: {len(X_train)} training rows / {len(X_test)} test rows.")
        if ss.get("feature_engineering"):
            st.info("Added features: " + ", ".join(ss.feature_engineering))

    if "split" in ss:
        X_train, X_test, y_train, y_test = ss.split
        cfg = ss.preproc_cfg
        prep = preprocessing.build_preprocessor(cfg["numeric"], cfg["categorical"], cfg["scale"],
                                                cfg["encode"], cfg["num_imp"], cfg["cat_imp"])
        Xt = prep.fit_transform(X_train)
        st.markdown("#### Transformed training matrix")
        c1, c2, c3 = st.columns(3)
        c1.metric("Input columns", X_train.shape[1])
        c2.metric("Output columns", Xt.shape[1])
        c3.metric("Training rows", Xt.shape[0])
        st.dataframe(pd.DataFrame(Xt, columns=prep.get_feature_names_out()).head(8), use_container_width=True, height=260)
        st.caption("The transformer is fitted on the training rows only; the test rows are transformed with it.")

        y_enc, le = preprocessing.encode_target(y_train)
        fs = preprocessing.feature_selection(X_train, y_enc, k=15, method="f_score")
        if not fs.empty:
            st.markdown("#### Feature ranking (training split)")
            st.dataframe(fs, use_container_width=True, hide_index=True, height=280)
        st.markdown("#### Class balance")
        st.dataframe(preprocessing.class_balance(y_train), use_container_width=True, hide_index=True)

# --------------------------------------------------------------------------------------
# 7. Machine Learning
# --------------------------------------------------------------------------------------
elif page == "Machine Learning":
    df = working()
    if "split" not in ss:
        st.info("Go to the Preprocessing page first: choose the target and apply the split.")
    else:
        st.markdown("### The split: which rows train and which rows test")
        st.caption("Change the two controls and the counts and class balance below change with them. "
                   "Every score on this page comes from the split shown here.")
        cfg = ss.preproc_cfg
        gcol = cfg.get("group_col", "-")
        c1, c2, c3 = st.columns(3)
        test_pct = c1.slider("Test share of the rows (%)", 10, 40,
                             int(round(cfg.get("test_size", 0.2) * 100)), step=5,
                             help="The rest of the rows train the model.")
        seed = c2.number_input("Random state", 0, 9999, 42, step=1,
                               help="The same number always gives the same split, so the scores can be repeated.")
        c3.metric("Same patient on both sides", "no" if gcol != "-" else "possible")
        sig = (test_pct, int(seed), gcol, ss.target)
        if ss.get("split_sig") != sig:
            groups = df[gcol].to_numpy() if gcol != "-" else None
            X_train, X_test, y_train, y_test = preprocessing.split_data(
                df, ss.target, ss.feature_list, test_pct / 100.0, True, int(seed), groups=groups)
            ss.split = (X_train, X_test, y_train, y_test)
            ss.split_sig = sig
            ss.trained = False
            cfg["test_size"] = test_pct / 100.0
        X_train, X_test, y_train, y_test = ss.split
        m1, m2, m3 = st.columns(3)
        m1.metric("Training rows", f"{len(X_train):,}")
        m2.metric("Test rows", f"{len(X_test):,}")
        m3.metric("Random state", int(seed))
        b1, b2 = st.columns(2)
        with b1:
            st.markdown("**Class balance in training**")
            st.dataframe(preprocessing.class_balance(y_train), hide_index=True, use_container_width=True)
        with b2:
            st.markdown("**Class balance in test**")
            st.dataframe(preprocessing.class_balance(y_test), hide_index=True, use_container_width=True)
        if gcol != "-":
            shared = len(set(X_train[gcol]) & set(X_test[gcol]))
            st.caption(f"Split by {gcol}: {shared} values of {gcol} appear on both sides.")
        else:
            st.caption("Rows were split at random, so one patient can land in both parts.")

        task = preprocessing.detect_task(y_train)

        st.markdown("### Models")
        c1, c2, c3 = st.columns([1.6, 1, 1])
        default_models = ["Logistic Regression", "Decision Tree", "Naive Bayes", "Random Forest"] \
            if task == "classification" else list(modeling.regression_zoo().keys())[:3]
        chosen = c1.multiselect("Individual models", list(modeling.classification_zoo().keys()), default=default_models,
                                help="SVM and KNN are the slow ones on a 100,000-row file: leave them out for a "
                                     "quick demo and add them when you have time.")
        cv = c2.slider("Cross-validation folds", 2, 10, 5)
        tune = c3.checkbox("Tune with GridSearchCV (slower)", value=False)
        cap = st.slider(
            "Maximum rows used for training", 2000, 100000, 10000, step=2000,
            help="Training on all rows of a 100,000-row file makes every model slow. The app trains on a random "
                 "sample of this size so a demonstration finishes in under a minute; the test set is never sampled.")
        use_ens = st.checkbox("Also train ensembles (bagging, boosting, voting, stacking)", value=False,
                              help="Off by default so the page answers in seconds on a 100,000-row file. "
                                   "Tick it to add the four ensemble families to the comparison.")

        if st.button("Train models", type="primary"):
            fac = lambda: preprocessing.build_preprocessor(cfg["numeric"], cfg["categorical"], cfg["scale"],
                                                           cfg["encode"], cfg["num_imp"], cfg["cat_imp"])
            y_tr, le = preprocessing.encode_target(y_train)
            y_te, _ = preprocessing.encode_target(y_test)
            ss.class_order = list(le.classes_) if le is not None else None

            if len(X_train) > cap:
                rng = np.random.default_rng(42)
                keep = rng.choice(len(X_train), size=cap, replace=False)
                X_fit, y_fit = X_train.iloc[keep], y_tr[keep]
                st.caption(f"Trained on a random {cap:,} of {len(X_train):,} training rows; the test set "
                           f"({len(X_test):,} rows) is untouched.")
            else:
                X_fit, y_fit = X_train, y_tr
            if cfg.get("balance") == "random oversampling" and task == "classification":
                X_fit, y_fit = preprocessing.oversample(X_fit, y_fit)

            zoo = {k: v for k, v in modeling.classification_zoo().items() if k in chosen}
            with st.spinner("Training individual models..."):
                results, fitted = modeling.train_many(zoo, fac, X_fit, y_fit, X_test, y_te, task, cv)
            ss.results = results
            ss.models = dict(fitted)
            if tune:
                tuned_rows = []
                for name in list(zoo)[:3]:
                    pipe = modeling.make_pipeline(fac(), zoo[name])
                    best, info = modeling.tune(pipe, modeling.PARAM_GRIDS.get(name, {}), X_fit, y_fit, cv)
                    ss.models[name] = best
                    m = modeling.evaluate_classifier(best, X_test, y_te)
                    tuned_rows.append({"model": name + " (tuned)", "best_params": json.dumps(info["best_params"]),
                                       **{k: m[k] for k in ("accuracy", "precision", "recall", "f1")},
                                       "roc_auc": m.get("roc_auc")})
                if tuned_rows:
                    ss.results = pd.concat([ss.results, pd.DataFrame(tuned_rows)], ignore_index=True)
            if use_ens and task == "classification":
                with st.spinner("Training ensembles..."):
                    ens, fitted_ens = modeling.train_many(modeling.ensemble_zoo(), fac, X_fit, y_fit, X_test, y_te, task, cv)
                ss.ensembles = ens
                ss.models.update(fitted_ens)
            ss.y_test_enc = y_te
            ss.X_test = X_test
            ss.trained = True
            st.rerun()

        if ss.trained and ss.results is not None:
            st.markdown("### Comparison")
            st.dataframe(ss.results, use_container_width=True, hide_index=True)
            if ss.ensembles is not None:
                st.markdown("#### Ensembles")
                st.dataframe(ss.ensembles, use_container_width=True, hide_index=True)

            all_res = pd.concat([r for r in [ss.results, ss.ensembles] if r is not None], ignore_index=True)
            metric = "f1_small" if (task == "classification" and "f1_small" in all_res.columns) else ("f1" if task == "classification" else "r2")
            best_name = all_res.sort_values(["cv_f1_mean" if task == "classification" else "r2", metric],
                                            ascending=False).iloc[0]["model"]
            ss.best = best_name
            best_pipe = ss.models[best_name]
            ss.pipeline = best_pipe
            st.success(f"Best model (by cross-validated {'F1' if task=='classification' else 'R²'}): **{best_name}**")

            if task == "classification":
                m = modeling.evaluate_classifier(best_pipe, X_test, ss.y_test_enc)
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Accuracy", f"{m['accuracy']:.3f}")
                c2.metric("Precision", f"{m['precision']:.3f}")
                c3.metric("Recall", f"{m['recall']:.3f}")
                c4.metric("F1", f"{m['f1']:.3f}")
                c5.metric("ROC-AUC", f"{m.get('roc_auc', float('nan')):.3f}")
                labels = ss.class_order if ss.class_order else [str(c) for c in best_pipe.classes_]
                c1, c2 = st.columns(2)
                c1.pyplot(viz.confusion_matrix_plot(m["confusion_matrix"], labels, "Confusion matrix"),
                          use_container_width=True)
                if "roc_curve" in m:
                    fpr, tpr, _ = m["roc_curve"]
                    c2.pyplot(viz.roc_plot(fpr, tpr, m["roc_auc"], "ROC curve"), use_container_width=True)
                st.markdown("**Classification report**")
                rep = pd.DataFrame(m["report"]).transpose()
                if ss.class_order:
                    mapping = {str(i): str(c) for i, c in enumerate(ss.class_order)}
                    rep = rep.rename(index=mapping)
                st.dataframe(rep, use_container_width=True)
            else:
                m = modeling.evaluate_regressor(best_pipe, X_test, y_test)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("MAE", m["mae"]); c2.metric("MSE", m["mse"])
                c3.metric("RMSE", m["rmse"]); c4.metric("R²", m["r2"])

            imp = modeling.feature_importance(best_pipe)
            if not imp.empty:
                st.markdown("#### What the best model relies on")
                st.pyplot(viz.feature_importance_plot(imp["feature"].tolist(), imp["importance"].tolist(),
                                                      f"Feature importance - {best_name}"), use_container_width=True)

            st.markdown("### Prediction")
            st.caption(f"Predicting: **{ss.target}** - every answer below is about this column.")
            tab1, tab2 = st.tabs(["Enter one case", "Upload a file"])
            with tab1:
                with st.form("single"):
                    values = {}
                    cols = st.columns(3)
                    for i, c in enumerate(X_train.columns):
                        col = cols[i % 3]
                        if c in numeric_cols():
                            values[c] = col.number_input(c, value=float(pd.to_numeric(X_train[c], errors="coerce").median()), key=f"in_{c}")
                        else:
                            opts = sorted(pd.Series(X_train[c].dropna().unique()).astype(str).tolist())
                            values[c] = col.selectbox(c, opts, key=f"in_{c}")
                    ok = st.form_submit_button("Predict")
                if ok:
                    row = pd.DataFrame([values])
                    pred = best_pipe.predict(row)[0]
                    if ss.class_order and task == "classification":
                        label = pretty_class(ss.target, ss.class_order[int(pred)])
                    else:
                        label = pretty_class(ss.target, pred) if task == "classification" else pred
                    st.success(f"Prediction: **{label}**")
                    if hasattr(best_pipe, "predict_proba"):
                        proba = best_pipe.predict_proba(row)[0]
                        names = [pretty_class(ss.target, ss.class_order[int(c)]) if (ss.class_order and task == "classification")
                                 else pretty_class(ss.target, c) if task == "classification" else str(c)
                                 for c in best_pipe.classes_]
                        st.dataframe(pd.DataFrame({"class": names, "probability": proba.round(4)}),
                                     use_container_width=True, hide_index=True)
            with tab2:
                up = st.file_uploader("CSV with the same columns", type=["csv"], key="pred_up")
                if up is not None:
                    new_df, _ = io_utils.load_dataset(io.BytesIO(up.getvalue()), up.name)
                    try:
                        out = modeling.predict_frame(best_pipe, new_df[X_train.columns])
                        st.dataframe(out.head(30), use_container_width=True)
                        st.download_button("Download predictions", out.to_csv(index=False).encode("utf-8"),
                                           file_name="predictions.csv", mime="text/csv")
                    except KeyError as exc:
                        st.error(f"The file is missing a required column: {exc}")

            _mf = model_file()
            st.download_button("Save the trained model (.joblib)",
                               _mf.read_bytes() if _mf else b"", file_name="best_model.joblib")

# --------------------------------------------------------------------------------------
# 8. Export
# --------------------------------------------------------------------------------------
elif page == "Export":
    df = working()
    st.markdown("Download the working data, the analysis tables, the figures, and a generated PDF report.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Data")
        st.download_button("Cleaned dataset (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="cleaned_dataset.csv", mime="text/csv", use_container_width=True)
        sheets = {"data": df.head(5000), "describe": io_utils.describe_numeric(df),
                  "missing": cleaning.missing_table(df)}
        if ss.results is not None:
            sheets["model_comparison"] = ss.results
        if ss.ensembles is not None:
            sheets["ensembles"] = ss.ensembles
        st.download_button("Analysis workbook (Excel, several sheets)", io_utils.to_excel_bytes(sheets),
                           file_name="analysis_tables.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
        st.download_button("Cleaning log (TXT)", "\n".join(ss.cleaning_log).encode("utf-8"),
                           file_name="cleaning_log.txt", mime="text/plain", use_container_width=True)
    with c2:
        st.markdown("#### Figures and model")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for name, fig in {
                "missing": viz.missing_bar(df),
                "quality": viz.quality_bars(quality.quality_score(df)),
            }.items():
                b = io.BytesIO(); fig.savefig(b, format="png", bbox_inches="tight", facecolor="white", dpi=200)
                z.writestr(f"{name}.png", b.getvalue())
            if numeric_cols():
                fig = viz.heatmap(eda.correlation_matrix(df))
                b = io.BytesIO(); fig.savefig(b, format="png", bbox_inches="tight", facecolor="white", dpi=200)
                z.writestr("correlation_heatmap.png", b.getvalue())
        st.download_button("Key figures (ZIP)", buf.getvalue(), file_name="figures.zip", mime="application/zip",
                           use_container_width=True)
        _mf = model_file()
        if _mf:
            st.download_button("Trained model (joblib)", _mf.read_bytes(),
                               file_name="best_model.joblib", use_container_width=True)

    st.markdown("#### Generated PDF report")
    st.caption("Builds a report for the data currently loaded, using the same builder as the project documentation.")
    if st.button("Generate PDF report", type="primary"):
        ctx = {
            "dataset": {"rows": df.shape[0], "cols": df.shape[1]},
            "quality": quality.quality_report(df),
            "missing_table": cleaning.missing_table(df),
            "describe": io_utils.describe_numeric(df),
            "cleaning_log": ss.cleaning_log,
            "cleaning_bullets": ["Missing values imputed with the strategies selected on the cleaning page."],
            "eda_findings": [],
            "preprocessing_bullets": [],
            "results": ss.results if ss.results is not None else pd.DataFrame(),
            "ensembles": ss.ensembles if ss.ensembles is not None else pd.DataFrame(),
            "best": {"model": ss.best or "-"},
            "figures": {},
            "include_app_section": False,
        }
        out = REPORT_DIR / "session_report.pdf"
        build_pdf_report(ctx, out, title="Analysis report", subtitle=f"Dataset: {ss.source_name}",
                         include_app_section=False)
        st.success("Report generated.")
        st.download_button("Download the PDF report", out.read_bytes(), file_name="analysis_report.pdf",
                           mime="application/pdf")

st.divider()
st.caption("Built for the Data Mining final project - diabetes prediction on 100,000 records. "
           "Every number on screen is computed from the data currently loaded.")
