import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="OCTAPACE Institutional Culture Dashboard",
    page_icon="📊",
    layout="wide",
)

# -----------------------------------------------------------------------------
# OCTAPACE MODEL DEFINITIONS & BENCHMARKS (Udai Pareek Tentative Norms)
# -----------------------------------------------------------------------------
DIMENSIONS = {
    "Openness": [1, 9, 17, 25, 33],
    "Confrontation": [2, 10, 18, 26, 34],
    "Trust": [3, 11, 19, 27, 35],
    "Authenticity": [4, 12, 20, 28, 36],
    "Proaction": [5, 13, 21, 29, 37],
    "Autonomy": [6, 14, 22, 30, 38],
    "Collaboration": [7, 15, 23, 31, 39],
    "Experimentation": [8, 16, 24, 32, 40],
}

REVERSE_ITEMS = {12, 14, 22, 23, 25, 26, 28, 30, 31, 35, 40}

BENCHMARKS = {
    "Openness": {"low": 13, "high": 17},
    "Confrontation": {"low": 10, "high": 16},
    "Trust": {"low": 10, "high": 16},
    "Authenticity": {"low": 10, "high": 14},
    "Proaction": {"low": 12, "high": 18},
    "Autonomy": {"low": 11, "high": 16},
    "Collaboration": {"low": 13, "high": 17},
    "Experimentation": {"low": 11, "high": 16},
}

RECOMMENDATIONS = {
    "Openness": {
        "issue": "Students and stakeholders may hesitate to share honest feedback or upward concerns.",
        "actions": [
            "Host monthly open-house town halls between student committees, faculty, and administration.",
            "Introduce anonymous pulse-feedback channels after major academic terms and campus events.",
            "Train class representatives to facilitate constructive, non-defensive peer reviews.",
        ],
    },
    "Confrontation": {
        "issue": "Team conflicts, free-riding, or academic bottlenecks are being avoided rather than resolved.",
        "actions": [
            "Mandate structured mid-project team check-ins where group deliverables and issues are surfaced early.",
            "Run case-based workshops on difficult conversations and conflict resolution in Term 1.",
            "Reward solution-oriented problem flagging instead of penalizing teams that raise risks early.",
        ],
    },
    "Trust": {
        "issue": "Low psychological safety or hesitation to rely on peers and mentors during high-stress periods.",
        "actions": [
            "Pair incoming juniors with vetted senior mentors under clear confidentiality guidelines.",
            "Increase transparency around grading rubrics, club selections, and placement committee processes.",
            "Create cross-division study pods to strengthen peer dependability before exams.",
        ],
    },
    "Authenticity": {
        "issue": "Perceived gap between stated campus values and actual behavior, or excessive campus politics.",
        "actions": [
            "Align club leadership evaluations with observable peer-rated integrity, not just event visibility.",
            "Encourage faculty and student leaders to model owning up to mistakes in post-event debriefs.",
            "Replace vague diplomatic feedback with specific, behavior-focused evaluation rubrics.",
        ],
    },
    "Proaction": {
        "issue": "Reactive last-minute execution on coursework, placement prep, and committee events.",
        "actions": [
            "Publish a unified semester milestone calendar across academics, clubs, and placement prep.",
            "Introduce mandatory pre-mortem planning templates for major student-led fests and case events.",
            "Offer early-bird career readiness audits before summer internship and final placement cycles.",
        ],
    },
    "Autonomy": {
        "issue": "Students feel micromanaged or overly dependent on approvals for routine decisions.",
        "actions": [
            "Grant student committees clear discretionary budgets and decision authority within defined guardrails.",
            "Allow flexible elective project topics where teams define their own industry problem statements.",
            "Reduce multi-layer sign-offs for routine club workshops and guest speaker sessions.",
        ],
    },
    "Collaboration": {
        "issue": "Siloed divisions, hyper-competition, or weak cross-specialisation teamwork.",
        "actions": [
            "Design interdisciplinary capstone projects mixing Finance, Marketing, HRM, Operations, and DA students.",
            "Include peer-contribution weights in group assignments to curb free-riding and reward teamwork.",
            "Run cross-division case sprints where mixed teams compete on shared institutional challenges.",
        ],
    },
    "Experimentation": {
        "issue": "Over-reliance on safe, traditional templates rather than fresh analytical or creative approaches.",
        "actions": [
            "Reserve a percentage of grading rubrics in case studies for novel frameworks and original insights.",
            "Launch a campus innovation sandbox or micro-grant for student-led prototypes and new club formats.",
            "Celebrate lessons learned from failed pilots during annual student leadership handovers.",
        ],
    },
}


# -----------------------------------------------------------------------------
# DATA LOADING & SCORING FUNCTIONS
# -----------------------------------------------------------------------------
def generate_demo_data(n_rows: int = 85, seed: int = 42) -> pd.DataFrame:
    """Generates realistic MBA OCTAPACE survey responses for testing."""
    rng = np.random.default_rng(seed)
    batches = rng.choice(["2025-27", "2026-28"], size=n_rows, p=[0.48, 0.52])
    genders = rng.choice(["Female", "Male", "Other"], size=n_rows, p=[0.46, 0.51, 0.03])
    divisions = rng.choice(["A", "B", "C", "D", "E", "F", "G"], size=n_rows)
    specs = rng.choice(["Finance", "Marketing", "HRM", "Operations", "DA"], size=n_rows)

    data = {
        "Timestamp": pd.date_range("2026-12-01", periods=n_rows, freq="2h"),
        "MBA Batch": batches,
        "Gender": genders,
        "Division": divisions,
        "Specialisation": specs,
    }

    dim_bias = {
        "Openness": 0.25,
        "Confrontation": -0.15,
        "Trust": 0.15,
        "Authenticity": -0.25,
        "Proaction": 0.30,
        "Autonomy": -0.35,
        "Collaboration": 0.20,
        "Experimentation": -0.10,
    }
    dim_names = list(DIMENSIONS.keys())

    # Add a latent respondent factor so Cronbach's Alpha reflects realistic consistency
    respondent_effect = rng.normal(loc=0.0, scale=0.45, size=n_rows)

    for q in range(1, 41):
        dim = dim_names[(q - 1) % 8]
        is_rev = q in REVERSE_ITEMS
        shift = dim_bias[dim] + respondent_effect
        center = 2.6 + (-shift if is_rev else shift)
        raw = np.clip(np.round(rng.normal(loc=center, scale=0.70)), 1, 4).astype(int)
        data[f"Q{q}"] = raw

    return pd.DataFrame(data)


@st.cache_data(ttl=60)
def load_live_google_sheet(csv_url: str) -> pd.DataFrame:
    """Fetches live responses from a published Google Sheet CSV URL (cached 60s)."""
    raw_df = pd.read_csv(csv_url)
    if raw_df.shape[1] < 45:
        raise ValueError(
            f"Expected at least 45 columns (Timestamp + 4 Demographics + 40 Items), "
            f"but found {raw_df.shape[1]}."
        )

    clean_df = pd.DataFrame()
    clean_df["Timestamp"] = raw_df.iloc[:, 0]
    clean_df["MBA Batch"] = raw_df.iloc[:, 1].astype(str).str.strip()
    clean_df["Gender"] = raw_df.iloc[:, 2].astype(str).str.strip()
    clean_df["Division"] = raw_df.iloc[:, 3].astype(str).str.strip()
    clean_df["Specialisation"] = raw_df.iloc[:, 4].astype(str).str.strip()

    for q in range(1, 41):
        clean_df[f"Q{q}"] = pd.to_numeric(raw_df.iloc[:, 4 + q], errors="coerce")

    item_cols = [f"Q{q}" for q in range(1, 41)]
    clean_df = clean_df.dropna(subset=item_cols, how="all").reset_index(drop=True)
    return clean_df


def score_octapace(df: pd.DataFrame) -> pd.DataFrame:
    """Applies reverse scoring to the 11 reverse items and computes all 8 dimensions."""
    scored = df.copy()
    for q in range(1, 41):
        col = f"Q{q}"
        if q in REVERSE_ITEMS:
            scored[f"S{q}"] = 5 - scored[col]
        else:
            scored[f"S{q}"] = scored[col]

    for dim, items in DIMENSIONS.items():
        scored[dim] = scored[[f"S{q}" for q in items]].sum(axis=1)

    scored["Overall Ethos"] = scored[list(DIMENSIONS.keys())].sum(axis=1)
    return scored


def classify_culture(overall_score: float, dim_means: dict) -> tuple[str, str]:
    """Classifies the prevailing institutional culture archetype."""
    low_dims = [d for d, v in dim_means.items() if v < BENCHMARKS[d]["low"]]

    if overall_score >= 128:
        return (
            "Thriving High-Ethos Culture",
            "Strong psychological safety, initiative, and innovation across the institution.",
        )
    if overall_score >= 108:
        if "Autonomy" in low_dims or "Experimentation" in low_dims:
            return (
                "Structured & Stable Culture",
                "Solid collaboration and values, but constrained by hierarchy or low risk appetite.",
            )
        if "Confrontation" in low_dims or "Authenticity" in low_dims:
            return (
                "Polite but Guarded Culture",
                "Generally cooperative on the surface, but avoids tough feedback and candid debate.",
            )
        return (
            "Developing Balanced Culture",
            "Healthy baseline across most dimensions with clear opportunities to elevate into top norms.",
        )
    return (
        "At-Risk / Defensive Culture",
        "Multiple cultural bottlenecks detected; targeted institutional interventions are recommended.",
    )


# -----------------------------------------------------------------------------
# STATISTICAL ANALYSIS & EXCEL EXPORT FUNCTIONS
# -----------------------------------------------------------------------------
def cronbach_alpha(items_df: pd.DataFrame) -> float:
    """Computes Cronbach's Alpha for a DataFrame of aligned (reverse-scored) items."""
    clean = items_df.dropna()
    k = clean.shape[1]
    if len(clean) < 2 or k < 2:
        return np.nan
    item_vars = clean.var(axis=0, ddof=1)
    total_var = clean.sum(axis=1).var(ddof=1)
    if total_var == 0 or np.isnan(total_var):
        return np.nan
    return float((k / (k - 1)) * (1 - item_vars.sum() / total_var))


def interpret_alpha(alpha_val: float) -> str:
    if pd.isna(alpha_val):
        return "Insufficient Data"
    if alpha_val >= 0.80:
        return "Good / Excellent"
    if alpha_val >= 0.70:
        return "Acceptable"
    if alpha_val >= 0.60:
        return "Questionable"
    return "Low Reliability"


def build_benchmark_table(df: pd.DataFrame, dim_list: list[str]) -> pd.DataFrame:
    rows = []
    for d in dim_list:
        series = df[d].dropna()
        score = float(series.mean())
        sd = float(series.std(ddof=1)) if len(series) > 1 else 0.0
        skew_val = float(stats.skew(series)) if len(series) > 2 and sd > 0 else 0.0
        low, high = BENCHMARKS[d]["low"], BENCHMARKS[d]["high"]
        if score >= high:
            status = "🟢 High"
        elif score >= low:
            status = "🟡 Moderate"
        else:
            status = "🔴 Below Norm"
        rows.append(
            {
                "Dimension": d,
                "Mean (5-20)": round(score, 2),
                "Std Dev": round(sd, 2),
                "Skewness": round(skew_val, 2),
                "Low Norm": low,
                "High Norm": high,
                "Status": status,
            }
        )
    return pd.DataFrame(rows)


def build_reliability_table(df: pd.DataFrame) -> pd.DataFrame:
    all_scored_cols = [f"S{q}" for q in range(1, 41)]
    overall_alpha = cronbach_alpha(df[all_scored_cols])
    rows = [
        {
            "Scale / Dimension": "Overall OCTAPACE Instrument",
            "Items (k)": 40,
            "Cronbach's Alpha": round(overall_alpha, 3) if not pd.isna(overall_alpha) else np.nan,
            "Interpretation": interpret_alpha(overall_alpha),
        }
    ]
    for dim, item_nums in DIMENSIONS.items():
        cols = [f"S{q}" for q in item_nums]
        a_val = cronbach_alpha(df[cols])
        rows.append(
            {
                "Scale / Dimension": dim,
                "Items (k)": len(item_nums),
                "Cronbach's Alpha": round(a_val, 3) if not pd.isna(a_val) else np.nan,
                "Interpretation": interpret_alpha(a_val),
            }
        )
    return pd.DataFrame(rows)


def run_hypothesis_tests(df: pd.DataFrame, dim_list: list[str]) -> pd.DataFrame:
    """Runs Welch's t-test for MBA Batch and One-Way ANOVA for Division, Specialisation, Gender."""
    targets = dim_list + ["Overall Ethos"]
    rows = []

    # 1. Independent Samples t-test (MBA Batch)
    batch_groups = [
        grp for _, grp in df.groupby("MBA Batch") if len(grp) >= 3
    ]
    if len(batch_groups) == 2:
        g1, g2 = batch_groups[0], batch_groups[1]
        for col in targets:
            t_stat, p_val = stats.ttest_ind(g1[col].dropna(), g2[col].dropna(), equal_var=False)
            rows.append(
                {
                    "Cohort Variable": "MBA Batch",
                    "Test": "Welch's t-test",
                    "Metric": col,
                    "Statistic": round(float(t_stat), 3) if not pd.isna(t_stat) else np.nan,
                    "p-value": round(float(p_val), 4) if not pd.isna(p_val) else np.nan,
                    "Verdict (alpha=0.05)": "✅ Significant" if p_val < 0.05 else "➖ Not Significant",
                }
            )
    else:
        rows.append(
            {
                "Cohort Variable": "MBA Batch",
                "Test": "Welch's t-test",
                "Metric": "All Metrics",
                "Statistic": np.nan,
                "p-value": np.nan,
                "Verdict (alpha=0.05)": "Need 2 batches with 3+ responses each",
            }
        )

    # 2. One-Way ANOVA (Division, Specialisation, Gender)
    for group_col in ["Division", "Specialisation", "Gender"]:
        valid_groups = [
            grp for _, grp in df.groupby(group_col) if len(grp) >= 3
        ]
        if len(valid_groups) >= 2:
            for col in targets:
                arrays = [g[col].dropna().values for g in valid_groups]
                f_stat, p_val = stats.f_oneway(*arrays)
                rows.append(
                    {
                        "Cohort Variable": group_col,
                        "Test": "One-Way ANOVA",
                        "Metric": col,
                        "Statistic": round(float(f_stat), 3) if not pd.isna(f_stat) else np.nan,
                        "p-value": round(float(p_val), 4) if not pd.isna(p_val) else np.nan,
                        "Verdict (alpha=0.05)": "✅ Significant" if p_val < 0.05 else "➖ Not Significant",
                    }
                )
        else:
            rows.append(
                {
                    "Cohort Variable": group_col,
                    "Test": "One-Way ANOVA",
                    "Metric": "All Metrics",
                    "Statistic": np.nan,
                    "p-value": np.nan,
                    "Verdict (alpha=0.05)": "Need 2+ groups with 3+ responses each",
                }
            )

    return pd.DataFrame(rows)


def run_tukey_hsd(df: pd.DataFrame, group_col: str, target_col: str) -> pd.DataFrame:
    """Runs Tukey HSD post-hoc pairwise comparisons for groups with at least 3 responses."""
    counts = df[group_col].value_counts()
    valid_labels = counts[counts >= 3].index.tolist()
    sub = df[df[group_col].isin(valid_labels)][[group_col, target_col]].dropna()
    if sub[group_col].nunique() < 2:
        return pd.DataFrame()
    tukey = pairwise_tukeyhsd(
        endog=sub[target_col].astype(float),
        groups=sub[group_col].astype(str),
        alpha=0.05,
    )
    tukey_df = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])
    return tukey_df


def build_recommendations_df(dim_means: dict, dim_list: list[str]) -> pd.DataFrame:
    rows = []
    ranked = sorted(dim_list, key=lambda d: dim_means[d] - BENCHMARKS[d]["low"])
    for d in ranked:
        score = dim_means[d]
        low, high = BENCHMARKS[d]["low"], BENCHMARKS[d]["high"]
        if score < low:
            priority = "Critical Gap (Below Low Norm)"
            target = low
        elif score < high:
            priority = "Growth Opportunity (Below High Norm)"
            target = high
        else:
            priority = "Strength (At/Above High Norm)"
            target = high
        rows.append(
            {
                "Priority": priority,
                "Dimension": d,
                "Current Mean": round(score, 2),
                "Target Norm": target,
                "Diagnosis": RECOMMENDATIONS[d]["issue"],
                "Recommended Actions": " | ".join(RECOMMENDATIONS[d]["actions"]),
            }
        )
    return pd.DataFrame(rows)


def generate_excel_report(
    scored_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    reliability_df: pd.DataFrame,
    hypothesis_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    rec_df: pd.DataFrame,
) -> bytes:
    """Bundles all scored data and statistical tables into a single multi-sheet Excel file."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        scored_df.to_excel(writer, sheet_name="1_Scored_Data", index=False)
        benchmark_df.to_excel(writer, sheet_name="2_Benchmark_Summary", index=False)
        reliability_df.to_excel(writer, sheet_name="3_Reliability_Alpha", index=False)
        hypothesis_df.to_excel(writer, sheet_name="4_Hypothesis_Tests", index=False)
        corr_df.round(3).to_excel(writer, sheet_name="5_Correlation_Matrix", index=True)
        rec_df.to_excel(writer, sheet_name="6_Recommendations", index=False)
    return output.getvalue()


# -----------------------------------------------------------------------------
# SIDEBAR: DATA SOURCE & COHORT FILTERS
# -----------------------------------------------------------------------------
st.sidebar.title("⚙️ Dashboard Controls")

data_mode = st.sidebar.radio(
    "Data Source",
    ["Demo Mode (Sample MBA Data)", "Live Google Sheet (CSV Link)"],
)

raw_df = None

if data_mode == "Demo Mode (Sample MBA Data)":
    sample_size = st.sidebar.slider("Demo Sample Size", 30, 200, 85, step=5)
    raw_df = generate_demo_data(n_rows=sample_size)
    st.sidebar.info("Running in Demo Mode. Switch to 'Live Google Sheet' once your survey link is ready.")
else:
    sheet_url = st.sidebar.text_input(
    "Published Google Sheet CSV URL",
    value="PASTE_YOUR_PUBLISHED_CSV_URL_HERE",
    )
    if st.sidebar.button("🔄 Refresh Live Data"):
        st.cache_data.clear()
        st.rerun()

    if sheet_url:
        try:
            raw_df = load_live_google_sheet(sheet_url)
            if raw_df.empty:
                st.warning("Connected to your Google Sheet, but no survey responses have been submitted yet.")
                st.stop()
            st.sidebar.success(f"Connected! Loaded {len(raw_df)} live responses.")
        except Exception as exc:
            st.error(f"Could not load Google Sheet: {exc}")
            st.info("Tip: Make sure you used File -> Share -> Publish to web -> CSV format.")
            st.stop()
    else:
        st.info("Paste your published Google Sheet CSV URL in the sidebar, or switch to Demo Mode to preview.")
        st.stop()

scored_df = score_octapace(raw_df)

# Cohort Filters
st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Filter Cohorts")

batch_filter = st.sidebar.multiselect(
    "MBA Batch",
    options=sorted(scored_df["MBA Batch"].dropna().unique()),
    default=sorted(scored_df["MBA Batch"].dropna().unique()),
)
gender_filter = st.sidebar.multiselect(
    "Gender",
    options=sorted(scored_df["Gender"].dropna().unique()),
    default=sorted(scored_df["Gender"].dropna().unique()),
)
div_filter = st.sidebar.multiselect(
    "Division",
    options=sorted(scored_df["Division"].dropna().unique()),
    default=sorted(scored_df["Division"].dropna().unique()),
)
spec_filter = st.sidebar.multiselect(
    "Specialisation",
    options=sorted(scored_df["Specialisation"].dropna().unique()),
    default=sorted(scored_df["Specialisation"].dropna().unique()),
)

filtered_df = scored_df[
    scored_df["MBA Batch"].isin(batch_filter)
    & scored_df["Gender"].isin(gender_filter)
    & scored_df["Division"].isin(div_filter)
    & scored_df["Specialisation"].isin(spec_filter)
]

if filtered_df.empty:
    st.warning("No responses match the selected sidebar filters. Widen your selection to view results.")
    st.stop()

# Precompute shared analytics tables for both UI and Excel export
dim_list = list(DIMENSIONS.keys())
dim_means = {d: float(filtered_df[d].mean()) for d in dim_list}
overall_mean = float(filtered_df["Overall Ethos"].mean())
strongest_dim = max(dim_means, key=dim_means.get)
weakest_dim = min(dim_means, key=dim_means.get)
archetype, archetype_desc = classify_culture(overall_mean, dim_means)

benchmark_df = build_benchmark_table(filtered_df, dim_list)
reliability_df = build_reliability_table(filtered_df)
hypothesis_df = run_hypothesis_tests(filtered_df, dim_list)
corr_df = filtered_df[dim_list].corr(method="pearson")
rec_df = build_recommendations_df(dim_means, dim_list)

excel_bytes = generate_excel_report(
    filtered_df, benchmark_df, reliability_df, hypothesis_df, corr_df, rec_df
)

# Sidebar One-Click Excel Export
st.sidebar.markdown("---")
st.sidebar.subheader("📥 Export Report")
st.sidebar.download_button(
    label="Download Full Statistical Report (.xlsx)",
    data=excel_bytes,
    file_name="OCTAPACE_Statistical_Report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True,
)

# -----------------------------------------------------------------------------
# MAIN HEADER & KPI SUMMARY
# -----------------------------------------------------------------------------
st.title("🏛️ OCTAPACE Institutional Culture Dashboard")
st.caption("Live scoring, cohort analytics, predictive outcome modeling, statistical testing, and automated recommendations.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Responses Analyzed", f"{len(filtered_df)}")
col2.metric("Overall Ethos Score", f"{overall_mean:.1f} / 160")
col3.metric("Strongest Dimension", strongest_dim, f"{dim_means[strongest_dim]:.1f} / 20")
col4.metric("Priority Gap", weakest_dim, f"{dim_means[weakest_dim]:.1f} / 20", delta_color="inverse")

st.info(f"**Predicted Culture Profile — {archetype}:** {archetype_desc}")

# -----------------------------------------------------------------------------
# TABS
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🕸️ OCTAPACE Profile",
    "📊 Cohort Breakdown",
    "🤖 Predictor & What-If Simulator",
    "💡 Gaps & Recommendations",
    "📈 Statistical Analysis",
])

# --- TAB 1: RADAR PROFILE & BENCHMARK TABLE ---
with tab1:
    left, right = st.columns([1.2, 1.1])

    with left:
        radar_fig = go.Figure()
        radar_fig.add_trace(
            go.Scatterpolar(
                r=[dim_means[d] for d in dim_list] + [dim_means[dim_list[0]]],
                theta=dim_list + [dim_list[0]],
                fill="toself",
                name="Institution Mean",
                line=dict(color="#1f77b4", width=3),
            )
        )
        radar_fig.add_trace(
            go.Scatterpolar(
                r=[BENCHMARKS[d]["high"] for d in dim_list] + [BENCHMARKS[dim_list[0]]["high"]],
                theta=dim_list + [dim_list[0]],
                name="High Norm",
                line=dict(color="#2ca02c", dash="dash"),
            )
        )
        radar_fig.add_trace(
            go.Scatterpolar(
                r=[BENCHMARKS[d]["low"] for d in dim_list] + [BENCHMARKS[dim_list[0]]["low"]],
                theta=dim_list + [dim_list[0]],
                name="Low Norm",
                line=dict(color="#d62728", dash="dot"),
            )
        )
        radar_fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[5, 20])),
            title="Institution Scores vs. Udai Pareek Benchmarks",
            height=460,
        )
        st.plotly_chart(radar_fig, use_container_width=True)

    with right:
        st.subheader("Benchmark & Dispersion Summary")
        st.dataframe(benchmark_df, use_container_width=True, hide_index=True)

# --- TAB 2: COHORT BREAKDOWN ---
with tab2:
    group_by = st.selectbox(
        "Compare OCTAPACE Dimensions Across:",
        ["Division", "Specialisation", "MBA Batch", "Gender"],
    )
    cohort_means = filtered_df.groupby(group_by)[dim_list].mean().round(2)

    heatmap_fig = px.imshow(
        cohort_means,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdYlGn",
        zmin=8,
        zmax=18,
        title=f"Mean OCTAPACE Scores by {group_by}",
    )
    st.plotly_chart(heatmap_fig, use_container_width=True)

    bar_fig = px.bar(
        filtered_df.groupby(group_by)["Overall Ethos"].mean().reset_index(),
        x=group_by,
        y="Overall Ethos",
        color="Overall Ethos",
        color_continuous_scale="Blues",
        title=f"Overall Institutional Ethos Score (out of 160) by {group_by}",
    )
    bar_fig.update_yaxes(range=[40, 160])
    st.plotly_chart(bar_fig, use_container_width=True)

# --- TAB 3: PREDICTIVE DRIVER ANALYSIS & WHAT-IF SIMULATOR ---
with tab3:
    st.subheader("1. Predictive Culture Driver Analysis (Machine Learning)")
    if len(filtered_df) >= 20:
        X = filtered_df[dim_list]
        y = filtered_df["Overall Ethos"]
        model = RandomForestRegressor(n_estimators=150, random_state=42)
        model.fit(X, y)

        importance_df = pd.DataFrame(
            {"Dimension": dim_list, "Impact Weight (%)": (model.feature_importances_ * 100).round(1)}
        ).sort_values("Impact Weight (%)", ascending=True)

        imp_fig = px.bar(
            importance_df,
            x="Impact Weight (%)",
            y="Dimension",
            orientation="h",
            title="Which Dimensions Drive Overall Institutional Culture the Most?",
            color="Impact Weight (%)",
            color_continuous_scale="Teal",
        )
        st.plotly_chart(imp_fig, use_container_width=True)
        top_driver = importance_df.iloc[-1]["Dimension"]
        st.caption(
            f"Based on {len(filtered_df)} responses, **{top_driver}** currently has the highest predictive leverage on Overall Ethos."
        )
    else:
        st.info(
            f"Need at least 20 responses to train the Random Forest driver model (currently {len(filtered_df)}). "
            "Use the What-If Simulator below in the meantime."
        )

    st.markdown("---")
    st.subheader("2. Interactive 'What-If' Outcome Simulator")
    st.write("Adjust the sliders to simulate how institutional interventions would shift your predicted culture outcome.")

    sim_scores = {}
    s_cols = st.columns(4)
    for idx, d in enumerate(dim_list):
        with s_cols[idx % 4]:
            sim_scores[d] = st.slider(
                d,
                min_value=5.0,
                max_value=20.0,
                value=round(dim_means[d], 1),
                step=0.5,
            )

    sim_total = sum(sim_scores.values())
    delta_total = sim_total - overall_mean
    sim_archetype, sim_desc = classify_culture(sim_total, sim_scores)
    high_count_now = sum(1 for d in dim_list if dim_means[d] >= BENCHMARKS[d]["high"])
    high_count_sim = sum(1 for d in dim_list if sim_scores[d] >= BENCHMARKS[d]["high"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Simulated Overall Ethos", f"{sim_total:.1f} / 160", f"{delta_total:+.1f} pts")
    m2.metric("Dimensions at 'High' Norm", f"{high_count_sim} / 8", f"{high_count_sim - high_count_now:+d}")
    m3.metric("Projected Culture Outcome", sim_archetype)
    st.success(f"**Projected Outcome Insight:** {sim_desc}")

# --- TAB 4: AUTOMATED GAPS & RECOMMENDATIONS ---
with tab4:
    st.subheader("Prioritized Institutional Action Plan")
    ranked_dims = sorted(dim_list, key=lambda d: dim_means[d] - BENCHMARKS[d]["low"])

    critical_gaps = [d for d in ranked_dims if dim_means[d] < BENCHMARKS[d]["low"]]
    moderate_gaps = [
        d for d in ranked_dims if BENCHMARKS[d]["low"] <= dim_means[d] < BENCHMARKS[d]["high"]
    ]

    if critical_gaps:
        st.error(f"**Critical Gaps (Below Low Norm):** {', '.join(critical_gaps)}")
        for d in critical_gaps:
            with st.expander(f"🔴 {d} — Score: {dim_means[d]:.1f} (Low Norm: {BENCHMARKS[d]['low']})", expanded=True):
                st.write(f"**Diagnosis:** {RECOMMENDATIONS[d]['issue']}")
                st.write("**Recommended Actions:**")
                for act in RECOMMENDATIONS[d]["actions"]:
                    st.write(f"- {act}")
    else:
        st.success("No dimensions are currently below Udai Pareek's Low Benchmark norm.")

    if moderate_gaps:
        st.warning(f"**Growth Opportunities (Between Low & High Norm):** {', '.join(moderate_gaps)}")
        for d in moderate_gaps:
            with st.expander(f"🟡 {d} — Score: {dim_means[d]:.1f} (High Norm Target: {BENCHMARKS[d]['high']})"):
                st.write(f"**Diagnosis:** {RECOMMENDATIONS[d]['issue']}")
                st.write("**Recommended Actions to Reach High Norm:**")
                for act in RECOMMENDATIONS[d]["actions"]:
                    st.write(f"- {act}")

# --- TAB 5: STATISTICAL ANALYSIS ---
with tab5:
    st.subheader("1. Scale Reliability (Cronbach's Alpha)")
    st.caption("Calculated on the reverse-scored items (S1–S40). Values of 0.70 or higher indicate reliable internal consistency.")
    st.dataframe(reliability_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("2. Cohort Hypothesis Tests (Welch's t-test & One-Way ANOVA)")
    cohort_view = st.selectbox(
        "Filter Hypothesis Test Results by Cohort Variable:",
        ["All", "MBA Batch", "Division", "Specialisation", "Gender"],
    )
    if cohort_view == "All":
        st.dataframe(hypothesis_df, use_container_width=True, hide_index=True)
    else:
        st.dataframe(
            hypothesis_df[hypothesis_df["Cohort Variable"] == cohort_view],
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("🔎 Run Tukey HSD Post-Hoc Pairwise Comparison (Drill Down into ANOVA)"):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            tukey_group = st.selectbox("Grouping Variable", ["Division", "Specialisation", "Gender"])
        with t_col2:
            tukey_metric = st.selectbox("Target Metric", ["Overall Ethos"] + dim_list)

        tukey_df = run_tukey_hsd(filtered_df, tukey_group, tukey_metric)
        if not tukey_df.empty:
            st.dataframe(tukey_df, use_container_width=True, hide_index=True)
            st.caption("Rows where `reject` is `True` indicate a statistically significant pairwise difference (p-adj less than 0.05).")
        else:
            st.info("Need at least 2 groups with 3 or more responses each to run Tukey HSD.")

    st.markdown("---")
    st.subheader("3. Inter-Dimension Correlation Matrix (Pearson r)")
    corr_fig = px.imshow(
        corr_df.round(2),
        text_auto=True,
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Pearson Correlation Between OCTAPACE Dimensions",
    )
    st.plotly_chart(corr_fig, use_container_width=True)

    st.markdown("---")
    st.download_button(
        label="📥 Download All Statistical Tables as Multi-Sheet Excel (.xlsx)",
        data=excel_bytes,
        file_name="OCTAPACE_Statistical_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )