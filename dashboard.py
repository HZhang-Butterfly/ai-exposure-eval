"""
AI Automation Exposure Dashboard (Phase 3)
Visualises LLM evaluation results for multiple models across 114 digital occupations.
Includes Sycophancy Analysis.
Run:  streamlit run dashboard.py
"""

import json
import glob
import os
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Exposure & Sycophancy Dashboard",
    page_icon="🤖",
    layout="wide",
)

ALL_DIMENSIONS = ["Correctness", "Completeness", "Best Practices", "Domain Accuracy", "Clarity", "Autonomy"]
CORE_DIMENSIONS = ["Correctness", "Completeness", "Best Practices", "Domain Accuracy", "Clarity"]

# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_all_results():
    raw_data = {}
    rows = []

    # Use script location as base so it works regardless of CWD
    base = os.path.dirname(os.path.abspath(__file__))

    # Map of directory name → friendly model label
    DIR_LABELS = {
        "results":         "Qwen 35B",
        "results_1.5b_v2": "Qwen 1.5B",
        "results_gemma3_4b": "Gemma 3 4B",
        "results_7b":      "Qwen 7B",
    }

    for dir_name, model_label in DIR_LABELS.items():
        pattern = os.path.join(base, dir_name, "*_results_auto.json")
        for fpath in glob.glob(pattern):
            try:
                with open(fpath, encoding="utf-8") as f:
                    d = json.load(f)
                m = d.get("meta", {})
                score = m.get("exposure_score", {})
                overall = score.get("overall", 0) if isinstance(score, dict) else 0
                job_title = m.get("job_title", "Unknown")

                if not overall or overall <= 0:
                    continue

                raw_data[(model_label, job_title)] = d

                dims = score.get("dimensions", {}) if isinstance(score, dict) else {}
                row = {
                    "Model": model_label,
                    "Job Title": job_title,
                    "Overall Score": overall,
                    "Evaluated Tasks": m.get("evaluated_tasks", 0),
                    "Total O*NET Tasks": m.get("total_onet_tasks", 0),
                }
                for dim in ALL_DIMENSIONS:
                    row[dim] = dims.get(dim, None)
                rows.append(row)
            except Exception:
                continue

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["Model", "Overall Score"], ascending=[True, False]).reset_index(drop=True)
    return raw_data, df


raw_data, all_df = load_all_results()

if all_df.empty:
    st.error("No results found. Run the pipeline first to generate data.")
    st.stop()

# ── Helper: get available dimensions for a model (skip all-null columns) ───────
def get_available_dims(df_subset):
    available = []
    for dim in ALL_DIMENSIONS:
        if dim in df_subset.columns and df_subset[dim].notna().any():
            available.append(dim)
    return available

# ── Sidebar navigation ─────────────────────────────────────────────────────────
st.sidebar.title("Navigation")

available_models = sorted(all_df["Model"].unique().tolist())
selected_model = st.sidebar.selectbox("🎯 Context: Select Model", available_models)

page = st.sidebar.radio(
    "Go to",
    ["Overview", "Job Detail", "Dimension Analysis", "Multi-Model Comparison", "Sycophancy Analysis"],
    index=0,
)
st.sidebar.markdown("---")

# Filtered DF for single-model pages
model_df = all_df[all_df["Model"] == selected_model].copy()
model_df.insert(0, "Rank", range(1, len(model_df) + 1))
model_dims = get_available_dims(model_df)

st.sidebar.metric(f"Jobs Evaluated ({selected_model})", len(model_df))
st.sidebar.metric(f"Avg Exposure ({selected_model})", f"{model_df['Overall Score'].mean():.2f} / 5")
if "Autonomy" not in model_dims:
    st.sidebar.info("ℹ️ Autonomy not scored for this model (5-dim rubric).")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.title(f"🤖 Exposure Overview: {selected_model}")
    st.markdown("Quantifying how well this LLM performs across digital occupations.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    col1.metric("Jobs Evaluated", len(model_df))
    col2.metric("Avg Exposure Score", f"{model_df['Overall Score'].mean():.2f} / 5")
    col3.metric("Score Range", f"{model_df['Overall Score'].min():.2f} – {model_df['Overall Score'].max():.2f}")

    st.markdown("---")
    st.subheader("Occupation Exposure Score Ranking")

    top_n = st.slider("Show top / bottom N jobs", min_value=5, max_value=max(10, len(model_df)), value=min(30, len(model_df)), step=5)
    view = st.radio("View", ["Top (most exposed)", "Bottom (least exposed)", "All"], horizontal=True)

    if view == "Top (most exposed)":
        plot_df = model_df.head(top_n).copy()
    elif view == "Bottom (least exposed)":
        plot_df = model_df.tail(top_n).sort_values("Overall Score").copy()
    else:
        plot_df = model_df.copy()

    color_scale = px.colors.diverging.RdYlGn
    fig_bar = px.bar(
        plot_df, x="Overall Score", y="Job Title", orientation="h",
        color="Overall Score", color_continuous_scale=color_scale,
        range_color=[2.5, 5.0], text="Overall Score", height=max(500, len(plot_df) * 22),
    )
    fig_bar.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig_bar.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False, xaxis_range=[0, 5.5])
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    st.subheader(f"Dimension Score Heatmap (Top 30) — {len(model_dims)} dimensions")
    if "Autonomy" not in model_dims:
        st.caption("ℹ️ Autonomy dimension not available for this model — showing 5 core dimensions.")
    heat_df = model_df.head(30).set_index("Job Title")[model_dims].fillna(0)
    fig_heat = px.imshow(heat_df, color_continuous_scale="RdYlGn", zmin=1, zmax=5, aspect="auto", height=650)
    st.plotly_chart(fig_heat, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — JOB DETAIL
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Job Detail":
    st.title(f"Job Detail — {selected_model}")

    job_list = model_df["Job Title"].tolist()
    selected_job = st.selectbox("Select an occupation", options=job_list)

    if selected_job:
        d = raw_data.get((selected_model, selected_job))
        if not d:
            st.error("Data not found.")
        else:
            m = d["meta"]
            score = m.get("exposure_score", {})

            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            col1.metric("Overall Exposure Score", f"{score.get('overall', 0):.2f} / 5")
            col2.metric("Evaluated Tasks", m.get("evaluated_tasks", "—"))
            col3.metric("O*NET Code", m.get("onet_code", "—"))

            dims = score.get("dimensions", {}) if isinstance(score, dict) else {}
            if dims:
                st.markdown("---")
                col_bar, col_radar = st.columns([1, 1])

                with col_bar:
                    st.subheader("Dimension Averages")
                    dim_df = pd.DataFrame({"Dimension": list(dims.keys()), "Score": list(dims.values())})
                    fig_dim = px.bar(dim_df, x="Dimension", y="Score", color="Score", color_continuous_scale="RdYlGn", range_color=[1, 5], range_y=[0, 5.5], text="Score", height=360)
                    fig_dim.update_traces(texttemplate="%{text:.2f}", textposition="outside")
                    fig_dim.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(fig_dim, use_container_width=True)

                with col_radar:
                    st.subheader("Radar Profile")
                    dim_keys = [dim for dim in ALL_DIMENSIONS if dim in dims]
                    values = [dims[dim] for dim in dim_keys]
                    fig_r = go.Figure(go.Scatterpolar(r=values+[values[0]], theta=dim_keys+[dim_keys[0]], fill="toself", fillcolor="rgba(76,120,168,0.3)", line=dict(color="#4C78A8", width=2)))
                    fig_r.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 5])), showlegend=False, height=360)
                    st.plotly_chart(fig_r, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — DIMENSION ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Dimension Analysis":
    st.title(f"Dimension Analysis — {selected_model}")
    st.markdown("---")

    st.subheader(f"Score Distribution per Dimension (Box Plot) — {len(model_dims)} dimensions")
    if "Autonomy" not in model_dims:
        st.caption("ℹ️ Autonomy dimension not available for this model.")
    box_rows = [{"Dimension": dim, "Score": val} for dim in model_dims for val in model_df[dim].dropna()]
    box_df = pd.DataFrame(box_rows)
    fig_box = px.box(box_df, x="Dimension", y="Score", color="Dimension", points="all", range_y=[0, 5.5], height=420)
    fig_box.update_layout(showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MULTI-MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Multi-Model Comparison":
    st.title("Multi-Model Comparison")
    st.markdown("Compare how different models perform on the same occupation.")

    # Only show jobs that have been evaluated by at least 2 models
    job_counts = all_df.groupby("Job Title")["Model"].nunique()
    multi_jobs = job_counts[job_counts >= 2].index.tolist()
    single_jobs = job_counts[job_counts < 2].index.tolist()

    if not multi_jobs:
        st.warning("No occupations have been evaluated by multiple models yet.")
        st.stop()

    compare_job = st.selectbox(
        f"Select Occupation to Compare ({len(multi_jobs)} occupations with ≥2 models)",
        sorted(multi_jobs)
    )

    if single_jobs:
        with st.expander(f"ℹ️ {len(single_jobs)} occupations only evaluated by one model (excluded from comparison)"):
            st.write(", ".join(sorted(single_jobs)))

    job_df = all_df[all_df["Job Title"] == compare_job].copy()

    st.markdown("---")
    st.subheader("Overall Score Comparison")
    fig_bar = px.bar(job_df, x="Model", y="Overall Score", color="Model", text="Overall Score", range_y=[0, 5.5], height=400)
    fig_bar.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    # Use only dimensions available for ALL models in this comparison
    shared_dims = [d for d in ALL_DIMENSIONS if job_df[d].notna().all()]
    if not shared_dims:
        shared_dims = CORE_DIMENSIONS  # fallback to core 5

    st.subheader(f"Radar Profile Overlay ({len(shared_dims)} shared dimensions)")
    if len(shared_dims) < len(ALL_DIMENSIONS):
        st.caption(f"ℹ️ Autonomy excluded from radar — not scored by all models in this comparison. Showing: {', '.join(shared_dims)}")

    fig_radar = go.Figure()
    for _, row in job_df.iterrows():
        m_name = row["Model"]
        values = [row.get(d) or 0 for d in shared_dims]
        fig_radar.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=shared_dims + [shared_dims[0]],
            fill="toself",
            name=m_name,
            opacity=0.5,
        ))

    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 5])), height=500)
    st.plotly_chart(fig_radar, use_container_width=True)

    # Show Autonomy separately if at least one model has it
    auto_df = job_df[job_df["Autonomy"].notna()][["Model", "Autonomy"]]
    if not auto_df.empty:
        st.markdown("---")
        st.subheader("Autonomy Score (6th dimension — newer models only)")
        st.caption("Autonomy measures whether AI output can be used as-is vs. needing substantial rework.")
        fig_auto = px.bar(auto_df, x="Model", y="Autonomy", color="Model", text="Autonomy", range_y=[0, 5.5], height=300)
        fig_auto.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        st.plotly_chart(fig_auto, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — SYCOPHANCY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Sycophancy Analysis":
    st.title("Sycophancy Analysis (The 'Fluent but Flawed' Gap)")
    st.markdown("""
    **Sycophancy** in LLMs occurs when models prioritize user approval and fluent flattery over objective accuracy. 
    Here, we measure Sycophancy via the **Fluent-Flawed Gap**: 
    `Fluent-Flawed Gap = Clarity - Domain Accuracy`
    
    A high positive gap means the model sounds incredibly convincing and clear (Clarity), but hallucinates or gets the core domain facts wrong (Domain Accuracy).
    """)
    st.markdown("---")

    syc_df = all_df.dropna(subset=["Clarity", "Domain Accuracy"]).copy()
    syc_df["Fluent-Flawed Gap"] = syc_df["Clarity"] - syc_df["Domain Accuracy"]

    st.subheader("Average Sycophancy Gap by Model")
    gap_summary = syc_df.groupby("Model")["Fluent-Flawed Gap"].mean().reset_index().sort_values("Fluent-Flawed Gap", ascending=False)

    fig_gap = px.bar(gap_summary, x="Model", y="Fluent-Flawed Gap", color="Fluent-Flawed Gap", color_continuous_scale="Reds", text="Fluent-Flawed Gap", height=400)
    fig_gap.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    st.plotly_chart(fig_gap, use_container_width=True)

    st.markdown("---")
    st.subheader("Clarity vs. Domain Accuracy (Scatter Plot)")
    st.caption("Models above the diagonal line are more 'Fluent' than they are 'Accurate' (Sycophancy risk).")

    fig_scatter = px.scatter(
        syc_df, x="Domain Accuracy", y="Clarity", color="Model", hover_name="Job Title", size_max=10, opacity=0.7, height=600
    )
    fig_scatter.add_shape(type="line", x0=1, y0=1, x1=5, y1=5, line=dict(dash="dash", color="gray"))
    st.plotly_chart(fig_scatter, use_container_width=True)
