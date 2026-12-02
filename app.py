"""
app.py - AgriDecision Pro: guided Crop & Fertilizer Planner
===========================================================
A 4-step flow that builds on itself:
  1. Field      -> soil test + climate (presets available)
  2. Crop       -> model ranking, confidence, "why this crop" explanation, pick a crop
  3. Fertilizer -> bags, cost, nutrient balance and split schedule for YOUR field size
  4. Report     -> one-page plan, downloads, technical benchmarks

Run:  streamlit run app.py        (needs Streamlit >= 1.50)
"""

import os
from base64 import b64encode
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from fertilizer_engine import calculate_fertilizer_schedule, CROP_NUTRIENT_PROFILES
from data_loader import detect_profile, find_mh_csv, raw_ranges, load_raw, get_categories, onehot_name, PROFILES
from agri_utils import (
    PROFILE_RANGES, feature_label, dataset_district_rows, inr, to_hectares, ph_status, rain_status,
    confidence_tier, out_of_range, benchmark_headline, schedule_frame, shopping_frame,
    build_report_md, regional_reference, engineer_features as _fallback_features,
)

from soil_health import MICRO_DEFAULTS, DISTRICTS, assess_soil, compare_to_district
from rotation_economics import (CROP_INFO, rotation_verdict, next_crops, rotation_sequence,
                                estimate_profit, compare_crops)

try:  # use the exact training-time feature code when available
    from train_model import engineer_features
except Exception:
    engineer_features = _fallback_features

st.set_page_config(page_title="AgriDecision Pro", page_icon="🌾", layout="wide",
                   initial_sidebar_state="expanded")

ASSETS = Path(__file__).resolve().parent / "assets"
st.html(ASSETS / "dashboard.css")


@st.cache_data(show_spinner=False)
def soil_hero_image():
    return b64encode((ASSETS / "soil-profile.jpg").read_bytes()).decode("ascii")

# ------------------------------------------------------------------ dataset profile (decided by the trained model)
MODEL_PATH = os.path.join("models", "crop_model_bundle.joblib")


@st.cache_resource(show_spinner="Loading prediction model...")
def load_bundle():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


bundle = load_bundle()
PROFILE = bundle.get("profile", "kaggle") if bundle else (detect_profile() or "kaggle")
RAW_COLS = PROFILES[PROFILE]["raw"]
CATEGORICALS = PROFILES[PROFILE]["categorical"]
_FALLBACK_CATS = {"district": ["Kolhapur", "Pune", "Sangli", "Satara", "Solapur"],
                  "soil_color": ["Black", "Dark Brown", "Light Brown", "Medium Brown", "Red", "Reddish Brown"]}


@st.cache_data(show_spinner=False)
def category_options(profile: str):
    if bundle and bundle.get("categories"):
        return bundle["categories"]
    try:
        raw, p = load_raw(profile)
        return get_categories(raw, p)
    except Exception:
        return _FALLBACK_CATS if profile == "mh" else {}


CATS = category_options(PROFILE)

# ------------------------------------------------------------------ state
if PROFILE == "mh":
    PRESETS = {
        "🌧️ Heavy rain · Satara": dict(in_N=100.0, in_P=50.0, in_K=50.0, in_ph=6.5, in_temperature=30.0, in_rainfall=1100.0,
                                       in_district="Satara", in_soil_color="Red"),
        "❄️ Cool & moderate · Kolhapur": dict(in_N=100.0, in_P=55.0, in_K=50.0, in_ph=6.5, in_temperature=20.0, in_rainfall=700.0,
                                              in_district="Kolhapur", in_soil_color="Dark Brown"),
        "☀️ Warm & dry · Sangli": dict(in_N=55.0, in_P=35.0, in_K=35.0, in_ph=7.0, in_temperature=30.0, in_rainfall=700.0,
                                       in_district="Sangli", in_soil_color="Black"),
        "💎 Potash-rich · Sangli": dict(in_N=90.0, in_P=50.0, in_K=130.0, in_ph=6.5, in_temperature=25.0, in_rainfall=700.0,
                                        in_district="Sangli", in_soil_color="Red"),
    }
else:
    PRESETS = {
        "🌧️ Monsoon / Kharif": dict(in_N=90.0, in_P=42.0, in_K=43.0, in_ph=6.5, in_temperature=24.0, in_humidity=82.0, in_rainfall=220.0),
        "❄️ Cool & dry / Rabi": dict(in_N=45.0, in_P=60.0, in_K=25.0, in_ph=7.1, in_temperature=18.5, in_humidity=62.0, in_rainfall=75.0),
        "☀️ Hot & moderate": dict(in_N=115.0, in_P=52.0, in_K=40.0, in_ph=6.8, in_temperature=29.0, in_humidity=65.0, in_rainfall=95.0),
        "🍌 Potash-rich orchard": dict(in_N=105.0, in_P=75.0, in_K=200.0, in_ph=6.3, in_temperature=27.0, in_humidity=80.0, in_rainfall=120.0),
    }
DEFAULTS = dict(next(iter(PRESETS.values())), step=1, max_step=1, fert_crop="rice", fym=2.5, area=1.0, prev_crop="none", price_q=2441.0, other_cost_acre=20000.0,
                yield_pct=80, econ_crop="rice", use_micro=False, district="None",
                **{f"in_{k}": v for k, v in MICRO_DEFAULTS.items()},
                area_unit="Acre", pk_basis="P₂O₅ and K₂O", p_urea=267.0, p_dap=1350.0, p_mop=1700.0, model_choice="CatBoost + SSA (recommended)")
FIELD_KEYS = [f"in_{c}" for c in RAW_COLS]
CAT_KEYS = [f"in_{c}" for c in CATEGORICALS]
MICRO_KEYS = [f"in_{k}" for k in MICRO_DEFAULTS]
PERSIST = FIELD_KEYS + CAT_KEYS + MICRO_KEYS + ["use_micro", "district", "fert_crop", "prev_crop", "price_q", "other_cost_acre", "yield_pct", "econ_crop", "fym", "area", "area_unit", "pk_basis", "p_urea", "p_dap", "p_mop"]

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("next_season", "Any season")
PERSIST.append("next_season")
# Streamlit drops widget state when a widget isn't drawn; re-assigning keeps inputs across steps.
for k in PERSIST:
    st.session_state[k] = st.session_state[k]


def go_to(n: int):
    if n > 2 and st.session_state.get("pred_sig") != prediction_signature():
        n = 2
    st.session_state.step = n
    st.session_state.max_step = max(st.session_state.max_step, n)


def apply_preset(name: str):
    st.session_state.update(PRESETS[name])


def choose_crop(crop: str):
    st.session_state.fert_crop = crop


def reset_all():
    for k in list(st.session_state.keys()):
        del st.session_state[k]


# ------------------------------------------------------------------ cached resources
BENCH_PATH = os.path.join("outputs", "hybrid_models_benchmark.csv")
REGIONAL_PATH = find_mh_csv()  # Maharashtra advisory records (regional fertilizer reference), if present


@st.cache_data(show_spinner=False)
def load_csv(path: str):
    return pd.read_csv(path) if path and os.path.exists(path) else None


@st.cache_data(show_spinner=False)
def training_ranges():
    return raw_ranges(PROFILE) or PROFILE_RANGES[PROFILE]


def build_X(vals: tuple, cats: tuple, features: list) -> pd.DataFrame:
    """Same feature pipeline as training: numeric inputs -> engineered ratios -> one-hot categories."""
    d = engineer_features(pd.DataFrame([dict(zip(RAW_COLS, vals))]))
    for col, value in cats:
        d[onehot_name(col, value)] = 1
    return d.reindex(columns=features, fill_value=0)


@st.cache_data(show_spinner=False)
def predict_probs(_bundle, which: str, vals: tuple, cats: tuple) -> np.ndarray:
    model = _bundle["model_xgb"] if which == "xgb" else _bundle["model"]
    return np.asarray(model.predict_proba(build_X(vals, cats, _bundle["features"]))[0])


@st.cache_data(show_spinner=False)
def explain(_bundle, which: str, vals: tuple, cats: tuple, class_idx: int):
    """Return native tree SHAP contributions for the selected class."""
    try:
        x = build_X(vals, cats, _bundle["features"])
        if which == "xgb":
            from xgboost import DMatrix
            sv = _bundle["model_xgb"].get_booster().predict(DMatrix(x), pred_contribs=True, strict_shape=True)
        else:
            from catboost import Pool
            sv = np.asarray(_bundle["model"].get_feature_importance(Pool(x), type="ShapValues"))
        if sv.ndim == 3 and sv.shape[1] > 1:
            row = sv[0, class_idx, :-1]
        else:
            row = sv.reshape(-1)[:-1] * (1 if class_idx == 1 else -1)
        return dict(zip(_bundle["features"], map(float, row)))
    except Exception:
        return None


bench_df = load_csv(BENCH_PATH)
regional_df = load_csv(REGIONAL_PATH)
ranges = training_ranges()


# ------------------------------------------------------------------ small UI helpers
def stepper(current: int):
    labels = ["Field", "Crop", "Fertilizer", "Report"]
    html = '<div class="stepper" aria-label="Planning progress">'
    for i, lab in enumerate(labels, 1):
        cls = "active" if i == current else ("done" if i < current else "")
        active = ' aria-current="step"' if i == current else ""
        html += f'<div class="stp {cls}"{active}><span class="dot">{"✓" if i < current else i}</span><span>{lab}</span></div>'
        if i < len(labels):
            html += f'<div class="bar {"done" if i < current else ""}"></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def pill(text: str, tone: str = "ok") -> str:
    return f'<span class="pill {tone}">{text}</span>'


def note(text: str, tone: str = ""):
    st.markdown(f'<div class="note {tone}">{text}</div>', unsafe_allow_html=True)


def nav(back: int | None, next_label: str | None, next_step: int | None, disabled: bool = False):
    st.write("")
    c1, _, c3 = st.columns([1, 2, 1.4])
    if back:
        c1.button("← Back", on_click=go_to, args=(back,), width="stretch")
    if next_label:
        c3.button(next_label, on_click=go_to, args=(next_step,), type="primary", width="stretch", disabled=disabled)


def style_fig(fig, h=260):
    fig.update_layout(height=h, margin=dict(l=8, r=30, t=8, b=8), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family="system-ui", size=13, color="#273c32"),
                      legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center"))
    fig.update_xaxes(gridcolor="#e3ded3")
    return fig


def soil_panel() -> dict:
    """Everything the farmer entered about soil (N-P-K-pH always; micronutrients only if enabled)."""
    s = st.session_state
    v = {"N": s.in_N, "P": s.in_P, "K": s.in_K, "ph": s.in_ph}
    if s.use_micro:
        v.update({k: s[f"in_{k}"] for k in MICRO_DEFAULTS})
    return v


def field_values() -> dict:
    return {c: float(st.session_state[f"in_{c}"]) for c in RAW_COLS}


def cat_values() -> tuple:
    return tuple((c, st.session_state[f"in_{c}"]) for c in CATEGORICALS)


def prediction_signature():
    use_xgb = bundle and bundle.get("model_xgb") is not None and st.session_state.model_choice.startswith("XGB")
    return tuple(field_values().values()), cat_values(), "xgb" if use_xgb else "cat"


def selected_crop_explanation():
    if bundle is None:
        return None
    classes = list(bundle["label_encoder"].classes_)
    crop = st.session_state.fert_crop
    if crop in classes:
        vals, cats, which = prediction_signature()
        return explain(bundle, which, vals, cats, classes.index(crop))


def models_available():
    opts = ["CatBoost + SSA (recommended)"]
    if bundle is not None and "model_xgb" in bundle:
        opts.append("XGBoost + SSA (alternative)")
    return opts


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.html('<div class="brand"><span class="brand-mark" aria-hidden="true"></span><strong>AgriDecision Pro</strong></div>')
    st.markdown("**Your progress**")
    for i, lab in enumerate(["1 · Field", "2 · Crop", "3 · Fertilizer", "4 · Report"], 1):
        st.button(lab, key=f"jump{i}", on_click=go_to, args=(i,), width="stretch",
                  type="primary" if st.session_state.step == i else "secondary",
                  disabled=i > st.session_state.max_step)
    st.divider()
    st.markdown("**System check**")
    st.markdown(f"{'🟢' if bundle else '🔴'} Crop model  \n"
                f"{'🟢' if bench_df is not None else '⚪'} Benchmark results  \n"
                f"{'🟢' if detect_profile() else '⚪'} Training data ({PROFILES[PROFILE]['title']})  \n"
                f"{'🟢' if regional_df is not None else '⚪'} Regional fertilizer reference")
    with st.expander("⚙️ Advanced"):
        st.selectbox("Prediction model", models_available(), key="model_choice")
        st.caption("Hyperparameters tuned with the Sparrow Search Algorithm (SSA).")
    st.button("↺ Start a new field", on_click=reset_all, width="stretch")

stepper(st.session_state.step)


# ================================================================== STEP 1 - FIELD
def page_field():
    st.html(f"""
    <section class="field-hero" aria-labelledby="field-title">
      <img src="data:image/jpeg;base64,{soil_hero_image()}" alt="">
      <div class="field-hero-copy">
        <h1 id="field-title">Describe your field</h1>
        <p>Enter your soil-test results and weather to find suitable crops and plan fertilizer.</p>
      </div>
    </section>
    """)
    st.markdown("### Field presets")
    cols = st.columns(len(PRESETS))
    for col, name in zip(cols, PRESETS):
        col.button(name, key=f"preset_{name}", on_click=apply_preset, args=(name,), width="stretch")

    c_soil, c_clim = st.columns(2)
    with c_soil, st.container(border=True, key="soil_panel"):
        st.markdown("### 🧪 Soil test")
        a, b = st.columns(2)
        a.number_input("Nitrogen N (kg/ha)", 0.0, 300.0, step=1.0, key="in_N")
        b.number_input("Phosphorus P (kg/ha)", 0.0, 200.0, step=1.0, key="in_P")
        a, b = st.columns(2)
        a.number_input("Potassium K (kg/ha)", 0.0, 300.0, step=1.0, key="in_K")
        b.number_input("Soil pH", 3.0, 10.0, step=0.1, key="in_ph")
        label, tone = ph_status(st.session_state.in_ph)
        st.markdown(pill(f"pH: {label}", tone), unsafe_allow_html=True)
    with c_clim, st.container(border=True, key="weather_panel"):
        annual = PROFILE == "mh"
        if annual:
            st.markdown("### 📍 Location & weather")
            a, b = st.columns(2)
            a.selectbox("District", CATS["district"], key="in_district")
            b.selectbox("Soil colour", CATS["soil_color"], key="in_soil_color")
        else:
            st.markdown("### 🌦️ Season weather")
        st.number_input("Average temperature (°C)", 5.0, 50.0, step=0.5, key="in_temperature")
        if "humidity" in RAW_COLS:
            st.number_input("Average humidity (%)", 10.0, 100.0, step=1.0, key="in_humidity")
        st.number_input("Annual rainfall (mm)" if annual else "Seasonal rainfall (mm)",
                        100.0 if annual else 10.0, 2500.0 if annual else 400.0,
                        step=50.0 if annual else 5.0, key="in_rainfall")
        st.markdown(pill(rain_status(st.session_state.in_rainfall, annual), "mute"), unsafe_allow_html=True)

    with st.expander("➕ Extended soil-health card (micronutrients) · optional"):
        st.checkbox("I have micronutrient, organic-carbon and salinity values from a soil-health card", key="use_micro")
        if st.session_state.use_micro:
            r1 = st.columns(4)
            r1[0].number_input("Zinc Zn (ppm)", 0.0, 50.0, step=0.05, key="in_Zn")
            r1[1].number_input("Boron B (ppm)", 0.0, 50.0, step=0.05, key="in_B")
            r1[2].number_input("Iron Fe (ppm)", 0.0, 200.0, step=0.5, key="in_Fe")
            r1[3].number_input("Copper Cu (ppm)", 0.0, 50.0, step=0.05, key="in_Cu")
            r2 = st.columns(4)
            r2[0].number_input("Manganese Mn (ppm)", 0.0, 100.0, step=0.5, key="in_Mn")
            r2[1].number_input("Sulphur S (ppm)", 0.0, 200.0, step=0.5, key="in_S")
            r2[2].number_input("Organic carbon OC (%)", 0.0, 5.0, step=0.01, key="in_OC")
            r2[3].number_input("Salinity EC (dS/m)", 0.0, 20.0, step=0.05, key="in_EC")
        if PROFILE == "kaggle":
            st.selectbox("Compare my soil with a district average (West Bengal, from the reference paper)",
                         ["None"] + DISTRICTS, key="district")
        st.caption("These values do not change the crop model (trained on N, P, K, pH and weather); "
                   "they drive the soil-health check in Step 3.")

    bad = out_of_range(field_values(), ranges)
    if bad:
        note("⚠️ Outside what the model learned from: " + "; ".join(bad) +
             ". Results may be less reliable; double-check these entries.", "warn")
    nav(None, "Get crop recommendation →", 2)


# ================================================================== STEP 2 - CROP
def page_crop():
    st.markdown("## Step 2 · Which crop suits this field?")
    if bundle is None:
        st.error("The trained model isn't available yet.")
        st.markdown("Run these once in the project folder, then refresh:")
        st.code("pip install -r requirements.txt\npython train_model.py", language="bash")
        nav(1, None, None)
        return

    vals, cats, which = prediction_signature()
    with st.spinner("Analysing your field..."):
        probs = predict_probs(bundle, which, vals, cats)
    classes = [str(c) for c in bundle["label_encoder"].classes_]
    order = np.argsort(probs)[::-1]
    top = [(classes[i], float(probs[i]) * 100) for i in order[:5]]
    st.session_state.top3 = top[:3]

    sig = (vals, cats, which)
    if st.session_state.get("pred_sig") != sig:  # new inputs -> default to the best crop
        st.session_state.pred_sig = sig
        st.session_state.fert_crop = top[0][0] if top[0][0] in CROP_NUTRIENT_PROFILES else sorted(CROP_NUTRIENT_PROFILES)[0]

    msg, tone = confidence_tier(top[0][1], top[1][1])
    st.markdown(pill(msg, tone), unsafe_allow_html=True)
    st.write("")

    tags = ["BEST MATCH", "ALTERNATIVE", "BACKUP"]
    cols = st.columns([1.3, 1, 1])
    for col, (crop, pct), tag in zip(cols, top[:3], tags):
        info = CROP_NUTRIENT_PROFILES.get(crop, {})
        selected = st.session_state.fert_crop == crop
        with col, st.container(border=True):
            st.markdown(pill(tag, "ok" if tag == "BEST MATCH" else "mute"), unsafe_allow_html=True)
            st.markdown(f"### {crop.capitalize()}")
            st.metric("Model score", f"{pct:.1f}%")
            st.progress(min(1.0, pct / 100))
            if info:
                st.caption(f"Target yield ~{info['yield_q']} q/ha · {info['soil_pref']}")
            st.button("✓ Selected" if selected else "Select this crop", key=f"pick_{crop}",
                      on_click=choose_crop, args=(crop,), disabled=selected or crop not in CROP_NUTRIENT_PROFILES,
                      type="primary" if selected else "secondary", width="stretch")

    c1, c2 = st.columns([1, 1])
    with c1, st.container(border=True):
        st.markdown("### Why this crop?")
        chosen = st.session_state.fert_crop
        shap = selected_crop_explanation()
        if shap:
            s = pd.Series(shap)
            s = s.reindex(s.abs().sort_values(ascending=False).index)[:6][::-1]
            fig = go.Figure(go.Bar(x=s.values, y=[feature_label(i) for i in s.index], orientation="h",
                                   marker_color=["#047857" if v > 0 else "#DC2626" for v in s.values]))
            st.plotly_chart(style_fig(fig, 250), width="stretch")
            pos = [feature_label(i) for i, v in s[::-1].items() if v > 0][:3]
            st.caption(f"Green bars push the model toward **{chosen.capitalize()}**, red bars away. "
                       + (f"Strongest supporting signals: {', '.join(pos)}." if pos else ""))
        else:
            st.caption("A model explanation is unavailable for the selected crop.")
    with c2, st.container(border=True):
        st.markdown("### Top 5 crops")
        d = pd.DataFrame(top, columns=["Crop", "Model score (%)"])
        d["Crop"] = d["Crop"].str.capitalize()
        fig = px.bar(d, x="Model score (%)", y="Crop", orientation="h", text="Model score (%)",
                     color_discrete_sequence=["#047857"])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_xaxes(range=[0, 110], title="")
        st.plotly_chart(style_fig(fig, 250), width="stretch")

    nav(1, f"Plan fertilizer for {st.session_state.fert_crop.capitalize()} →", 3)


# ================================================================== shared plan computation
def fertilizer_soil():
    s = st.session_state
    factor_p, factor_k = (2.291, 1.205) if s.pk_basis == "Elemental P and K" else (1.0, 1.0)
    return {"N": s.in_N, "P": s.in_P * factor_p, "K": s.in_K * factor_k, "ph": s.in_ph}


def compute_plan():
    s = st.session_state
    area_ha = to_hectares(max(s.area, 0.01), s.area_unit)
    credit = rotation_verdict(s.prev_crop, s.fert_crop)["n_credit"]
    soil = fertilizer_soil()
    kw = dict(crop_name=s.fert_crop, soil_n=soil["N"], soil_p=soil["P"], soil_k=soil["K"], soil_ph=soil["ph"],
              cost_urea_50kg=s.p_urea, cost_dap_50kg=s.p_dap, cost_mop_50kg=s.p_mop, area_ha=area_ha,
              prev_crop_n_credit=credit)
    plan = calculate_fertilizer_schedule(fym_tons_per_ha=s.fym, **kw)
    base = calculate_fertilizer_schedule(fym_tons_per_ha=0.0, **kw)
    saving = max(0.0, base["unrounded_cost_inr"] - plan["unrounded_cost_inr"])
    return plan, saving, area_ha


# ================================================================== STEP 3 - FERTILIZER
def page_fertilizer():
    s = st.session_state
    st.markdown("## Step 3 · Your fertilizer plan")
    crops = sorted(CROP_NUTRIENT_PROFILES)
    if s.fert_crop not in crops:
        s.fert_crop = crops[0]

    with st.container(border=True):
        a, b, c, d = st.columns([1.2, 1, 0.8, 1.2])
        a.selectbox("Crop", crops, key="fert_crop", format_func=str.capitalize)
        b.number_input("Field size", 0.1, 1000.0, step=0.5, key="area")
        c.radio("Unit", ["Acre", "Hectare"], key="area_unit", horizontal=True)
        d.slider("Farmyard manure (t/ha)", 0.0, 15.0, step=0.5, key="fym",
                 help="Each tonne is credited with about 5 kg N, 2.5 kg P₂O₅ and 5 kg K₂O.")
        st.radio("How does your soil report express phosphorus and potassium?", ["P₂O₅ and K₂O", "Elemental P and K"],
                 key="pk_basis", horizontal=True, help="This converts the values for the fertilizer calculation. Crop ranking uses the original entries.")
        with st.expander("Local fertilizer prices (₹ per 50 kg bag)"):
            p1, p2, p3 = st.columns(3)
            p1.number_input("Urea", 100.0, 1000.0, step=5.0, key="p_urea")
            p2.number_input("DAP", 500.0, 3000.0, step=10.0, key="p_dap")
            p3.number_input("MOP", 500.0, 3500.0, step=10.0, key="p_mop")
        e1, e2 = st.columns([1, 2])
        e1.selectbox("Last season's crop", ["none"] + crops, key="prev_crop",
                     format_func=lambda c: "First crop / unknown" if c == "none" else c.capitalize())
        v = rotation_verdict(s.prev_crop, s.fert_crop)
        with e2:
            st.write("")
            note(v["msg"], "" if v["tone"] != "warn" else "warn")
        info = CROP_INFO[s.fert_crop]
        with st.expander("Profit assumptions (editable)"):
            if s.econ_crop != s.fert_crop:  # new crop -> load its default price/cost
                s.price_q, s.other_cost_acre, s.econ_crop = info["price"], info["other_cost_acre"], s.fert_crop
            q1, q2, q3 = st.columns(3)
            q1.number_input("Expected price (₹ per quintal)", 100.0, 100000.0, step=50.0, key="price_q")
            q2.number_input("Other costs (₹ per acre)", 0.0, 500000.0, step=500.0, key="other_cost_acre",
                            help="Seed, labour, irrigation, pesticide, machinery (everything except fertilizer).")
            q3.slider("Yield achieved (% of target)", 40, 110, key="yield_pct")
            st.caption(f"Price basis: {info['price_src']}. Replace with your local mandi rate and your own costs.")

    plan, saving, area_ha = compute_plan()
    prices = {"Urea": s.p_urea, "DAP": s.p_dap, "MOP": s.p_mop}
    total_bags = sum(plan["bags_50kg"].values())

    m = st.columns(4)
    m[0].metric("Total fertilizer cost", inr(plan["total_cost_inr"]))
    m[1].metric("Per acre", inr(plan["total_cost_inr"] / (area_ha / 0.404686)))
    m[2].metric("Bags to buy", f"{total_bags}")
    m[3].metric("Fertilizer value offset", inr(saving), help="Estimated from the kilograms needed before rounding to whole bags.")

    cols = st.columns(3)
    meta = {"Urea": ("Nitrogen", "46% N"), "DAP": ("Phosphate + N", "18-46-0"), "MOP": ("Potash", "60% K₂O")}
    for col, k in zip(cols, ("Urea", "DAP", "MOP")):
        n = plan["bags_50kg"][k]
        with col, st.container(border=True):
            st.markdown(pill(meta[k][0].upper(), "ok" if n else "mute"), unsafe_allow_html=True)
            st.markdown(f"### {k} · {meta[k][1]}")
            if n:
                st.metric("Buy", f"{n} bag{'s' if n != 1 else ''}", f"{plan['commercial_fertilizers_kg'][k]:g} kg needed", delta_color="off")
                st.caption(f"Cost {inr(plan['cost_breakdown_inr'][k])}")
            else:
                st.metric("Buy", "Not needed")
                st.caption("Soil + manure already cover this nutrient.")

    c1, c2 = st.columns([1.1, 1])
    with c1, st.container(border=True):
        st.markdown("### Where each nutrient comes from (kg/ha)")
        bal = plan["nutrient_balance_kg_ha"]
        nutrients = list(bal)
        fig = go.Figure()
        for key, name, colr in (("soil", "Soil", "#3B82F6"), ("fym", "Manure", "#D97706"), ("rotation", "Previous crop", "#8B5CF6"), ("fertilizer", "Fertilizer", "#047857")):
            fig.add_bar(x=nutrients, y=[bal[n][key] for n in nutrients], name=name, marker_color=colr)
        fig.add_trace(go.Scatter(x=nutrients, y=[bal[n]["demand"] for n in nutrients], mode="markers", name="Crop needs",
                                 marker=dict(symbol="diamond", size=13, color="#153B35")))
        fig.update_layout(barmode="stack")
        fig.update_yaxes(gridcolor="#E2E8F0")
        st.plotly_chart(style_fig(fig, 290), width="stretch")
        st.caption("Stacked bars should reach the diamond (what the crop needs).")
    with c2, st.container(border=True):
        st.markdown("### Example application schedule")
        st.caption("Generic split. Confirm growth stages and timing for the selected crop locally.")
        for i, (stage, v) in enumerate(plan["split_schedule"].items(), 1):
            st.markdown(f"**{i}. {stage}**")
            st.markdown(f"Urea `{v['Urea (kg)']} kg` · DAP `{v['DAP (kg)']} kg` · MOP `{v['MOP (kg)']} kg`")
            st.caption(v["Timing"])

    if s.use_micro or (PROFILE == "kaggle" and s.district != "None") or (PROFILE == "mh" and regional_df is not None):
        st.markdown("### 🧫 Soil health check")
        with st.container(border=True):
            if s.use_micro:
                rows = assess_soil({k: s[f"in_{k}"] for k in MICRO_DEFAULTS})
                st.dataframe(pd.DataFrame([{"Parameter": r["label"], "Your value": f"{r['value']:g} {r['unit']}".strip(),
                                            "Reference": r["limit"], "Status": r["status"]} for r in rows]),
                             hide_index=True, width="stretch")
                flagged = [r for r in rows if r["tone"] == "warn"]
                if flagged:
                    for r in flagged:
                        note(f"🧪 **{r['label']} - {r['status']}.** {r['remedy']}", "warn")
                        st.write("")
                    st.caption("Typical corrective doses; confirm with your local soil-testing lab.")
                else:
                    st.success("All checked micronutrients, organic carbon and salinity are in an acceptable range.")
            if PROFILE == "mh" and regional_df is not None:
                mh_rows = dataset_district_rows(regional_df, s.in_district, soil_panel())
                if mh_rows:
                    st.markdown(f"**Your soil vs {s.in_district} records in the regional dataset**")
                    st.dataframe(pd.DataFrame(mh_rows), hide_index=True, width="stretch")
                    st.caption("Medians of the dataset's records for this district; N-P-K compared exactly as entered.")
            if PROFILE == "kaggle" and s.district != "None":
                cmp_rows = compare_to_district(soil_panel(), s.district)
                if cmp_rows:
                    st.markdown(f"**Your soil vs {s.district} district median**")
                    st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")
                    st.caption("District medians from the reference paper's Table S2 (medians used because the table "
                               "contains implausible extreme values). N-P-K are compared exactly as you entered them.")

    econ = estimate_profit(plan, area_ha, s.price_q, s.other_cost_acre, s.yield_pct)
    st.markdown("### 💰 Profit estimate")
    with st.container(border=True):
        m = st.columns(5)
        m[0].metric("Expected harvest", f"{econ['harvest_q']:.1f} q")
        m[1].metric("Gross income", inr(econ["gross"]))
        m[2].metric("Total cost", inr(econ["total"]), f"Fertilizer {inr(econ['fert'])}", delta_color="off")
        m[3].metric("Net profit", inr(econ["net"]), f"{econ['roi_pct']:+.0f}% return")
        m[4].metric("Income per ₹1 fertilizer", f"₹{econ['gross_per_fert_rupee']:.0f}" if econ["gross_per_fert_rupee"] else "-")
        st.caption("If the price moves: " + " · ".join(f"{k} → {inr(x)}" for k, x in econ["sensitivity"].items())
                   + " net profit. Excludes land lease and family labour.")
        if CROP_INFO[s.fert_crop]["price_src"].startswith("Indicative"):
            note("This crop has no government support price, so the default price and costs are rough indicative values. "
                 "Please enter your local mandi price.", "warn")

    st.markdown("### 🔄 Rotation planner")
    with st.container(border=True):
        st.selectbox("Next planting season", ["Any season", "Kharif", "Rabi", "Zaid", "Summer"], key="next_season")
        nxt = next_crops(s.fert_crop, season=s.next_season)
        seq = rotation_sequence(s.fert_crop, next_season=s.next_season)
        if nxt["crops"]:
            st.markdown("Example rotation: " + " → ".join(f"**{c.capitalize()}**" for c in seq))
            st.dataframe(pd.DataFrame([{"Next crop": c.capitalize(), "Season": CROP_INFO[c]["season"],
                                        "N credit it gets (kg/ha)": nxt["n_credit"]} for c in nxt["crops"]]),
                         hide_index=True, width="stretch")
        st.caption(nxt["reason"])
        if nxt["crops"]:
            st.caption("Check each crop's local planting window and water requirements before choosing a sequence.")
        elif CROP_INFO[s.fert_crop]["group"] != "perennial":
            st.caption("No crop in the rotation rules matches that season.")

    for n in plan["advisory_notes"]:
        note("🌱 " + n)
        st.write("")

    ref = regional_reference(regional_df, s.fert_crop)
    if ref:
        with st.expander(f"📍 Regional reference: what Maharashtra advisories list for {s.fert_crop.capitalize()}"):
            st.dataframe(ref["table"], hide_index=True, width="stretch")
            st.caption(f"From {ref['records']} records ({ref['districts']}). A reference of common local practice, "
                       "not a prediction for your soil; fertilizer labels in this dataset are not determined by soil values.")
            st.markdown(f"[▶ Watch the practical tutorial for this crop]({ref['link']})")

    nav(2, "Create my report →", 4)


# ================================================================== STEP 4 - REPORT
def page_report():
    s = st.session_state
    plan, saving, area_ha = compute_plan()
    prices = {"Urea": s.p_urea, "DAP": s.p_dap, "MOP": s.p_mop}
    st.markdown("## Step 4 · Your field plan")

    with st.container(border=True):
        m = st.columns(4)
        m[0].metric("Crop", plan["crop"])
        m[1].metric("Field", f"{s.area:g} {s.area_unit.lower()}")
        m[2].metric("Target yield", f"{plan['target_yield_q_ha']} q/ha")
        m[3].metric("Fertilizer cost", inr(plan["total_cost_inr"]))

    c1, c2 = st.columns([1.2, 1])
    with c1, st.container(border=True):
        st.markdown("### Shopping list")
        st.dataframe(shopping_frame(plan, prices), hide_index=True, width="stretch")
        st.markdown("### Application schedule")
        st.dataframe(schedule_frame(plan), hide_index=True, width="stretch")
    with c2, st.container(border=True):
        st.markdown("### Cost split")
        cost_df = pd.DataFrame({"Fertilizer": list(plan["cost_breakdown_inr"]), "Cost": list(plan["cost_breakdown_inr"].values())})
        if cost_df["Cost"].sum() > 0:
            fig = px.pie(cost_df, values="Cost", names="Fertilizer", hole=0.45,
                         color_discrete_sequence=["#047857", "#3B82F6", "#D97706"])
            st.plotly_chart(style_fig(fig, 270), width="stretch")
        else:
            st.caption("No fertilizer purchase needed for this field.")

    econ = estimate_profit(plan, area_ha, s.price_q, s.other_cost_acre, s.yield_pct)
    econ.update(price_q=s.price_q, price_src=CROP_INFO[s.fert_crop]["price_src"], yield_pct=s.yield_pct)
    verdict = rotation_verdict(s.prev_crop, s.fert_crop)
    sequence = rotation_sequence(s.fert_crop, next_season=s.next_season)
    with st.container(border=True):
        st.markdown("### 💰 Which crop pays best on this field?")
        cand = list(dict.fromkeys([s.fert_crop] + [c for c, _ in (s.get("top3") or [])]))
        rows = compare_crops(cand, fertilizer_soil(), area_ha, s.fym, prices,
                             s.prev_crop, s.yield_pct, overrides={s.fert_crop: (s.price_q, s.other_cost_acre)})
        if len(rows) > 1:
            cdf = pd.DataFrame({"Crop": [r["crop"].capitalize() for r in rows], "Net profit (₹)": [r["net"] for r in rows],
                                "Return on cost (%)": [round(r["roi"]) for r in rows],
                                "Price basis": [r["src"] for r in rows]})
            fig = px.bar(cdf, x="Net profit (₹)", y="Crop", orientation="h", text="Net profit (₹)",
                         color_discrete_sequence=["#047857"])
            fig.update_traces(texttemplate="₹%{x:,.0f}", textposition="outside")
            fig.update_yaxes(autorange="reversed", title="")
            st.plotly_chart(style_fig(fig, 220), width="stretch")
            st.dataframe(cdf, hide_index=True, width="stretch")
            st.caption("Net profit is per crop cycle. Crop cycles can differ in length. "
                       "Crop prices and cultivation costs use defaults except for your edits to the selected crop.")
        else:
            st.caption("Open Step 2 first to compare against the top recommended crops.")
        st.markdown(f"**🔄 Rotation:** {verdict['msg']}  \nSuggested sequence: "
                    + " → ".join(f"**{c.capitalize()}**" for c in sequence))

    ctx = dict(explanation=selected_crop_explanation(), pk_basis=s.pk_basis,
               soil_health=assess_soil({k: s[f"in_{k}"] for k in MICRO_DEFAULTS}) if s.use_micro else None, econ=econ, rotation=dict(prev=s.prev_crop.capitalize() if s.prev_crop != "none" else "not specified",
                                        msg=verdict["msg"], sequence=sequence, next_season=s.next_season),
               plan=plan, soil={"N": s.in_N, "P": s.in_P, "K": s.in_K, "ph": s.in_ph},
               climate={"temperature": s.in_temperature, "rainfall": s.in_rainfall,
                        **({"humidity": s.in_humidity} if "humidity" in RAW_COLS else {})},
               location=(f"{s.in_district} district, {s.in_soil_color} soil" if PROFILE == "mh" else None),
               area_text=f"{s.area:g} {s.area_unit.lower()} ({area_ha:.2f} ha)", top3=s.get("top3"),
               fym_tons=s.fym, fym_saving=saving)
    d1, d2, _ = st.columns([1, 1, 1.4])
    d1.download_button("⬇ Download report (.md)", build_report_md(ctx), "field_plan.md", "text/markdown", type="primary")
    d2.download_button("⬇ Shopping list (.csv)", shopping_frame(plan, prices).to_csv(index=False), "shopping_list.csv", "text/csv")

    with st.expander("🔬 Technical evaluation (for reviewers)"):
        head = benchmark_headline(bench_df)
        if bundle is not None and "cv_accuracy" in bundle:
            st.metric(f"Measured {'group-aware ' if bundle.get('cv_grouped') else ''}5-fold CV accuracy (CatBoost + SSA)", f"{bundle['cv_accuracy'] * 100:.2f}%",
                      f"Macro-F1 {bundle.get('cv_macro_f1', 0):.4f}", delta_color="off")
        if head:
            t = st.columns(4)
            t[0].metric("Benchmark test accuracy", f"{head['acc']:.2f}%",
                        f"{head['acc_delta']:+.2f} pts vs grid search" if "acc_delta" in head else None)
            t[1].metric("Macro F1", f"{head['f1']:.4f}")
            t[2].metric("Tuning time", f"{head['time']:.1f}s", f"{head['speedup']:.1f}x faster" if "speedup" in head else None)
            t[3].metric("Estimated CO₂eq", f"{head['co2']:.3f} g", f"{-head['co2_cut']:+.0f}%" if "co2_cut" in head else None, delta_color="inverse")
            st.caption("Saved single-split benchmark. Tuning time was measured. Energy and CO₂ estimates use assumed power and grid intensity.")
            cols = [c for c in ["Model Strategy", "Test Accuracy (%)", "Macro F1", "Overfit Gap", "Optimization Time (s)", "CO2eq (g)"] if c in bench_df]
            st.dataframe(bench_df[cols], hide_index=True, width="stretch")
        else:
            st.caption("No benchmark file yet. Run `python run_hybrid_benchmark.py`.")
        for img in ("optimization_comparison.png", "feature_importance.png"):
            p = os.path.join("outputs", img)
            if os.path.exists(p):
                st.image(p)

    nav(3, None, None)
    st.caption("Advisory estimate only. Confirm with your local agriculture office or soil-testing lab before buying inputs.")


if st.session_state.step > 2 and st.session_state.get("pred_sig") != prediction_signature():
    go_to(2)
    st.rerun()

{1: page_field, 2: page_crop, 3: page_fertilizer, 4: page_report}[st.session_state.step]()
