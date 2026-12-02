

from datetime import date
from typing import Dict, List, Optional, Tuple

import pandas as pd

RAW_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Typical range of the public crop-recommendation training data; used only if data/ is missing.
DEFAULT_RANGES = {
    "N": (0.0, 140.0), "P": (5.0, 145.0), "K": (5.0, 205.0),
    "temperature": (8.0, 44.0), "humidity": (14.0, 100.0),
    "ph": (3.5, 9.9), "rainfall": (20.0, 300.0),
}

FEATURE_LABELS = {
    "N": "Nitrogen", "P": "Phosphorus", "K": "Potassium", "temperature": "Temperature",
    "humidity": "Humidity", "ph": "Soil pH", "rainfall": "Rainfall",
    "NP_ratio": "N:P balance", "NK_ratio": "N:K balance", "PK_ratio": "P:K balance",
    "temp_humidity_index": "Warm-humid index", "ph_deviation": "pH distance from neutral",
}

ACRE_IN_HA = 0.404686

PROFILE_RANGES = {  # fallback input ranges when the training CSV is not present
    "kaggle": DEFAULT_RANGES,
    "mh": {"N": (20.0, 150.0), "P": (10.0, 90.0), "K": (5.0, 150.0), "temperature": (10.0, 40.0),
           "ph": (5.5, 8.5), "rainfall": (300.0, 1700.0)},
}


def feature_label(name: str) -> str:
    """Readable name for a model feature, including one-hot district / soil-colour columns."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("district_"):
        return "District: " + name[9:].replace("_", " ")
    if name.startswith("soil_color_"):
        return "Soil colour: " + name[11:].replace("_", " ")
    return name.replace("_", " ")


def dataset_district_rows(df, district: str, values: Dict[str, float]):
    """Your N-P-K-pH vs the median of the dataset's records for the same district."""
    cols = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium", "ph": "pH"}
    sub = df[df["District_Name"].astype(str).str.strip().str.lower() == district.strip().lower()]
    if sub.empty:
        return None
    rows = []
    for k, c in cols.items():
        med = float(sub[c].median())
        diff = (values[k] - med) / med * 100 if med else 0.0
        rows.append({"Parameter": FEATURE_LABELS[k], "Your soil": round(float(values[k]), 2),
                     f"{district} median": med, "Difference": f"{diff:+.0f}%"})
    return rows


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same formulas as train_model.engineer_features (fallback if train_model can't be imported)."""
    d = df.copy()
    eps = 1e-5
    d["NP_ratio"] = d["N"] / (d["P"] + eps)
    d["NK_ratio"] = d["N"] / (d["K"] + eps)
    d["PK_ratio"] = d["P"] / (d["K"] + eps)
    if "humidity" in d.columns:  # absent in the Maharashtra dataset
        d["temp_humidity_index"] = d["temperature"] * (d["humidity"] / 100.0)
    d["ph_deviation"] = (d["ph"] - 6.5).abs()
    return d


def inr(x: float) -> str:
    """Format rupees with Indian digit grouping, e.g. 1234567 -> ₹12,34,567."""
    s = f"{abs(round(x)):d}"
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts + [tail])
    return ("-₹" if x < 0 else "₹") + s


def to_hectares(area: float, unit: str) -> float:
    return area * ACRE_IN_HA if unit.lower().startswith("acre") else area


def ph_status(ph: float) -> Tuple[str, str]:
    """Returns (label, tone) where tone is ok / warn."""
    if ph < 5.8:
        return "Acidic - lime recommended", "warn"
    if ph > 8.0:
        return "Alkaline - gypsum/compost recommended", "warn"
    if 6.0 <= ph <= 7.5:
        return "Ideal range", "ok"
    return "Slightly off-neutral", "ok"


def rain_status(mm: float, annual: bool = False) -> str:
    hi, mid = (1200, 700) if annual else (180, 90)
    return "High rainfall" if mm > hi else ("Moderate rainfall" if mm > mid else "Dry / semi-arid")


def confidence_tier(top_pct: float, second_pct: float) -> Tuple[str, str]:
    """Plain-language reliability message for the primary recommendation."""
    if top_pct >= 85:
        return "High confidence", "ok"
    if top_pct - second_pct < 10:
        return "Close model scores - compare the top options", "warn"
    if top_pct >= 60:
        return "Moderate confidence - the runner-up is also worth considering", "warn"
    return "Low model confidence - compare the top options", "warn"


def out_of_range(values: Dict[str, float], ranges: Dict[str, Tuple[float, float]]) -> List[str]:
    """Names of inputs outside the range the model was trained on."""
    bad = []
    for k, v in values.items():
        lo, hi = ranges.get(k, DEFAULT_RANGES[k])
        if v < lo or v > hi:
            bad.append(f"{FEATURE_LABELS[k]} ({v:g}; model saw {lo:g}-{hi:g})")
    return bad


def benchmark_headline(df: Optional[pd.DataFrame]) -> Optional[Dict[str, float]]:
    """Headline numbers computed from the benchmark CSV itself (never hard-coded)."""
    if df is None or df.empty:
        return None
    prop = df[df["Category"] == "Proposed Model"]
    grid = df[df["Optimizer"] == "Grid Search"]
    if prop.empty:
        return None
    p = prop.iloc[0]
    out = {"acc": float(p["Test Accuracy (%)"]), "f1": float(p["Macro F1"]),
           "time": float(p["Optimization Time (s)"]), "co2": float(p["CO2eq (g)"])}
    if not grid.empty:
        g = grid.iloc[0]
        out.update(acc_delta=out["acc"] - float(g["Test Accuracy (%)"]),
                   speedup=float(g["Optimization Time (s)"]) / max(out["time"], 1e-9),
                   co2_cut=100.0 * (1 - out["co2"] / max(float(g["CO2eq (g)"]), 1e-9)))
    return out


def schedule_frame(plan: dict) -> pd.DataFrame:
    rows = []
    for stage, v in plan["split_schedule"].items():
        rows.append({"Stage": stage, "Urea (kg)": v["Urea (kg)"], "DAP (kg)": v["DAP (kg)"],
                     "MOP (kg)": v["MOP (kg)"], "How to apply": v["Timing"]})
    return pd.DataFrame(rows)


def shopping_frame(plan: dict, prices: Dict[str, float]) -> pd.DataFrame:
    names = {"Urea": "Urea (46% N)", "DAP": "DAP (18-46-0)", "MOP": "MOP (60% K2O)"}
    rows = []
    for k in ("Urea", "DAP", "MOP"):
        rows.append({"Fertilizer": names[k], "Needed (kg)": plan["commercial_fertilizers_kg"][k],
                     "Bags (50 kg)": plan["bags_50kg"][k], "Price / bag (INR)": prices[k],
                     "Cost (INR)": plan["cost_breakdown_inr"][k]})
    return pd.DataFrame(rows)


def build_report_md(ctx: dict) -> str:
    """Plain Markdown field report the farmer can save, print or share."""
    plan, soil, clim = ctx["plan"], ctx["soil"], ctx["climate"]
    L = [f"# AgriDecision Pro - Field Plan ({date.today():%d %b %Y})", "",
         "## Field", f"- Area: {ctx['area_text']}",
         f"- Soil test: N {soil['N']:g}, P {soil['P']:g}, K {soil['K']:g} kg/ha, pH {soil['ph']:g}",
         f"- Climate: {clim['temperature']:g} C" + (f", {clim['humidity']:g}% humidity" if "humidity" in clim else "")
         + f", {clim['rainfall']:g} mm rainfall"]
    if ctx.get("location"):
        L.append(f"- Location: {ctx['location']}")
    if ctx.get("pk_basis"):
        L.append(f"- Soil report nutrient basis used for fertilizer: {ctx['pk_basis']}")
    L.append("")
    L += ["## Crop", f"- Selected crop: **{plan['crop']}** (target yield ~{plan['target_yield_q_ha']} q/ha)"]
    if ctx.get("top3"):
        L.append("- Model ranking: " + ", ".join(f"{c.capitalize()} {p:.1f}%" for c, p in ctx["top3"]))
    explanation = ctx.get("explanation")
    if explanation:
        L += ["", "### Why the model scored this crop as it did"]
        for feature, value in sorted(explanation.items(), key=lambda item: -abs(item[1]))[:6]:
            if value:
                L.append(f"- {feature_label(feature)} {'raised' if value > 0 else 'lowered'} the crop's model score.")
    L += ["", "## Fertilizer shopping list (50 kg bags)"]
    for k, n in plan["bags_50kg"].items():
        L.append(f"- {k}: {n} bag{'s' if n != 1 else ''} ({plan['commercial_fertilizers_kg'][k]:g} kg) - {inr(plan['cost_breakdown_inr'][k])}")
    L += ["", f"**Total: {inr(plan['total_cost_inr'])}** ({inr(plan['cost_per_ha_inr'])} per hectare)"]
    if ctx.get("fym_tons", 0) > 0:
        L.append(f"Farmyard manure {ctx['fym_tons']:g} t/ha cuts chemical fertilizer worth about {inr(ctx['fym_saving'])}.")
    L += ["", "## Example application schedule (kg for the whole field)",
          "Confirm growth stages and timing for the selected crop locally.", "",
          "| Stage | Urea | DAP | MOP | How |", "|---|---|---|---|---|"]
    for stage, v in plan["split_schedule"].items():
        L.append(f"| {stage} | {v['Urea (kg)']} | {v['DAP (kg)']} | {v['MOP (kg)']} | {v['Timing']} |")
    e = ctx.get("econ")
    if e:
        L += ["", "## Profit estimate",
              f"- Expected harvest: {e['harvest_q']:.1f} q ({e['yield_pct']:g}% of target yield) at {inr(e['price_q'])}/q [{e['price_src']}]",
              f"- Gross income: {inr(e['gross'])}",
              f"- Costs: fertilizer {inr(e['fert'])} + other {inr(e['other'])} = {inr(e['total'])}",
              f"- **Net profit: {inr(e['net'])}** ({e['roi_pct']:.0f}% return on cost)",
              "- Estimate only: excludes land lease and family labour; prices and other costs are editable assumptions."]
    r = ctx.get("rotation")
    if r:
        L += ["", "## Crop rotation", f"- Last season: {r['prev']} - {r['msg']}",
              "- Example sequence: " + " -> ".join(c.capitalize() for c in r["sequence"])]
        if r.get("next_season"):
            L.append(f"- Next planting season filter: {r['next_season']}")
    sh = ctx.get("soil_health")
    if sh:
        L += ["", "## Soil health (micronutrients, organic carbon, salinity)"]
        for r in sh:
            line = f"- {r['label']}: {r['value']:g} {r['unit']} - {r['status']}"
            L.append(line + (f". {r['remedy']}" if r["tone"] == "warn" and r["remedy"] else ""))
    if plan["advisory_notes"]:
        L += ["", "## Soil health notes"] + [f"- {n}" for n in plan["advisory_notes"]]
    L += ["", "---", "*Advisory estimate from ICAR-style nutrient norms and a machine-learning model. "
          "Confirm with your local agriculture office or soil-testing lab before buying inputs.*"]
    return "\n".join(L)


# Crop names in the Maharashtra advisory dataset -> names used by the crop model
REGIONAL_ALIASES = {"tur": "pigeonpeas", "moong": "mungbean", "urad": "blackgram", "gram": "chickpea", "masoor": "lentil"}


def regional_reference(df: Optional[pd.DataFrame], crop: str, top: int = 4) -> Optional[Dict]:
    """
    Which fertilizers Maharashtra advisory records list for this crop (share of records) and the
    most-used tutorial link. A frequency REFERENCE only: the labels are not predictable from
    soil values (a classifier scores ~ majority baseline), so they are never presented as a prediction.
    """
    if df is None or df.empty:
        return None
    crop = crop.lower().strip()
    names = df["Crop"].str.lower().str.strip()
    mapped = names.map(lambda c: REGIONAL_ALIASES.get(c, c))
    sub = df[mapped == crop]
    if sub.empty:
        return None
    share = (sub["Fertilizer"].value_counts(normalize=True) * 100).head(top).round(1)
    link = sub["Link"].value_counts().index[0]
    return {"table": pd.DataFrame({"Fertilizer": share.index, "Share of records (%)": share.values}),
            "records": len(sub), "districts": ", ".join(sorted(sub["District_Name"].unique())), "link": link}
