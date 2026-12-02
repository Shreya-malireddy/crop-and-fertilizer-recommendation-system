"""
fertilizer_engine.py - Practical Commercial Fertilizer & Agronomic Advisory Engine
==================================================================================
Converts elemental nutrient requirements and soil test values into:
1. Standard commercial 50kg fertilizer bags (Urea 46% N, DAP 18:46, MOP 60% K2O)
2. Farmyard Manure (FYM) organic reduction credit (sustainable agriculture)
3. 3-Stage growth split application schedule (Basal, Vegetative, Flowering)
4. Total estimated seasonal input cost in Indian Rupees (INR)
5. Plain-language agronomic explanation for the farmer
6. Field-size scaling (area in hectares) and a per-nutrient supply balance for charts
"""

import math
from typing import Dict, Any

# Typical recommended nutrient requirements (kg/ha) for 29 crops (22 original + 7 added for the Maharashtra dataset:
# sugarcane, wheat, jowar, groundnut, ginger, turmeric, soybean - indicative state-university/ICAR-style doses;
# confirm with your local agriculture office)
# [N_req, P2O5_req, K2O_req, target_yield_q_ha]
CROP_NUTRIENT_PROFILES = {
    "rice":        {"N": 100, "P": 50, "K": 50,  "yield_q": 45, "soil_pref": "Clayey/Loamy, pH 5.5-7.0, High water"},
    "maize":       {"N": 120, "P": 60, "K": 40,  "yield_q": 50, "soil_pref": "Well-drained loam, pH 6.0-7.5"},
    "chickpea":    {"N": 20,  "P": 50, "K": 20,  "yield_q": 20, "soil_pref": "Sandy loam, pH 6.0-8.0, Fixes own N"},
    "kidneybeans": {"N": 30,  "P": 60, "K": 30,  "yield_q": 18, "soil_pref": "Deep fertile loam, pH 5.5-6.5"},
    "pigeonpeas":  {"N": 25,  "P": 50, "K": 20,  "yield_q": 22, "soil_pref": "Well-drained medium-heavy loam"},
    "mothbeans":   {"N": 15,  "P": 40, "K": 15,  "yield_q": 12, "soil_pref": "Sandy/arid soil, highly drought-tolerant"},
    "mungbean":    {"N": 20,  "P": 40, "K": 20,  "yield_q": 15, "soil_pref": "Fertile loam, pH 6.2-7.2"},
    "blackgram":   {"N": 20,  "P": 40, "K": 20,  "yield_q": 14, "soil_pref": "Medium-to-heavy soil, good water retention"},
    "lentil":      {"N": 20,  "P": 40, "K": 20,  "yield_q": 16, "soil_pref": "Light loam to clay loam, pH 6.0-7.5"},
    "pomegranate": {"N": 250, "P": 125,"K": 250, "yield_q": 120,"soil_pref": "Deep loamy soil, tolerant to slight salinity"},
    "banana":      {"N": 200, "P": 60, "K": 300, "yield_q": 350,"soil_pref": "Rich alluvial/loam, heavy potassium feeder"},
    "mango":       {"N": 150, "P": 50, "K": 150, "yield_q": 100,"soil_pref": "Deep well-drained alluvial, pH 5.5-7.5"},
    "grapes":      {"N": 120, "P": 80, "K": 200, "yield_q": 220,"soil_pref": "Sandy loam, sensitive to salinity"},
    "watermelon":  {"N": 80,  "P": 50, "K": 50,  "yield_q": 250,"soil_pref": "Sandy loam, warm temperature"},
    "muskmelon":   {"N": 80,  "P": 50, "K": 50,  "yield_q": 180,"soil_pref": "Well-drained sandy loam, sunny climate"},
    "apple":       {"N": 100, "P": 50, "K": 100, "yield_q": 150,"soil_pref": "Loamy soil, cool climate, pH 5.5-6.5"},
    "orange":      {"N": 120, "P": 60, "K": 120, "yield_q": 180,"soil_pref": "Well-drained sandy loam, sub-tropical"},
    "papaya":      {"N": 200, "P": 200,"K": 250, "yield_q": 400,"soil_pref": "Rich loam with good drainage, pH 6.0-6.8"},
    "coconut":     {"N": 100, "P": 50, "K": 150, "yield_q": 80, "soil_pref": "Coastal sandy/alluvial loam"},
    "cotton":      {"N": 120, "P": 60, "K": 60,  "yield_q": 25, "soil_pref": "Deep black soils (Vertisols), high retention"},
    "jute":        {"N": 60,  "P": 30, "K": 30,  "yield_q": 30, "soil_pref": "New alluvial sandy loam, high humidity"},
    "sugarcane":   {"N": 250, "P": 115,"K": 115, "yield_q": 900,"soil_pref": "Deep well-drained loam / black soil, high water need"},
    "wheat":       {"N": 120, "P": 60, "K": 40,  "yield_q": 45, "soil_pref": "Well-drained loam to clay loam, pH 6.0-7.5, cool season"},
    "jowar":       {"N": 80,  "P": 40, "K": 40,  "yield_q": 28, "soil_pref": "Medium-deep black soil, drought-tolerant"},
    "groundnut":   {"N": 25,  "P": 50, "K": 75,  "yield_q": 20, "soil_pref": "Light sandy loam, well-drained, pH 6.0-7.0"},
    "ginger":      {"N": 75,  "P": 50, "K": 50,  "yield_q": 200,"soil_pref": "Rich well-drained loam, high organic matter, shade/humidity"},
    "turmeric":    {"N": 120, "P": 60, "K": 120, "yield_q": 250,"soil_pref": "Deep friable loam, well-drained, high organic matter"},
    "soybean":     {"N": 30,  "P": 60, "K": 40,  "yield_q": 22, "soil_pref": "Well-drained medium black / loam soil, pH 6.0-7.0"},
    "coffee":      {"N": 140, "P": 90, "K": 120, "yield_q": 15, "soil_pref": "Rich organic forest soil, shaded hills, pH 6.0-6.5"}
}

def calculate_fertilizer_schedule(
    crop_name: str,
    soil_n: float,
    soil_p: float,
    soil_k: float,
    soil_ph: float,
    fym_tons_per_ha: float = 0.0,
    cost_urea_50kg: float = 267.0,
    cost_dap_50kg: float = 1350.0,
    cost_mop_50kg: float = 1700.0,
    area_ha: float = 1.0,
    prev_crop_n_credit: float = 0.0,
) -> Dict[str, Any]:
    """
    Computes commercial fertilizer bags, growth stage split schedule, and costs.

    Nutrient maths is done per hectare; quantities, bags and cost in the result are
    for the whole field (per-hectare values are returned alongside). With the default
    area_ha=1.0 the output is identical to the original single-hectare behaviour.
    Soil inputs are kg/ha as N, P2O5 and K2O, respectively.
    """
    if area_ha <= 0:
        raise ValueError("area_ha must be greater than zero")

    crop = crop_name.lower().strip()
    profile_found = crop in CROP_NUTRIENT_PROFILES
    profile = CROP_NUTRIENT_PROFILES.get(crop, {"N": 100, "P": 50, "K": 50, "yield_q": 30, "soil_pref": "Standard loam"})

    # 1. Base crop nutrient requirement (kg/ha)
    req_n, req_p, req_k = profile["N"], profile["P"], profile["K"]

    # 2. Native soil supply (approx 35-40% of soil test value available in current season)
    soil_avail_n = soil_n * 0.35
    soil_avail_p = soil_p * 0.40
    soil_avail_k = soil_k * 0.35

    # 3. Organic manure (FYM) credit (approx 5 kg N, 2.5 kg P, 5 kg K per tonne)
    fym_n = fym_tons_per_ha * 5.0
    fym_p = fym_tons_per_ha * 2.5
    fym_k = fym_tons_per_ha * 5.0

    # 4. Net deficit to be supplied by chemical fertilizers (kg/ha)
    net_n = max(0.0, req_n - soil_avail_n - fym_n - prev_crop_n_credit)
    net_p = max(0.0, req_p - soil_avail_p - fym_p)
    net_k = max(0.0, req_k - soil_avail_k - fym_k)

    # 5. Commercial fertilizer conversion (kg/ha)
    dap_ha = net_p / 0.46                       # DAP (18-46-0) satisfies P first
    n_from_dap = dap_ha * 0.18
    urea_ha = max(0.0, net_n - n_from_dap) / 0.46   # remaining N from Urea (46% N)
    mop_ha = net_k / 0.60                       # MOP (60% K2O)

    # 6. Whole-field quantities and commercial 50 kg bags (ceiling count)
    urea_kg, dap_kg, mop_kg = urea_ha * area_ha, dap_ha * area_ha, mop_ha * area_ha
    bags_urea = math.ceil(urea_kg / 50.0) if urea_kg > 0 else 0
    bags_dap = math.ceil(dap_kg / 50.0) if dap_kg > 0 else 0
    bags_mop = math.ceil(mop_kg / 50.0) if mop_kg > 0 else 0

    # 7. Cost in INR (bag-rounded = what the farmer actually pays; unrounded = for fair comparisons)
    cost_breakdown = {
        "Urea": bags_urea * cost_urea_50kg,
        "DAP": bags_dap * cost_dap_50kg,
        "MOP": bags_mop * cost_mop_50kg,
    }
    total_cost = sum(cost_breakdown.values())
    unrounded_cost = (urea_kg / 50.0) * cost_urea_50kg + (dap_kg / 50.0) * cost_dap_50kg + (mop_kg / 50.0) * cost_mop_50kg

    # 8. Split application schedule (field totals, kg)
    # Basal: 50% Urea + 100% DAP + 50% MOP | Vegetative: 25% Urea | Flowering: 25% Urea + 50% MOP
    split_schedule = {
        "Basal (At Sowing / Planting)": {
            "Urea (kg)": round(0.50 * urea_kg, 1),
            "DAP (kg)": round(1.00 * dap_kg, 1),
            "MOP (kg)": round(0.50 * mop_kg, 1),
            "Timing": "Incorporate thoroughly into seedbed at the time of sowing"
        },
        "Vegetative / Tillering (30-35 Days)": {
            "Urea (kg)": round(0.25 * urea_kg, 1),
            "DAP (kg)": 0.0,
            "MOP (kg)": 0.0,
            "Timing": "Top-dress alongside crop rows during active vegetative growth"
        },
        "Flowering / Panicle Initiation (55-60 Days)": {
            "Urea (kg)": round(0.25 * urea_kg, 1),
            "DAP (kg)": 0.0,
            "MOP (kg)": round(0.50 * mop_kg, 1),
            "Timing": "Broadcast before terminal irrigation to support grain/fruit bulking"
        }
    }

    # 9. Per-hectare nutrient balance (for charts): where each nutrient comes from
    nutrient_balance = {
        "N": {"demand": req_n, "soil": soil_avail_n, "fym": fym_n, "rotation": prev_crop_n_credit, "fertilizer": n_from_dap + urea_ha * 0.46},
        "P2O5": {"demand": req_p, "soil": soil_avail_p, "fym": fym_p, "rotation": 0.0, "fertilizer": dap_ha * 0.46},
        "K2O": {"demand": req_k, "soil": soil_avail_k, "fym": fym_k, "rotation": 0.0, "fertilizer": mop_ha * 0.60},
    }

    # 10. Natural-language agronomic advisory
    advisory_notes = []
    if not profile_found:
        advisory_notes.append(f"No stored nutrient profile for '{crop_name}'; generic values were used. Confirm with your local agriculture office.")
    if soil_ph < 5.8:
        advisory_notes.append(f"Soil is slightly acidic (pH {soil_ph:.1f}). Apply 2-3 quintals of agricultural lime per hectare before planting to boost nutrient availability.")
    elif soil_ph > 8.0:
        advisory_notes.append(f"Soil is moderately alkaline (pH {soil_ph:.1f}). Apply gypsum or organic compost to lower soil alkalinity and prevent micronutrient chlorosis.")

    if net_p == 0:
        advisory_notes.append("Native soil Phosphorus (P) is adequate; chemical phosphate fertilizer can be skipped to avoid unnecessary input cost.")
    if net_k == 0:
        advisory_notes.append("Native soil Potassium (K) is adequate; potash can be skipped this season.")

    if prev_crop_n_credit > 0:
        advisory_notes.append(f"Previous-crop (legume) residue credited {prev_crop_n_credit:g} kg N/ha, reducing urea need.")
    if fym_tons_per_ha > 0:
        saved_chem = round(fym_n + fym_p + fym_k, 1)
        advisory_notes.append(f"Manure at {fym_tons_per_ha:g} t/ha provides an assumed combined nutrient credit of {saved_chem:g} kg/ha as N, P2O5 and K2O.")

    return {
        "crop": crop.capitalize(),
        "profile_found": profile_found,
        "area_ha": area_ha,
        "rotation_n_credit_kg_ha": prev_crop_n_credit,
        "target_yield_q_ha": profile["yield_q"],
        "soil_preference": profile["soil_pref"],
        "net_elemental_deficit_kg": {"N": round(net_n, 1), "P2O5": round(net_p, 1), "K2O": round(net_k, 1)},
        "nutrient_balance_kg_ha": nutrient_balance,
        "commercial_fertilizers_kg": {"Urea": round(urea_kg, 1), "DAP": round(dap_kg, 1), "MOP": round(mop_kg, 1)},
        "commercial_fertilizers_kg_per_ha": {"Urea": round(urea_ha, 1), "DAP": round(dap_ha, 1), "MOP": round(mop_ha, 1)},
        "bags_50kg": {"Urea": bags_urea, "DAP": bags_dap, "MOP": bags_mop},
        "cost_breakdown_inr": cost_breakdown,
        "total_cost_inr": round(total_cost, 2),
        "unrounded_cost_inr": round(unrounded_cost, 2),
        "cost_per_ha_inr": round(total_cost / area_ha, 2),
        "split_schedule": split_schedule,
        "advisory_notes": advisory_notes
    }
