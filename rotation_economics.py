"""
rotation_economics.py - Crop rotation advice & profit estimation  (Future-work modules)
=======================================================================================
1. Rotation: scores "last season's crop -> this crop", credits residual nitrogen after a legume,
   and suggests what to grow next (rule-based agronomy, not a learned model).
2. Economics: expected income, cost and net profit for the selected crop, plus a side-by-side
   comparison of the top recommended crops on YOUR field.

Price notes: government MSP figures (Rs/quintal) are used where an MSP exists
(Kharif 2026-27 announced May 2026; Rabi 2026-27 and Jute from the DA&FW MSP statement).
Crops without an MSP use INDICATIVE farm-gate prices and per-acre costs; these are editable in
the app and must be replaced with local mandi rates and the farmer's own costs.
"""

from typing import Dict, List, Optional

from fertilizer_engine import calculate_fertilizer_schedule, CROP_NUTRIENT_PROFILES

ACRE_IN_HA = 0.404686
LEGUME_N_CREDIT = 20.0  # kg N/ha left for the next crop after a legume (conservative; literature 20-40)

MSP_K, MSP_R, MSP_J, IND = "MSP 2026-27 (Kharif)", "MSP 2026-27 (Rabi)", "MSP 2025-26 (latest listed)", "Indicative - edit"

# group, season, price Rs/q, price source, other cultivation cost Rs/acre (excl. fertilizer, indicative)
_ROWS = {
    "rice":        ("cereal",    "Kharif",        2441,  MSP_K, 20000),
    "maize":       ("cereal",    "Kharif / Rabi", 2410,  MSP_K, 17000),
    "chickpea":    ("legume",    "Rabi",          5875,  MSP_R, 12000),
    "kidneybeans": ("legume",    "Kharif / Rabi", 8000,  IND,   14000),
    "pigeonpeas":  ("legume",    "Kharif",        8450,  MSP_K, 14000),
    "mothbeans":   ("legume",    "Kharif",        7500,  IND,    8000),
    "mungbean":    ("legume",    "Kharif / Zaid", 8780,  MSP_K,  9000),
    "blackgram":   ("legume",    "Kharif / Rabi", 8200,  MSP_K,  9000),
    "lentil":      ("legume",    "Rabi",          7000,  MSP_R, 11000),
    "pomegranate": ("perennial", "Perennial",     7000,  IND,   60000),
    "banana":      ("perennial", "Perennial",     1500,  IND,   90000),
    "mango":       ("perennial", "Perennial",     4000,  IND,   30000),
    "grapes":      ("perennial", "Perennial",     5000,  IND,  150000),
    "watermelon":  ("cucurbit",  "Zaid",           800,  IND,   40000),
    "muskmelon":   ("cucurbit",  "Zaid",          1200,  IND,   38000),
    "apple":       ("perennial", "Perennial",     8000,  IND,   70000),
    "orange":      ("perennial", "Perennial",     3500,  IND,   35000),
    "papaya":      ("perennial", "Perennial",     1200,  IND,   70000),
    "coconut":     ("perennial", "Perennial",     2500,  IND,   25000),
    "cotton":      ("fibre",     "Kharif",        8267,  MSP_K, 32000),
    "jute":        ("fibre",     "Kharif",        5650,  MSP_J, 22000),
    "coffee":      ("perennial", "Perennial",    25000,  IND,   55000),
    "sugarcane":   ("cash",      "Annual (12-18 months)", 355, "FRP 2025-26 (check latest)", 70000),
    "wheat":       ("cereal",    "Rabi",          2585,  MSP_R, 18000),
    "jowar":       ("cereal",    "Kharif / Rabi", 4023,  MSP_K, 12000),
    "groundnut":   ("legume",    "Kharif / Summer", 7517, MSP_K, 25000),
    "ginger":      ("cash",      "Kharif (planted Apr-May)", 4000, IND, 150000),
    "turmeric":    ("cash",      "Kharif (planted May-Jun)", 9000, IND, 120000),
    "soybean":     ("legume",    "Kharif",        5708,  MSP_K, 15000),
}
CROP_INFO: Dict[str, dict] = {
    c: dict(group=g, season=s, price=float(p), price_src=src, other_cost_acre=float(oc))
    for c, (g, s, p, src, oc) in _ROWS.items()
}

_NEXT = {
    "cereal":    (["chickpea", "lentil", "mungbean", "blackgram", "pigeonpeas"],
                  "A legume after a cereal restores soil nitrogen and breaks pest and disease cycles."),
    "legume":    (["maize", "rice", "cotton", "jute"],
                  "Nitrogen-hungry crops use the residual nitrogen a legume leaves behind."),
    "fibre":     (["chickpea", "mungbean", "maize", "blackgram"],
                  "Breaks the cotton/jute pest cycle and rebuilds soil nitrogen."),
    "cucurbit":  (["maize", "mungbean", "chickpea"],
                  "Avoid cucurbits for 2-3 seasons to prevent wilt and nematode build-up."),
    "cash":      (["soybean", "chickpea", "mungbean", "groundnut"],
                  "Sugarcane, ginger and turmeric are heavy feeders; a legume rebuilds nitrogen and breaks soil-borne disease cycles."),
    "perennial": ([], "Perennial crop: no rotation. Intercrop legumes (mungbean/blackgram) in young rows and mulch the floor."),
}


def group_of(crop: str) -> Optional[str]:
    return CROP_INFO.get(crop, {}).get("group")


def rotation_verdict(prev: str, current: str) -> dict:
    """How good is 'prev -> current'? Returns tone (ok/warn/mute), message and nitrogen credit (kg/ha)."""
    if not prev or prev == "none":
        return dict(tone="mute", n_credit=0.0, msg="No previous-crop information; no rotation credit applied.")
    pg, cg = group_of(prev), group_of(current)
    if pg == "perennial" or cg == "perennial":
        return dict(tone="mute", n_credit=0.0, msg="The seasonal rotation rules exclude perennial crops.")
    if prev == current:
        return dict(tone="warn", n_credit=0.0,
                    msg=f"{current.capitalize()} after {prev.capitalize()}: continuous cropping builds pests/disease and "
                        "depletes nutrients. Consider a different crop or expect lower yield.")
    if pg == "legume" and cg != "legume":
        return dict(tone="ok", n_credit=LEGUME_N_CREDIT,
                    msg=f"Good rotation: {prev.capitalize()} (legume) leaves ~{LEGUME_N_CREDIT:g} kg N/ha, credited to this crop.")
    if pg == "legume" and cg == "legume":
        return dict(tone="warn", n_credit=0.0,
                    msg="Legume after legume raises disease risk and gives no extra nitrogen; a cereal would suit better.")
    if pg == "cucurbit" and cg == "cucurbit":
        return dict(tone="warn", n_credit=0.0, msg="Same crop family (cucurbit) twice in a row risks wilt and nematodes.")
    if pg == "cereal" and cg == "legume":
        return dict(tone="ok", n_credit=0.0, msg="Classic rotation: legume after a cereal restores soil nitrogen.")
    if pg == "cereal" and cg == "cereal":
        return dict(tone="warn", n_credit=0.0, msg="Cereal after cereal draws heavily on nitrogen; follow with a legume when possible.")
    if pg == "cash" and cg == "legume":
        return dict(tone="ok", n_credit=0.0, msg="A legume after a heavy-feeding cash crop helps rebuild soil nitrogen.")
    return dict(tone="ok", n_credit=0.0, msg="Different crop families: helps break pest and disease cycles.")


def next_crops(current: str, n: int = 3, season: str = "Any season") -> dict:
    cands, why = _NEXT.get(group_of(current) or "perennial", ([], ""))
    cands = [c for c in cands if c != current and c in CROP_NUTRIENT_PROFILES
             and (season == "Any season" or season in CROP_INFO[c]["season"])][:n]
    credit = LEGUME_N_CREDIT if group_of(current) == "legume" else 0.0
    return dict(crops=cands, reason=why, n_credit=credit)


def rotation_sequence(current: str, length: int = 3, next_season: str = "Any season") -> List[str]:
    """Build an example sequence, filtering the next crop by season when specified."""
    seq = [current]
    for _ in range(length - 1):
        season = next_season if len(seq) == 1 else "Any season"
        nxt = [crop for crop in next_crops(seq[-1], n=len(CROP_INFO), season=season)["crops"] if crop not in seq]
        if not nxt:
            break
        seq.append(nxt[0])
    return seq


def estimate_profit(plan: dict, area_ha: float, price_q: float, other_cost_acre: float, yield_pct: float) -> dict:
    """Income, cost and net profit for the whole field, plus a +-20% price sensitivity."""
    acres = area_ha / ACRE_IN_HA
    harvest_q = plan["target_yield_q_ha"] * area_ha * yield_pct / 100.0
    gross = harvest_q * price_q
    fert = plan["total_cost_inr"]
    other = other_cost_acre * acres
    total = fert + other
    net = gross - total
    return dict(
        harvest_q=harvest_q, gross=gross, fert=fert, other=other, total=total, net=net,
        roi_pct=(net / total * 100.0) if total > 0 else 0.0,
        gross_per_fert_rupee=(gross / fert) if fert > 0 else None,
        sensitivity={f"{int(d * 100):+d}%": harvest_q * price_q * (1 + d) - total for d in (-0.2, 0.0, 0.2)},
    )


def compare_crops(crops: List[str], soil: dict, area_ha: float, fym: float, prices: dict,
                  prev_crop: str, yield_pct: float, overrides: Optional[Dict[str, tuple]] = None) -> List[dict]:
    """Net profit of each candidate crop on the same field. overrides = {crop: (price_q, other_cost_acre)}."""
    rows = []
    for c in crops:
        if c not in CROP_NUTRIENT_PROFILES or c not in CROP_INFO:
            continue
        v = rotation_verdict(prev_crop, c)
        plan = calculate_fertilizer_schedule(
            c, soil["N"], soil["P"], soil["K"], soil["ph"], fym_tons_per_ha=fym,
            cost_urea_50kg=prices["Urea"], cost_dap_50kg=prices["DAP"], cost_mop_50kg=prices["MOP"],
            area_ha=area_ha, prev_crop_n_credit=v["n_credit"])
        price, other = (overrides or {}).get(c, (CROP_INFO[c]["price"], CROP_INFO[c]["other_cost_acre"]))
        e = estimate_profit(plan, area_ha, price, other, yield_pct)
        rows.append(dict(crop=c, net=e["net"], roi=e["roi_pct"], gross=e["gross"], fert=e["fert"],
                         src=CROP_INFO[c]["price_src"], rotation_tone=v["tone"]))
    return sorted(rows, key=lambda r: r["net"], reverse=True)
