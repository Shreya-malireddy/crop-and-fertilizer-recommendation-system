"""
soil_health.py - Extended soil-health panel & district reference  (Future-work module)
======================================================================================
The reference paper (Paria et al., Supporting Information) works with a 12-parameter soil panel:
N, P, K, B, Fe, Zn, Cu, S, OC, pH, EC, Mn. This module adds the nine beyond N-P-K:

1. Micronutrient / organic-carbon / salinity diagnosis against commonly used Indian critical
   limits (DTPA Zn, Fe, Mn, Cu; hot-water B; available S), with typical corrective doses.
2. Comparison of a farmer's soil with district MEDIANS from the paper's Table S2 (West Bengal).

Notes: rule-based screening, not a trained model; corrective doses are typical values and should be
confirmed with the local soil-testing lab. Medians are used (not means) because Table S2 contains
implausible extreme values (e.g. Purba Bardhaman pH max 6016, Nadia pH max 80.2).
"""

from typing import Dict, List, Optional

# key: (label, unit, critical limit, typical corrective action)
MICRO = {
    "Zn": ("Zinc", "ppm", 0.6, "Apply zinc sulphate (ZnSO4.7H2O) ~25 kg/ha at sowing (every 2-3 crops), or spray 0.5% ZnSO4 on the crop."),
    "B":  ("Boron", "ppm", 0.5, "Apply borax ~10 kg/ha in soil, or spray 0.2% boric acid at flowering."),
    "Fe": ("Iron", "ppm", 4.5, "Apply ferrous sulphate ~25 kg/ha with FYM, or spray 0.5% FeSO4; improve drainage on alkaline/waterlogged soil."),
    "Cu": ("Copper", "ppm", 0.2, "Apply copper sulphate ~5 kg/ha once in 3-4 years, or spray 0.2% CuSO4."),
    "Mn": ("Manganese", "ppm", 1.0, "Apply manganese sulphate ~10-25 kg/ha, or spray 0.5% MnSO4."),
    "S":  ("Sulphur", "ppm", 10.0, "Apply gypsum ~200-250 kg/ha, or use single super phosphate (SSP) to supply 20-40 kg S/ha."),
}

MICRO_DEFAULTS = {"Zn": 0.8, "B": 0.4, "Fe": 15.0, "Cu": 1.0, "Mn": 8.0, "S": 15.0, "OC": 0.45, "EC": 0.4}
ORDER = ["OC", "EC", "Zn", "B", "Fe", "Cu", "Mn", "S"]

# District medians from the paper's Supporting Information, Table S2 (kg/ha for N, P, K; ppm for micros; % OC; dS/m EC)
DISTRICT_MEDIANS: Dict[str, Dict[str, float]] = {
    "Hooghly":           dict(N=188, P=33.6, K=235, B=0.34,  Fe=14.2, Zn=0.81, Cu=2.40, S=13.1, OC=0.36, ph=6.45, EC=0.49, Mn=3.48),
    "Murshidabad":       dict(N=227, P=31.0, K=172, B=0.29,  Fe=11.6, Zn=0.68, Cu=0.83, S=14.1, OC=0.33, ph=7.25, EC=0.32, Mn=8.52),
    "Nadia":             dict(N=227, P=25.0, K=192, B=0.525, Fe=17.4, Zn=0.90, Cu=1.34, S=17.0, OC=0.35, ph=7.07, EC=0.28, Mn=16.0),
    "North 24 Parganas": dict(N=220, P=26.2, K=149, B=0.32,  Fe=20.5, Zn=0.66, Cu=2.34, S=9.59, OC=0.41, ph=7.20, EC=0.20, Mn=6.82),
    "Paschim Bardhaman": dict(N=263, P=26.6, K=234, B=0.26,  Fe=27.6, Zn=1.31, Cu=1.24, S=16.4, OC=0.50, ph=6.41, EC=0.15, Mn=12.8),
    "Purba Bardhaman":   dict(N=254, P=25.3, K=190, B=0.22,  Fe=22.2, Zn=0.35, Cu=0.72, S=13.6, OC=0.57, ph=7.13, EC=0.07, Mn=21.6),
    "Purba Medinipur":   dict(N=302, P=29.4, K=188, B=0.48,  Fe=22.7, Zn=0.725, Cu=0.685, S=24.0, OC=0.54, ph=5.60, EC=0.35, Mn=10.8),
}
DISTRICTS = list(DISTRICT_MEDIANS)

LABELS = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium", "ph": "Soil pH", "OC": "Organic carbon", "EC": "Salinity (EC)",
          "Zn": "Zinc", "B": "Boron", "Fe": "Iron", "Cu": "Copper", "Mn": "Manganese", "S": "Sulphur"}
UNITS = {"N": "kg/ha", "P": "kg/ha", "K": "kg/ha", "ph": "", "OC": "%", "EC": "dS/m",
         "Zn": "ppm", "B": "ppm", "Fe": "ppm", "Cu": "ppm", "Mn": "ppm", "S": "ppm"}


def assess_soil(v: Dict[str, float]) -> List[dict]:
    """Screen OC, EC and six micronutrients. tone: ok / warn."""
    rows = []
    for k in ORDER:
        if k not in v:
            continue
        x = float(v[k])
        if k == "OC":
            limit = "<0.5 low, >=0.75 high"
            status, tone = ("Low", "warn") if x < 0.5 else ("Medium", "ok") if x < 0.75 else ("High", "ok")
            remedy = ("Add 5-10 t/ha compost or FYM, grow green manure (dhaincha/sunnhemp) and retain crop residues."
                      if tone == "warn" else "")
        elif k == "EC":
            limit = ">1 caution, >2 saline"
            status, tone = (("Normal", "ok") if x <= 1.0 else ("Slightly high (sensitive crops)", "warn") if x <= 2.0 else ("High / saline", "warn"))
            remedy = ("Improve drainage, leach with good-quality water, add organic matter and choose salt-tolerant crops."
                      if tone == "warn" else "")
        else:
            label, unit, lim, rem = MICRO[k]
            limit = f"<{lim:g} {unit} deficient"
            status, tone = (("Deficient", "warn") if x < lim else ("Adequate", "ok"))
            remedy = rem if tone == "warn" else ""
        rows.append(dict(key=k, label=LABELS[k], value=x, unit=UNITS[k], status=status, tone=tone, limit=limit, remedy=remedy))
    return rows


def compare_to_district(v: Dict[str, float], district: str) -> Optional[List[dict]]:
    """Your value vs the district median (Table S2) for every parameter you provided."""
    med = DISTRICT_MEDIANS.get(district)
    if not med:
        return None
    rows = []
    for k in ["N", "P", "K", "ph", "OC", "EC", "Zn", "B", "Fe", "Cu", "Mn", "S"]:
        if k in v and k in med:
            diff = (float(v[k]) - med[k]) / med[k] * 100 if med[k] else 0.0
            rows.append({"Parameter": f"{LABELS[k]} ({UNITS[k]})" if UNITS[k] else LABELS[k], "Your soil": round(float(v[k]), 2),
                         f"{district} median": med[k], "Difference": f"{diff:+.0f}%"})
    return rows
