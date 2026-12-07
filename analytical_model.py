"""
analytical_model.py  -  Phase 2 analytical calculator for isolated footings
=============================================================================
Computes, for every case in the 20-case table (Appendix A, Table A.1):

  1. Ultimate bearing capacity q_u (gross, Meyerhof, same convention as the
     midterm report App. B and as ELPLA)                         -> kPa
  2. Allowable bearing capacity q_allow = q_u / FS                -> kPa
  3. Mean contact pressure incl. footing self-weight
     p = (P + gamma_b * B * L * d) / (B * L)                      -> kPa
  4. Vertical stress below the CHARACTERISTIC POINT of the footing
     (0.37 L, 0.37 B from the centre; Boussinesq / Newmark corner formula
     with superposition)                                          -> kPa
  5. Limit depth: first depth where  stress from footing <= Cs * soil
     overburden stress  (Cs = 0.2, strip thickness 0.5 m, linear
     interpolation between strips) - same rule as ELPLA (DIN 4019)  -> m
  6. Linear-elastic settlement of a rigid footing = settlement of the
     characteristic point, integrated from foundation level to the limit
     depth with the constrained (oedometric) modulus
     Es = E (1 - nu) / ((1 + nu)(1 - 2 nu))                       -> cm
     plus, for information, flexible-footing settlements at the centre and
     the corner computed in the same way.

The script then places the ELPLA results that exist (LINEAR runs) next to
the analytical values and computes percentage differences.

IMPORTANT (research integrity):
  * ELPLA columns are filled ONLY from ELPLA export files. Empty = not run yet.
  * Max / min contact pressure have no simple closed-form solution for a
    stiff slab (elastic theory gives infinite edge values), so they are NOT
    computed here.
  * Soil moduli E are PROVISIONAL assumptions (see E_SAND and clay rule)
    and still need a verified textbook citation.

How to run (Python 3.9+, needs pandas + openpyxl):
    pip install pandas openpyxl
    python analytical_model.py
Output: Analytical_vs_ELPLA_20cases.xlsx in the same folder as this script.
"""
from math import atan, exp, pi, radians, sqrt, tan
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Fixed values used in every ELPLA model (see Assumptions sheet of the master
# workbook). Keep these identical to the ELPLA input.
# ---------------------------------------------------------------------------
GAMMA_B = 25.0      # unit weight of concrete footing, kN/m3 (self-weight on)
D_SLAB = 0.5        # footing thickness, m
CS = 0.2            # limit depth ratio (stress from footing / overburden)
DZ = 0.5            # strip thickness for the limit depth search, m
CHAR = 0.37         # characteristic point at 0.37 L, 0.37 B from the centre
NU_SAND = 0.3
NU_CLAY = 0.4

# Provisional sand modulus E (kN/m2) by friction angle (deg).
E_SAND = {28: 30000, 30: 35000, 32: 40000, 34: 50000, 36: 60000, 38: 70000}
E_CLAY_FACTOR = 300  # provisional clay modulus E = 300 * c


# ---------------------------------------------------------------------------
# 1. Meyerhof bearing capacity (gross), identical to midterm App. B
# ---------------------------------------------------------------------------
def meyerhof_qu(phi_deg, c, gamma, Df, B, L):
    """Return gross ultimate bearing capacity q_u in kPa."""
    if phi_deg == 0:
        Nc, Nq, Ng, Kp = 5.14, 1.0, 0.0, 1.0
    else:
        p = radians(phi_deg)
        Kp = tan(pi / 4 + p / 2) ** 2
        Nq = exp(pi * tan(p)) * Kp
        Nc = (Nq - 1) / tan(p)
        Ng = (Nq - 1) * tan(1.4 * p)
    sc = 1 + 0.2 * Kp * B / L
    dc = 1 + 0.2 * sqrt(Kp) * Df / B
    sq = 1 + 0.1 * Kp * B / L
    dq = 1 + 0.1 * sqrt(Kp) * Df / B
    if 0 < phi_deg < 10:            # linear interpolation (only Case 17)
        f = phi_deg / 10
        sq = 1 + f * (sq - 1)
        dq = 1 + f * (dq - 1)
    elif phi_deg == 0:
        sq = dq = 1.0
    q = gamma * Df                   # overburden at foundation level
    return c * Nc * sc * dc + q * Nq * sq * dq + 0.5 * gamma * B * Ng * sq * dq


# ---------------------------------------------------------------------------
# 2. Boussinesq stress below a uniformly loaded rectangle
# ---------------------------------------------------------------------------
def sigma_corner(q, a, b, z):
    """Vertical stress at depth z below the CORNER of an a x b rectangle
    carrying uniform pressure q (Newmark's closed-form solution)."""
    if z <= 0:
        return q / 4
    m, n = a / z, b / z
    V = m * m + n * n + 1
    V1 = (m * n) ** 2
    term1 = 2 * m * n * sqrt(V) / (V + V1) * (V + 1) / V
    term2 = atan(2 * m * n * sqrt(V) / (V - V1)) if V != V1 else pi / 2
    if V - V1 < 0:                  # angle lies in the 2nd quadrant
        term2 += pi
    return q / (4 * pi) * (term1 + term2)


def sigma_z(q, L, B, x, y, z):
    """Stress at depth z below the point (x, y), measured from the footing
    centre, by superposition of four corner rectangles. Valid for points
    inside the footing."""
    total = 0.0
    for dx in (L / 2 - x, L / 2 + x):
        for dy in (B / 2 - y, B / 2 + y):
            total += sigma_corner(q, dx, dy, z)
    return total


# ---------------------------------------------------------------------------
# 3. Limit depth (ELPLA / DIN 4019 rule, characteristic point)
# ---------------------------------------------------------------------------
def limit_depth(p, L, B, gamma, Df):
    """Return limit depth below GROUND surface in m."""
    x, y = CHAR * L, CHAR * B
    z, prev_ratio = 0.0, None
    while z < 60:
        z += DZ
        ratio = sigma_z(p, L, B, x, y, z) / (gamma * (Df + z))
        if ratio <= CS:
            if prev_ratio is None:
                return Df + z
            # linear interpolation between the two strips
            return Df + (z - DZ) + DZ * (prev_ratio - CS) / (prev_ratio - ratio)
        prev_ratio = ratio
    return float("nan")


# ---------------------------------------------------------------------------
# 4. Settlement by integrating vertical strain sigma_z / Es
# ---------------------------------------------------------------------------
def settlement_cm(p, L, B, x, y, H, Es, n=400):
    """Settlement (cm) below point (x, y) integrated to depth H (m below
    foundation level) using midpoint rule with n slices."""
    h = H / n
    s = sum(sigma_z(p, L, B, x, y, (i + 0.5) * h) * h for i in range(n)) / Es
    return s * 100


def soil_parameters(soil, phi, c):
    """Return provisional (E, nu) for the case."""
    if soil.lower().startswith("sand"):
        return E_SAND[int(phi)], NU_SAND
    return E_CLAY_FACTOR * c, NU_CLAY


def analyse_case(row):
    """Run every analytical calculation for one case (a dict-like row)."""
    P, phi, c, g = row["P_kN"], row["phi_deg"], row["c_kPa"], row["gamma_kNm3"]
    Df, B, L, FS = row["Df_m"], row["B_m"], row["L_m"], row["FS"]
    A = B * L
    E, nu = soil_parameters(row["Soil"], phi, c)
    Es = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))     # constrained modulus

    qu = meyerhof_qu(phi, c, g, Df, B, L)
    W_f = GAMMA_B * A * D_SLAB                         # footing self-weight
    p = (P + W_f) / A                                  # mean contact pressure
    zl = limit_depth(p, L, B, g, Df)                   # below ground
    H = zl - Df                                        # below foundation
    out = {
        "E (kN/m²)": E, "ν": nu, "Es constrained (kN/m²)": round(Es),
        "q_u analytical (kPa)": qu,
        "q_allow analytical (kPa)": qu / FS,
        "Footing self-weight (kN)": W_f,
        "Total load P + W_f (kN)": P + W_f,
        "Mean contact p analytical (kPa)": p,
        "Gross check p ≤ q_allow": "OK" if p <= qu / FS else "NOT OK",
        "Net check p−γDf ≤ (q_u−γDf)/FS": "OK" if p - g * Df <= (qu - g * Df) / FS else "NOT OK",
        "Limit depth analytical (m)": zl,
        "Settlement rigid (char. point) analytical (cm)":
            settlement_cm(p, L, B, CHAR * L, CHAR * B, H, Es),
        "Settlement flexible centre analytical (cm)":
            settlement_cm(p, L, B, 0, 0, H, Es),
        "Settlement flexible corner analytical (cm)":
            settlement_cm(p, L, B, L / 2 - 1e-6, B / 2 - 1e-6, H, Es),
    }
    return out


# ---------------------------------------------------------------------------
# ELPLA results available so far (from export files only - never estimated)
# Settlement = mean of nodal max and min (footing is nearly rigid).
# ---------------------------------------------------------------------------
ELPLA = {   # LINEAR runs (method 7, nonlinear OFF) - adopted 5 Dec 2026 for all cases.
    # pmax = max contact pressure EXCLUDING the 4 corner nodes (corners = elastic singularity).
    # qu = ELPLA q_ult where an ELPLA export exists (nonlinear runs); linear runs give none.
    1: dict(status="Final (linear)", qu=515.6, pmax=409.7, pmin=74.1, pmean=168.6, smax=0.41, smin=0.40,
            zl=4.13, load=324.5, csum=330.4),
    2: dict(status="Final (linear); contact sum +3.0 %", qu=989.5, pmax=902.9, pmin=149.6, pmean=356.8,
            smax=0.64, smin=0.61, zl=4.82, load=415.1, csum=427.6),
    3: dict(status="Final (linear)", qu=949.7, pmax=757.3, pmin=126.5, pmean=290.4, smax=0.55, smin=0.51,
            zl=4.63, load=522.5, csum=521.0),
    4: dict(status="Final (linear)", qu=1969.8, pmax=1534.3, pmin=255.4, pmean=607.7, smax=0.73, smin=0.70,
            zl=5.23, load=612.5, csum=607.5),
    8: dict(status="Final (linear)", qu=None, pmax=2136.5, pmin=350.3, pmean=833.7, smax=1.39, smin=1.35,
            zl=6.72, load=1015.6, csum=1036.0),
    11: dict(status="Final (linear)", qu=None, pmax=2727.3, pmin=458.1, pmean=1074.4, smax=1.05, smin=1.03,
             zl=6.36, load=1315.6, csum=1335.0),
    13: dict(status="Final (linear)", qu=None, pmax=498.4, pmin=111.9, pmean=219.2, smax=1.04, smin=0.94,
             zl=6.41, load=1591.1, csum=1592.4),
    15: dict(status="Final (linear)", qu=286.3, pmax=243.2, pmin=48.7, pmean=102.3, smax=0.74, smin=0.71,
             zl=4.34, load=455.1, csum=453.3),
}


# Cases added later by add_case.py are read from elpla_results_linear.csv (overrides the dict above)
_f = HERE / "elpla_results_linear.csv"
if _f.exists():
    for _r in pd.read_csv(_f).to_dict("records"):
        ELPLA[int(_r["Case"])] = {k: (None if pd.isna(v) else v) for k, v in _r.items() if k != "Case"}

def pct(a, b):
    """Percentage difference of ELPLA value a from analytical value b."""
    if a is None or b in (None, 0):
        return None
    return (a - b) / b * 100


def main():
    cases = pd.read_csv(HERE / "meyerhof_check_20cases.csv")
    rows = []
    for _, r in cases.iterrows():
        n = int(r["Case"])
        res = {"Case": n, "Soil": r["Soil"], "P (kN)": r["P_kN"], "φ (°)": r["phi_deg"],
               "c (kPa)": r["c_kPa"], "γ (kN/m³)": r["gamma_kNm3"], "Df (m)": r["Df_m"],
               "B (m)": r["B_m"], "L (m)": r["L_m"], "FS": r["FS"]}
        res.update(analyse_case(r))
        e = ELPLA.get(n, {})
        s_el = (e["smax"] + e["smin"]) / 2 if "smax" in e else None
        res.update({
            "ELPLA status": e.get("status", "Not run yet"),
            "q_u ELPLA (kPa)": e.get("qu"),
            "Contact p max ELPLA (kPa)": e.get("pmax"),
            "Contact p min ELPLA (kPa)": e.get("pmin"),
            "Contact p mean ELPLA (kPa)": e.get("pmean"),
            "Settlement ELPLA max (cm)": e.get("smax"),
            "Settlement ELPLA min (cm)": e.get("smin"),
            "Limit depth ELPLA (m)": e.get("zl"),
            "Total load ELPLA (kN)": e.get("load"),
            "Sum of contact pressures ELPLA (kN)": e.get("csum"),
            "Δ q_u (%)": pct(e.get("qu"), res["q_u analytical (kPa)"]),
            "Δ mean p (%)": pct(e.get("pmean"), res["Mean contact p analytical (kPa)"]),
            "Δ limit depth (%)": pct(e.get("zl"), res["Limit depth analytical (m)"]),
            "Δ settlement (%)": pct(s_el, res["Settlement rigid (char. point) analytical (cm)"]),
            "Settlement ratio ELPLA / analytical": (
                s_el / res["Settlement rigid (char. point) analytical (cm)"] if s_el else None),
        })
        rows.append(res)
    df = pd.DataFrame(rows)

    readme = pd.DataFrame({"Item": [
        "Purpose", "Bearing capacity", "Contact pressure", "Limit depth", "Settlement",
        "Soil moduli", "ELPLA columns", "Settlement difference", "Not computed"],
        "Description": [
        "Phase 2 analytical calculator; the same functions will generate the ~5,000-record dataset (Phase 5).",
        "Meyerhof gross q_u (midterm App. B convention, same as ELPLA). q_allow = q_u/FS.",
        "Mean p = (P + 25·B·L·0.5)/(B·L), i.e. column load plus footing self-weight.",
        "Boussinesq stress under the characteristic point (0.37L, 0.37B from centre); limit depth where stress ≤ 0.2 × γ(Df+z), 0.5 m strips, linear interpolation (ELPLA/DIN 4019 rule).",
        "Rigid footing = characteristic-point settlement, ∫σz dz / Es from foundation level to the limit depth, Es = constrained modulus E(1−ν)/((1+ν)(1−2ν)). Linear elastic.",
        "PROVISIONAL: sand E = 30/35/40/50/60/70 MPa for φ = 28–38°, ν 0.3; clay E = 300c, ν 0.4. Citation still to be verified.",
        "Filled only from ELPLA export files. Empty = not run yet.",
        "ELPLA columns are LINEAR runs (method 7, nonlinear OFF, adopted 5 Dec because the nonlinear iteration did not converge for Cases 2, 4, 8). ELPLA max contact p excludes the 4 corner nodes (elastic singularity). The ELPLA/analytical ratio is the basis for the correction factors.",
        "Max/min contact pressure (no closed form for a stiff slab; needs ELPLA or a fitted correlation). Consolidation settlement of clay (later in Phase 2).",
    ]})
    out = HERE / "Analytical_vs_ELPLA_20cases.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        df.round(3).to_excel(xw, sheet_name="Results", index=False)
        ws = xw.sheets["Results"]
        ws.freeze_panes = "C2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 14
        xw.sheets["README"].column_dimensions["A"].width = 22
        xw.sheets["README"].column_dimensions["B"].width = 120
    print(df[["Case", "q_u analytical (kPa)", "Mean contact p analytical (kPa)",
              "Limit depth analytical (m)", "Settlement rigid (char. point) analytical (cm)",
              "Δ q_u (%)", "Δ limit depth (%)", "Settlement ratio ELPLA / analytical"]]
          .round(3).to_string(index=False))
    print("Saved:", out)


if __name__ == "__main__":
    main()
