"""
app.py  -  Streamlit web app: preliminary design of isolated footings
=====================================================================
Run on your computer:
    pip install -r requirements.txt
    streamlit run app.py
The browser opens at http://localhost:8501

Files this app needs in the same folder:
    analytical_model.py, factors.json, models/ (*.json and *.joblib), requirements.txt,
    .streamlit/config.toml, static/Final_Report.pdf (the report shown in tab 8)
Inputs are typed on the main page; press "Calculate design".
(run_all.py copies them here after the dataset and models are rebuilt).
"""
import json
import math
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytical_model import (CHAR, D_SLAB, GAMMA_B, limit_depth, meyerhof_qu,
                              settlement_cm, sigma_z, soil_parameters)

HERE = Path(__file__).resolve().parent
LAYER_DEPTH = 10.0
B_MIN = 1.0
SETTLEMENT_LIMIT_MM = 25.0      # provisional limit used in the midterm

st.set_page_config(page_title="Isolated Footing Design", layout="wide")


# ---------------------------------------------------------------------------
# Loading helpers (cached so they run only once)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    """Load each ML model separately. XGBoost models are stored in XGBoost's own JSON format
    (readable by any XGBoost version); the Gradient Boosting model is a joblib file.
    Returns (features, models, problems): a model that cannot be loaded is skipped and listed
    in 'problems', so the rest of the app keeps working."""
    folder = HERE / "models"
    if not (folder / "model_info.joblib").exists():
        return None
    info = joblib.load(folder / "model_info.joblib")
    models, problems = {}, []
    for t in info["targets"]:
        name = t.split(" (")[0].replace(" ", "_")
        try:
            if (folder / f"model_{name}.json").exists():
                from xgboost import XGBRegressor
                m = XGBRegressor()
                m.load_model(folder / f"model_{name}.json")
            else:
                m = joblib.load(folder / f"model_{name}.joblib")
            models[t] = m
        except Exception as err:            # wrong library version, missing file, ...
            problems.append(f"{t}: {type(err).__name__}: {err}")
    return info["features"], models, problems


@st.cache_data
def load_factors():
    return json.loads((HERE / "factors.json").read_text())


# ---------------------------------------------------------------------------
# Engineering calculation (same functions as the dataset generator)
# ---------------------------------------------------------------------------
def size_footing(P, phi, c, gamma, Df, r, FS):
    """Smallest B (0.1 m steps, min 1.0 m) with (P + W_f)/(B·L) <= q_u/FS.

    W_f = footing self-weight (gamma_b · B · L · d), so the gross applied pressure is
    compared with the gross allowable pressure (both include the same loads)."""
    B = B_MIN
    while B < 10:
        L = round(r * B, 2)
        W_f = GAMMA_B * B * L * D_SLAB
        if (P + W_f) / (B * L) <= meyerhof_qu(phi, c, gamma, Df, B, L) / FS:
            return B, L
        B = round(B + 0.1, 2)
    return None, None


def calculate(soil, P, phi, c, gamma, Df, r, FS, B=None, L=None):
    if B is None:
        B, L = size_footing(P, phi, c, gamma, Df, r, FS)
    A = B * L
    E, nu = soil_parameters(soil, phi, c)
    Es = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    qu = meyerhof_qu(phi, c, gamma, Df, B, L)
    W_f = GAMMA_B * A * D_SLAB
    p = (P + W_f) / A
    zl = limit_depth(p, L, B, gamma, Df)
    s_lin = settlement_cm(p, L, B, CHAR * L, CHAR * B, min(zl, LAYER_DEPTH) - Df, Es, n=300)
    F = load_factors()
    K = dict(F[soil])
    Kr = 2.0e7 / E * (D_SLAB / B) ** 3                 # relative footing-soil stiffness
    K["K_pmax"] = F["contact_fit"]["K_pmax"][0] + F["contact_fit"]["K_pmax"][1] * math.log(Kr)
    K["K_pmin"] = F["contact_fit"]["K_pmin"][0] + F["contact_fit"]["K_pmin"][1] * math.log(Kr)
    K["Kr"] = Kr
    return dict(B=B, L=L, A=A, E=E, nu=nu, qu=qu, q_allow=qu / FS, W_f=W_f, p=p,
                p_max=K["K_pmax"] * p, p_min=K["K_pmin"] * p,
                s_lin=s_lin, s_max=K["K_smax"] * s_lin, s_min=K["K_smin"] * s_lin,
                zl=zl, K=K)


# ---------------------------------------------------------------------------
# 1. Page style: animated background, cards, hero banner
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@keyframes fadeUp {from {opacity:0; transform:translateY(18px);} to {opacity:1; transform:none;}}
@keyframes bgShift {0% {background-position:0% 50%;} 50% {background-position:100% 50%;} 100% {background-position:0% 50%;}}
@keyframes drift {0% {transform:translate(0,0) scale(1);} 50% {transform:translate(40px,-30px) scale(1.08);}
                  100% {transform:translate(0,0) scale(1);}}
/* soft moving colour gradient + faint drawing-sheet grid */
.stApp {background:
          linear-gradient(rgba(47,93,155,.045) 1px, transparent 1px) 0 0/28px 28px,
          linear-gradient(90deg, rgba(47,93,155,.045) 1px, transparent 1px) 0 0/28px 28px,
          linear-gradient(-45deg,#EAF1FB,#F8F1E7,#EEF4FC,#F3F6FA);
        background-size:28px 28px, 28px 28px, 400% 400%;
        animation:bgShift 22s ease infinite;}
header[data-testid="stHeader"] {background:transparent;}
.bg-blob {position:fixed; border-radius:50%; filter:blur(70px); opacity:.35; z-index:0; pointer-events:none;
          animation:drift 16s ease-in-out infinite;}
.b1 {width:380px; height:380px; background:#9CC0EE; top:8%; left:-90px;}
.b2 {width:320px; height:320px; background:#F4C38E; bottom:6%; right:-70px; animation-delay:-6s;}
.b3 {width:240px; height:240px; background:#B9D4F3; top:55%; left:45%; animation-delay:-11s;}
.block-container {position:relative; z-index:1; padding-top:2.2rem;}
.hero {background:linear-gradient(120deg,#1F3150 0%,#2F5D9B 65%,#E8913A 150%); color:white; padding:28px 32px;
       border-radius:18px; margin-bottom:18px; animation:fadeUp .7s ease-out; box-shadow:0 10px 30px rgba(31,49,80,.25);}
.hero h1 {color:white; margin:0; font-size:2.1rem;} .hero p {color:#E6ECF5; margin:6px 0 0 0;}
div.st-key-input_form {background:rgba(255,255,255,.88); border:1px solid #DCE3EE; border-radius:16px;
       padding:18px 22px; box-shadow:0 6px 18px rgba(31,49,80,.08); backdrop-filter:blur(4px);}
div[data-testid="stMetric"] {background:white; border:1px solid #DCE3EE; border-left:6px solid #2F5D9B;
       border-radius:14px; padding:14px 16px; box-shadow:0 4px 12px rgba(31,49,80,.08); animation:fadeUp .6s ease-out both;}
div[data-testid="stTabs"] {background:rgba(255,255,255,.90); border:1px solid #DCE3EE; border-radius:16px;
       padding:6px 18px 16px 18px; box-shadow:0 6px 18px rgba(31,49,80,.08); animation:fadeUp .7s ease-out both;}
div[data-testid="stPlotlyChart"], div[data-testid="stImage"] {animation:fadeUp .7s ease-out both;}
.stMarkdown table {width:100%; border-collapse:collapse; background:white; border-radius:10px; overflow:hidden;}
.stMarkdown th {background:#1F3150; color:white !important; text-align:left; padding:8px 12px;}
.stMarkdown td {padding:7px 12px; border-bottom:1px solid #E6EBF2;}
.stMarkdown tr:nth-child(even) td {background:#F6F8FC;}
div.st-key-calc_btn button {font-size:1.1rem; font-weight:700; border-radius:12px; padding:.7rem;
       transition:transform .15s, box-shadow .15s;}
div.st-key-calc_btn button:hover {transform:translateY(-1px); box-shadow:0 6px 16px rgba(47,93,155,.35);}
section[data-testid="stSidebar"], div[data-testid="collapsedControl"] {display:none;}
/* result tabs: equal-width blue boxes across the full width (selectors for old and new Streamlit) */
div[data-testid="stTabs"] [role="tablist"] {display:flex; gap:8px; width:100%; padding:6px 0 6px 0;
       border:none !important; overflow-x:auto;}
div[data-testid="stTabs"] [role="tab"] {flex:1 1 0; display:flex; justify-content:center; align-items:center;
       background:#2F5D9B; border-radius:10px; padding:10px 4px; margin:0; border:none; cursor:pointer;
       transition:transform .15s, background .2s, box-shadow .2s;}
div[data-testid="stTabs"] [role="tab"] p {color:white !important; font-weight:600; font-size:.9rem;
       white-space:nowrap; margin:0;}
div[data-testid="stTabs"] [role="tab"]:hover {background:#3B6DB0; transform:translateY(-2px);
       box-shadow:0 6px 14px rgba(47,93,155,.30);}
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {background:#1F3150;
       box-shadow:inset 0 -4px 0 #E8913A, 0 6px 14px rgba(31,49,80,.30);}
div[data-testid="stTabs"] .react-aria-SelectionIndicator,
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display:none !important;}
div[data-testid="stTabs"] > div, div[data-testid="stTabs"] > div > div {border-bottom:none !important; box-shadow:none;}
div[data-testid="stTabs"] [role="tabpanel"] {animation:fadeUp .45s ease-out both;}
/* PASS / FAIL labels */
.badge {display:inline-block; padding:6px 14px; margin:4px 10px 8px 0; border-radius:20px; font-size:.95rem;
        animation:fadeUp .6s ease-out both;}
.badge.pass {background:#E3F4EA; color:#1E6B3A; border:1px solid #9FD3B2;}
.badge.fail {background:#FBE4E2; color:#9B2C22; border:1px solid #EBA9A2;}
/* staggered entry of the result cards and a light sweep across the banner */
div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"] {animation-delay:.1s;}
div[data-testid="stColumn"]:nth-child(3) div[data-testid="stMetric"] {animation-delay:.2s;}
div[data-testid="stColumn"]:nth-child(4) div[data-testid="stMetric"] {animation-delay:.3s;}
div[data-testid="stMetric"] {transition:transform .15s, box-shadow .15s;}
div[data-testid="stMetric"]:hover {transform:translateY(-3px); box-shadow:0 10px 22px rgba(31,49,80,.14);}
@keyframes sweep {0% {left:-40%;} 60%,100% {left:120%;}}
.hero {position:relative; overflow:hidden;}
.hero::after {content:""; position:absolute; top:0; left:-40%; width:30%; height:100%;
       background:linear-gradient(100deg, transparent, rgba(255,255,255,.18), transparent); animation:sweep 6s ease-in-out infinite;}
.footer {text-align:center; color:#4A5D7A; font-size:.95rem; margin-top:34px; padding:16px 0 6px 0;
         border-top:1px solid rgba(31,49,80,.15);}
.footer b {color:#1F3150; letter-spacing:.3px;}
</style>
<div class="bg-blob b1"></div><div class="bg-blob b2"></div><div class="bg-blob b3"></div>
<div class="hero"><h1>Automated Preliminary Design of Isolated Footings</h1>
<p>Enter the column load and soil data below and press <b>Calculate design</b>: footing size, bearing capacity,
contact pressure, settlement, limit depth and an ML check, with graphs.</p></div>
""", unsafe_allow_html=True)


def footer():
    st.markdown('<div class="footer">Developed by <b>Prince Raj</b></div>', unsafe_allow_html=True)


def badge(ok, text):
    """Coloured PASS / FAIL label (HTML) used instead of emoji ticks."""
    cls, word = ("pass", "PASS") if ok else ("fail", "FAIL")
    return f'<span class="badge {cls}"><b>{word}</b>&nbsp; {text}</span>'


def md_table(header, rows):
    """Markdown table; cells may contain LaTeX between $ signs."""
    out = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    return out + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows)


# ---------------------------------------------------------------------------
# 2. Inputs on the main page, with range validation and a Calculate button
#    (no st.form, so every box reacts at once: B and L grey out / open with the
#     tick box, and L/B is recalculated live from the entered B and L. The design
#     itself is only calculated when the button is pressed.)
# ---------------------------------------------------------------------------
t1, t2 = st.columns([1, 2])
soil = t1.radio("Soil type", ["Sand", "Clay"], horizontal=True)
own = t2.checkbox("Enter my own $B$ and $L$ (check a chosen footing instead of sizing it)")
st.caption("Numbers in brackets are the input ranges used to build the dataset; results outside them are not supported.")

with st.container(key="input_form"):
    st.subheader("Input parameters", anchor=False)
    i1, i2, i3, i4 = st.columns(4)
    P = i1.number_input(r"Column load $P$ (kN)  [300–1500]", 300.0, 1500.0, 500.0, 50.0)
    if soil == "Sand":
        # E of sand is tabulated at even angles (28, 30, ... 38), so phi moves in 2° steps
        phi = float(i2.number_input(r"Friction angle $\phi$ (°)  [28–38]", 28, 38, 32, 2))
        c = 0.0
        i3.number_input(r"Cohesion $c$ (kPa)  [sand: 0]", 0.0, 0.0, 0.0, disabled=True)
        gamma = i4.number_input(r"Unit weight $\gamma$ (kN/m³)  [16–20]", 16.0, 20.0, 18.0, 0.5)
    else:
        phi = float(i2.number_input(r"Friction angle $\phi$ (°)  [0–15]", 0, 15, 0, 5))
        c = i3.number_input(r"Cohesion $c$ (kPa)  [20–120]", 20.0, 120.0, 40.0, 5.0)
        gamma = i4.number_input(r"Unit weight $\gamma$ (kN/m³)  [15–19]", 15.0, 19.0, 16.0, 0.5)
    j1, j2, j3, j4 = st.columns(4)
    Df = j1.number_input(r"Depth of foundation $D_f$ (m)  [1.0–2.5]", 1.0, 2.5, 1.0, 0.25)
    FS = j3.number_input(r"Factor of safety $FS$  [2.5–3.0]", 2.5, 3.0, 3.0, 0.1)
    j4.write("")
    k1, k2, _, _ = st.columns(4)
    B_own = k1.number_input(r"Width $B$ (m)", 0.5, 6.0, 1.5, 0.05, disabled=not own)
    L_own = k2.number_input(r"Length $L$ (m)", 0.5, 9.0, 1.5, 0.05, disabled=not own)
    if own:
        # L is the longer side: if the user types L < B, the two are swapped
        if L_own < B_own:
            B_own, L_own = L_own, B_own
            st.info(f"$L$ is taken as the longer side: $B$ = {B_own:.2f} m, $L$ = {L_own:.2f} m.")
        r = round(L_own / B_own, 3)
        # read-only box, filled automatically from L / B
        j2.number_input(r"Length-to-width ratio $\frac{L}{B}$  (auto = $L \div B$)", 0.0, 20.0, float(r), 0.01,
                        format="%.2f", disabled=True, key=f"r_auto_{r}")
        if not 1.0 <= r <= 1.5:
            st.warning(rf"$\frac{{L}}{{B}}$ = {r:.2f} is outside the dataset range 1.0–1.5. The design calculation "
                       "still runs, but the ML predictions are outside the range the models were trained on.")
    else:
        r = j2.number_input(r"Length-to-width ratio $\frac{L}{B}$  [1.0–1.5]", 1.0, 1.5, 1.0, 0.05)
    calc_clicked = st.button("Calculate design", type="primary", width="stretch", key="calc_btn")

if calc_clicked:
    bar = st.progress(0, text="Sizing the footing…")
    for k, msg in enumerate(["Sizing the footing…", "Bearing capacity (Meyerhof)…", "Contact pressure…",
                             "Settlement and limit depth…", "ML prediction…"]):
        bar.progress((k + 1) * 20, text=msg); time.sleep(0.25)
    bar.empty()
    st.toast("Design complete")
    st.session_state["design_inputs"] = dict(soil=soil, P=P, phi=phi, c=c, gamma=gamma, Df=Df, r=r, FS=FS,
                                             B=B_own if own else None, L=L_own if own else None)
if "design_inputs" not in st.session_state:
    st.info("Fill in the input boxes and press **Calculate design** to see the footing design, results and graphs.")
    footer()
    st.stop()

inp = st.session_state["design_inputs"]
soil, P, phi, c, gamma, Df, r, FS = (inp[k] for k in ["soil", "P", "phi", "c", "gamma", "Df", "r", "FS"])
own = inp["B"] is not None
res = calculate(soil, P, phi, c, gamma, Df, r, FS, inp["B"], inp["L"])
if res["B"] is None:
    st.error("No footing up to 10 m wide satisfies the bearing check for these inputs.")
    footer()
    st.stop()
st.success(rf"Design for **{soil.lower()}**: $P$ = {P:.0f} kN, $\phi$ = {phi:.0f}°, $c$ = {c:.0f} kPa, "
           rf"$\gamma$ = {gamma:.1f} kN/m³, $D_f$ = {Df:.2f} m, $\frac{{L}}{{B}}$ = {r:.2f}, $FS$ = {FS:.1f}")


# ---------------------------------------------------------------------------
# 3. Engineering drawing: plan and section A-A (matplotlib)
# ---------------------------------------------------------------------------
INK, CONC, SOIL, FILL = "#1F3150", "#D5DBE3", "#EADFC8", "#F3ECDD"


def show(fig, frac=0.6):
    """Display a matplotlib figure at a readable size (part of the page width)."""
    col, _ = st.columns([frac, 1 - frac])
    col.pyplot(fig)
    plt.close(fig)


def dim_h(ax, x1, x2, y, text, ext_from=None, above=False):
    """Horizontal dimension line from x1 to x2 at height y, with extension lines and a label."""
    if ext_from is not None:
        for x in (x1, x2):
            ax.plot([x, x], [ext_from, y + (0.08 if y > ext_from else -0.08)], color=INK, lw=0.6)
    ax.annotate("", (x1, y), (x2, y), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.9,
                                                      mutation_scale=9, shrinkA=0, shrinkB=0))
    ax.text((x1 + x2) / 2, y + (0.07 if above else -0.07), text, ha="center",
            va="bottom" if above else "top", fontsize=11, color=INK,
            bbox=dict(fc="white", ec="none", pad=1.2))


def dim_v(ax, y1, y2, x, text, ext_from=None, left=False):
    """Vertical dimension line from y1 to y2 at x, with extension lines and a label."""
    if ext_from is not None:
        for y in (y1, y2):
            ax.plot([ext_from, x + (-0.08 if x < ext_from else 0.08)], [y, y], color=INK, lw=0.6)
    ax.annotate("", (x, y1), (x, y2), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.9,
                                                      mutation_scale=9, shrinkA=0, shrinkB=0))
    ax.text(x + (-0.08 if left else 0.08), (y1 + y2) / 2, text, ha="right" if left else "left", va="center",
            fontsize=11, color=INK, bbox=dict(fc="white", ec="none", pad=1.2))


def hatched(ax, xy, w, h, fc, hatch, hatch_color, z=1, outline=True):
    """Rectangle with a coloured fill, a hatch pattern and an optional dark outline."""
    ax.add_patch(plt.Rectangle(xy, w, h, fc=fc, ec=hatch_color, hatch=hatch, lw=0, zorder=z))
    if outline:
        ax.add_patch(plt.Rectangle(xy, w, h, fc="none", ec=INK, lw=1.4, zorder=z + 0.1))


def fig_footing(res, Df, P):
    B, L, d = res["B"], res["L"], D_SLAB
    cw = 0.40                                         # column size used for the drawing only
    plt.rcParams["hatch.linewidth"] = 0.5
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    fig.patch.set_facecolor("white")

    # ---------------- PLAN ----------------
    hatched(a1, (-L / 2, -B / 2), L, B, CONC, "..", "#9AA6B4")
    hatched(a1, (-cw / 2, -cw / 2), cw, cw, "#5B6B80", "////", "#3E4C5E", z=3)
    k = max(1.0, max(B, L) / 1.6)                     # scale label offsets with footing size
    ext = 0.35 * k
    a1.plot([-L / 2 - ext, L / 2 + ext], [0, 0], color="#C0392B", lw=0.8, ls=(0, (8, 3, 2, 3)), zorder=4)
    a1.plot([0, 0], [-B / 2 - ext, B / 2 + ext], color="#C0392B", lw=0.8, ls=(0, (8, 3, 2, 3)), zorder=4)
    # characteristic point used for settlement and limit depth
    a1.plot(CHAR * L, CHAR * B, marker="o", ms=6, mfc="#E8913A", mec=INK, zorder=5)
    a1.text(CHAR * L - 0.06, CHAR * B - 0.06, "C", fontsize=10, color=INK, ha="right", va="top", zorder=5)
    # section cut A-A (vertical line through the centre, looking in the direction of the arrows)
    for yy in (B / 2 + ext + 0.12, -B / 2 - ext - 0.12):
        a1.annotate("", (-0.3 * k, yy), (0, yy), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
        a1.text(0.06, yy, "A", ha="left", va="center", fontsize=11, fontweight="bold", color=INK)
    dim_h(a1, -L / 2, L / 2, -B / 2 - 0.75 * k, f"$L$ = {L:.2f} m", ext_from=-B / 2)
    dim_v(a1, -B / 2, B / 2, L / 2 + 0.5 * k, f"$B$ = {B:.2f} m", ext_from=L / 2)
    a1.text(0, -B / 2 - 1.2 * k, "C = characteristic point (0.37L, 0.37B)", ha="center", fontsize=8.5,
            color="#4A5D7A")
    a1.set_xlim(-L / 2 - 0.5 * k, L / 2 + 1.4 * k); a1.set_ylim(-B / 2 - 1.35 * k, B / 2 + 0.75 * k)
    a1.set_aspect("equal"); a1.axis("off")
    

    # ---------------- SECTION A-A ----------------
    W = B / 2 + 1.3                                   # half width of soil shown
    depth_below = max(1.2, 0.55 * B)
    hatched(a2, (-W, -Df - depth_below), 2 * W, Df + depth_below, SOIL, "..", "#C9B48C", z=0, outline=False)
    exc = B / 2 + 0.3                                 # excavation / backfill zone
    hatched(a2, (-exc, -Df), 2 * exc, Df, FILL, "", "#C9B48C", z=0.5, outline=False)
    a2.plot([-exc, -exc, exc, exc], [0, -Df, -Df, 0], color="#8C7A55", lw=0.8, ls="--", zorder=0.6)
    # ground surface with the usual short diagonal ticks
    a2.plot([-W, W], [0, 0], color=INK, lw=1.6, zorder=2)
    for x in np.arange(-W + 0.05, W, 0.16):
        a2.plot([x, x + 0.08], [0, 0.08], color=INK, lw=0.7, zorder=2)
    hatched(a2, (-B / 2, -Df), B, d, CONC, "..", "#9AA6B4", z=3)
    col_top = 0.75
    hatched(a2, (-cw / 2, -Df + d), cw, Df - d + col_top, "#5B6B80", "////", "#3E4C5E", z=3)
    a2.plot([-cw / 2 - 0.05, cw / 2 + 0.05], [col_top, col_top], color=INK, lw=0.8, zorder=4)
    # applied column load
    a2.annotate("", (0, col_top + 0.02), (0, col_top + 0.7),
                arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=2.4, mutation_scale=16), zorder=5)
    a2.text(0.09, col_top + 0.48, f"$P$ = {P:.0f} kN", fontsize=11, color="#C0392B", fontweight="bold")
    # contact pressure below the base (illustrative shape, values from the calculation)
    xs = np.linspace(-B / 2, B / 2, 61)
    pr = res["p_min"] + (res["p_max"] - res["p_min"]) * (2 * xs / B) ** 4
    sc = 0.55 * depth_below / res["p_max"]
    a2.fill_between(xs, -Df, -Df - pr * sc, color="#E8913A", alpha=0.35, lw=0, zorder=2)
    a2.plot(xs, -Df - pr * sc, color="#C46A12", lw=1.4, zorder=2)
    for xa in np.linspace(-B / 2 * 0.9, B / 2 * 0.9, 7):
        pa = res["p_min"] + (res["p_max"] - res["p_min"]) * (2 * xa / B) ** 4
        a2.annotate("", (xa, -Df - 0.01), (xa, -Df - pa * sc),
                    arrowprops=dict(arrowstyle="-|>", color="#C46A12", lw=0.8, mutation_scale=7), zorder=2)
    a2.text(B / 2 + 0.05, -Df - res["p_max"] * sc, rf"$p_{{\mathrm{{max}}}}$ = {res['p_max']:.0f} kPa",
            fontsize=9, color="#8A4A0C", va="center")
    a2.text(0, -Df - res["p_min"] * sc - 0.08, rf"$p_{{\mathrm{{min}}}}$ = {res['p_min']:.0f} kPa",
            fontsize=9, color="#8A4A0C", ha="center", va="top")
    # dimensions
    dim_v(a2, -Df, 0, W - 0.25, f"$D_f$ = {Df:.2f} m")
    dim_v(a2, -Df, -Df + d, -B / 2 - 0.15, f"$d$ = {d:.1f} m", ext_from=-B / 2, left=True)
    dim_h(a2, -B / 2, B / 2, -Df - depth_below + 0.22, f"$B$ = {B:.2f} m", above=True)
    a2.text(-W + 0.05, -0.12, "Backfill", fontsize=8.5, color="#6E5B35", va="top")
    a2.text(-W + 0.05, -Df - depth_below + 0.08, "Soil", fontsize=8.5, color="#6E5B35")
    a2.set_xlim(-W - 0.05, W + 0.75); a2.set_ylim(-Df - depth_below - 0.05, col_top + 0.9)
    a2.set_aspect("equal"); a2.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ax, t in ((a1, "PLAN"), (a2, "SECTION A–A")):
        fig.text(ax.get_position().x0, 0.96, t, fontsize=13, fontweight="bold", color=INK, va="top")
    return fig


# ---------------------------------------------------------------------------
# 4. Interactive graphs (plotly)
# ---------------------------------------------------------------------------
BLUE, ORANGE, RED, GREY = "#2F5D9B", "#E8913A", "#C0392B", "#9DB7D5"


def style(fig, height=400, **kw):
    fig.update_layout(height=height, template="plotly_white", margin=dict(t=40, b=50, l=60, r=30),
                      font=dict(family="Inter, Segoe UI, Arial", size=13, color=INK),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
                      hoverlabel=dict(bgcolor="white", font_size=13),
                      legend=dict(orientation="h", y=-0.22, x=0), **kw)
    fig.update_xaxes(showline=True, linecolor="#9AA6B4", gridcolor="#EDF1F6", zeroline=False)
    fig.update_yaxes(showline=True, linecolor="#9AA6B4", gridcolor="#EDF1F6", zeroline=False)
    return fig


def fig_contact(res):
    B = res["B"]; x = np.linspace(-B / 2, B / 2, 101)
    # illustrative shape for a rigid footing: minimum at the centre, maximum at the edges,
    # scaled so the end values equal the calculated p_min and p_max
    prof = res["p_min"] + (res["p_max"] - res["p_min"]) * (2 * x / B) ** 4
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=prof, fill="tozeroy", name="Contact pressure (shape illustrative)",
                             line=dict(color=ORANGE, width=3, shape="spline"), fillcolor="rgba(232,145,58,0.28)",
                             hovertemplate="x = %{x:.2f} m<br>p = %{y:.1f} kPa<extra></extra>"))
    fig.add_trace(go.Scatter(x=[-B / 2, B / 2, 0], y=[res["p_max"], res["p_max"], res["p_min"]], mode="markers+text",
                             marker=dict(size=10, color=INK), showlegend=False,
                             text=[f"p<sub>max</sub> {res['p_max']:.0f}", "", f"p<sub>min</sub> {res['p_min']:.0f}"],
                             textposition=["bottom right", "bottom left", "bottom center"], hoverinfo="skip"))
    fig.add_hline(y=res["p"], line_dash="dash", line_color=BLUE,
                  annotation_text=f"Mean (P + W<sub>f</sub>)/A = {res['p']:.0f} kPa", annotation_position="top left")
    fig.add_hline(y=res["qu"], line_dash="dot", line_color=RED,
                  annotation_text=f"q<sub>ult</sub> = {res['qu']:.0f} kPa", annotation_position="bottom left")
    fig.add_shape(type="rect", x0=-B / 2, x1=B / 2, y0=-0.06 * res["qu"], y1=0, fillcolor="#D5DBE3",
                  line=dict(color=INK, width=1.5))
    fig.update_yaxes(autorange="reversed", title="Contact pressure p (kPa)")
    fig.update_xaxes(title="Distance from footing centre across B (m)")
    return style(fig, 420)


def fig_settlement(res):
    names = ["Linear elastic<br>(analytical)", "Maximum<br>(calibrated)", "Minimum<br>(calibrated)"]
    v = [res["s_lin"] * 10, res["s_max"] * 10, res["s_min"] * 10]
    colors = [GREY, RED if v[1] > SETTLEMENT_LIMIT_MM else BLUE, "#6F9BD1"]
    fig = go.Figure(go.Bar(x=names, y=v, text=[f"{x:.1f} mm" for x in v], textposition="outside", width=0.5,
                           marker=dict(color=colors, line=dict(color=INK, width=1)),
                           hovertemplate="%{x}: %{y:.2f} mm<extra></extra>"))
    fig.add_hline(y=SETTLEMENT_LIMIT_MM, line_dash="dash", line_color=RED,
                  annotation_text="Permissible 25 mm", annotation_position="top right")
    fig.update_yaxes(title="Settlement s (mm)", range=[0, max(max(v), SETTLEMENT_LIMIT_MM) * 1.25])
    return style(fig, 380, showlegend=False)


def fig_limit_depth(res, gamma, Df):
    B, L, p = res["B"], res["L"], res["p"]
    z = np.linspace(0.05, max(res["zl"] - Df, 1) * 1.6, 80)
    sz = np.array([sigma_z(p, L, B, CHAR * L, CHAR * B, zi) for zi in z])
    sv = 0.2 * gamma * (Df + z)
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=Df, fillcolor="#EADFC8", opacity=0.45, line_width=0)
    fig.add_annotation(x=1, xref="paper", y=Df / 2, text="above foundation level (D<sub>f</sub>)",
                       showarrow=False, xanchor="right", font=dict(size=12, color="#6E5B35"))
    fig.add_trace(go.Scatter(x=sz, y=Df + z, name="Stress from footing σ<sub>z</sub>",
                             line=dict(width=3, color=BLUE), hovertemplate="σz = %{x:.1f} kPa at %{y:.2f} m<extra></extra>"))
    fig.add_trace(go.Scatter(x=sv, y=Df + z, name="0.2 × overburden stress 0.2γz",
                             line=dict(width=3, color=ORANGE), hovertemplate="0.2γz = %{x:.1f} kPa at %{y:.2f} m<extra></extra>"))
    s_at = 0.2 * gamma * res["zl"]
    fig.add_trace(go.Scatter(x=[s_at], y=[res["zl"]], mode="markers", marker=dict(size=12, color=RED, symbol="diamond"),
                             name=f"Limit depth z<sub>l</sub> = {res['zl']:.2f} m"))
    fig.add_hline(y=res["zl"], line_dash="dash", line_color=RED)
    fig.update_yaxes(autorange="reversed", title="Depth below ground (m)", range=[float(Df + z[-1]), 0])
    fig.update_xaxes(title="Vertical stress (kPa)")
    return style(fig, 440)


def plot(fig):
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# 5. Result tabs
# ---------------------------------------------------------------------------
tabs = st.tabs(["Overview", "Footing size", "Bearing capacity", "Contact pressure",
                "Settlement", "Limit depth", "ML prediction", "Method & disclaimer"])

with tabs[0]:
    st.subheader("Summary")
    s_mm = res["s_max"] * 10
    bearing_ok = res["p"] <= res["q_allow"]          # (P + W_f)/A <= q_u/FS, the sizing criterion
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(r"Footing $B \times L$ (m)", f"{res['B']:.2f} × {res['L']:.2f}")
    c2.metric(r"$q_{\mathrm{ult}}$ (kPa)", f"{res['qu']:.1f}")
    c3.metric(r"Max settlement $s_{\mathrm{max}}$ (mm)", f"{s_mm:.1f}")
    c4.metric(r"Limit depth $z_l$ (m)", f"{res['zl']:.2f}")
    st.markdown(badge(bearing_ok, "Bearing check") + badge(s_mm <= SETTLEMENT_LIMIT_MM, "Settlement ≤ 25 mm"),
                unsafe_allow_html=True)
    o1, o2 = st.columns([1, 1.6])
    o1.markdown(md_table(["Quantity", "Value"], [
        [r"Footing $B \times L$", f"{res['B']:.2f} × {res['L']:.2f} m"],
        [r"Ultimate bearing capacity $q_{\mathrm{ult}}$", f"{res['qu']:.1f} kPa"],
        [r"Allowable $q_{\mathrm{all}} = \frac{q_{\mathrm{ult}}}{FS}$", f"{res['q_allow']:.1f} kPa"],
        [r"Mean contact pressure $\frac{P + W_f}{A}$", f"{res['p']:.1f} kPa"],
        [r"Maximum contact pressure $p_{\mathrm{max}}$", f"{res['p_max']:.1f} kPa"],
        [r"Minimum contact pressure $p_{\mathrm{min}}$", f"{res['p_min']:.1f} kPa"],
        [r"Maximum settlement $s_{\mathrm{max}}$", f"{res['s_max'] * 10:.2f} mm"],
        [r"Minimum settlement $s_{\mathrm{min}}$", f"{res['s_min'] * 10:.2f} mm"],
        [r"Limit depth $z_l$ (below ground)", f"{res['zl']:.2f} m"]]))
    o2.pyplot(fig_footing(res, Df, P))

with tabs[1]:
    st.subheader("Footing size")
    if own:
        st.write("Dimensions entered by the user.")
    else:
        st.markdown("Smallest width $B$ (0.1 m steps, at least 1.0 m) that satisfies")
        st.latex(r"\frac{P}{B\,L} \;\le\; \frac{q_{\mathrm{ult}}}{FS}, \qquad L = \frac{L}{B}\cdot B")
    st.markdown(md_table(["Quantity", "Value"], [
        ["Width $B$", f"{res['B']:.2f} m"], ["Length $L$", f"{res['L']:.2f} m"],
        [r"Area $A = B \times L$", f"{res['A']:.3f} m²"], ["Thickness $d$", f"{D_SLAB} m"],
        [r"Self-weight $W_f = \gamma_c\,A\,d$", f"{res['W_f']:.1f} kN"]]))
    st.write("")
    show(fig_footing(res, Df, P), 0.85)

with tabs[2]:
    st.subheader("Bearing capacity (Meyerhof)")
    q_net_app = res["p"] - gamma * Df
    q_net_allow = (res["qu"] - gamma * Df) / FS
    st.markdown(md_table(["Quantity", "Value (kPa)"], [
        [r"Ultimate bearing capacity (gross) $q_{\mathrm{ult}}$", f"{res['qu']:.1f}"],
        [r"Allowable $\frac{q_{\mathrm{ult}}}{FS}$", f"{res['q_allow']:.1f}"],
        [r"$\frac{P}{A}$ (without self-weight)", f"{P / res['A']:.1f}"],
        [r"$\frac{P + W_f}{A}$", f"{res['p']:.1f}"],
        [r"Net applied $\frac{P + W_f}{A} - \gamma D_f$", f"{q_net_app:.1f}"],
        [r"Net allowable $\frac{q_{\mathrm{ult}} - \gamma D_f}{FS}$", f"{q_net_allow:.1f}"]]))
    gross_ok = res["p"] <= res["q_allow"]
    st.latex(r"\frac{P + W_f}{A} = %.1f \;%s\; \frac{q_{\mathrm{ult}}}{FS} = %.1f\ \text{kPa}"
             % (res["p"], r"\le" if gross_ok else ">", res["q_allow"]))
    st.markdown(badge(gross_ok, "Bearing check (self-weight included)"), unsafe_allow_html=True)
    st.caption("The footing is sized with this check. The net values above are shown for information. "
               "p_max is a local edge pressure: p_max > q_ult warns of local yielding, not overall bearing failure.")

with tabs[3]:
    st.subheader("Contact pressure")
    st.markdown(md_table(["Quantity", "Value (kPa)"], [
        [r"Mean $p = \frac{P + W_f}{A}$", f"{res['p']:.1f}"],
        [r"Maximum $p_{\mathrm{max}}$ (edge, corner nodes excluded)", f"{res['p_max']:.1f}"],
        [r"Minimum $p_{\mathrm{min}}$ (centre)", f"{res['p_min']:.1f}"]]))
    plot(fig_contact(res))
    if res["p_max"] > res["qu"]:
        st.warning(rf"Warning: the calculated edge pressure $p_{{\mathrm{{max}}}}$ = {res['p_max']:.0f} kPa exceeds "
                   rf"$q_{{\mathrm{{ult}}}}$ = {res['qu']:.0f} kPa. Local yielding at the footing edge is likely; "
                   "check the bearing capacity in more detail (or enlarge the footing) before using this design.")
    st.markdown(rf"Relative stiffness $K_r$ = {res['K']['Kr']:.1f};  $p_{{\mathrm{{max}}}}$ = {res['K']['K_pmax']:.3f} × $p$,  "
                rf"$p_{{\mathrm{{min}}}}$ = {res['K']['K_pmin']:.3f} × $p$ (ELPLA calibration factors from 11 linear cases).")

with tabs[4]:
    st.subheader("Settlement")
    st.markdown(md_table(["Quantity", "Value (mm)"], [
        [r"Linear elastic (analytical) $s_{\mathrm{lin}}$", f"{res['s_lin'] * 10:.2f}"],
        [r"Maximum (calibrated) $s_{\mathrm{max}}$", f"{res['s_max'] * 10:.2f}"],
        [r"Minimum (calibrated) $s_{\mathrm{min}}$", f"{res['s_min'] * 10:.2f}"]]))
    plot(fig_settlement(res))
    st.markdown(rf"Soil modulus $E_s$ = {res['E']:,.0f} kN/m², $\nu$ = {res['nu']} (assumed correlation).")
    if soil == "Clay":
        st.warning("Elastic settlement only. Consolidation settlement of clay is not included.")

with tabs[5]:
    st.subheader("Limit depth")
    st.markdown(rf"$z_l$ = **{res['zl']:.2f} m** below ground: the depth where the stress from the footing "
                r"falls to 20 % of the overburden stress, $\sigma_z = 0.2\,\gamma z$ (characteristic point, 0.5 m steps).")
    plot(fig_limit_depth(res, gamma, Df))
    if res["zl"] > LAYER_DEPTH:
        st.warning("Limit depth is below the 10 m soil layer used in the model.")

with tabs[6]:
    st.subheader("Machine-learning prediction")
    if not 1.0 - 1e-9 <= res["L"] / res["B"] <= 1.5 + 1e-9:
        st.warning(rf"$\frac{{L}}{{B}}$ = {res['L'] / res['B']:.2f} is outside the training range 1.0–1.5, so these "
                   "ML predictions are extrapolations. Use the calculated values in the other tabs.")
    try:
        loaded = load_models()
    except Exception as err:
        loaded = None
        st.error(f"The ML models could not be loaded ({type(err).__name__}). The calculated results in the other tabs are not affected.")
    if loaded is None:
        st.info("No trained models in the models/ folder yet.")
    else:
        feats, models, problems = loaded
        if problems:
            st.warning("Some ML models could not be loaded (check the library versions in requirements.txt): "
                       + "; ".join(problems))
        x = pd.DataFrame([{ "Soil_code": int(soil == "Clay"), "P (kN)": P, "φ (°)": phi,
                            "c (kPa)": c, "γ (kN/m³)": gamma, "Df (m)": Df, "L/B": res["L"] / res["B"],
                            "FS": FS, "B (m)": res["B"], "L (m)": res["L"]}])[feats]
        calc = {"q_ult (kPa)": res["qu"], "Contact p max (kPa)": res["p_max"],
                "Contact p min (kPa)": res["p_min"], "Settlement max (cm)": res["s_max"],
                "Settlement min (cm)": res["s_min"], "Limit depth (m)": res["zl"]}
        rows = []
        for t, m in models.items():
            pred = float(m.predict(x)[0])
            rows.append({"Output": t, "Calculated": calc[t], "ML predicted": pred,
                         "Difference (%)": (pred - calc[t]) / calc[t] * 100})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        if rows:
            dfr = pd.DataFrame(rows)
            names = [o.split(" (")[0] for o in dfr["Output"]]
            fig = go.Figure([go.Bar(name="Calculated (formula)", x=names, y=[100] * len(dfr), marker_color="#9DB7D5"),
                             go.Bar(name="ML prediction", x=names, y=dfr["ML predicted"] / dfr["Calculated"] * 100,
                                    marker_color="#E8913A",
                                    text=[f"{v:+.1f} %" for v in dfr["Difference (%)"]], textposition="outside")])
            fig.update_layout(barmode="group", height=380, yaxis_title="% of calculated value", yaxis_range=[0, 125],
                              margin=dict(t=30))
            plot(style(fig, 400))
        st.caption("Models trained on the simulated dataset; best model per output "
                   "(XGBoost or Gradient Boosting).")

with tabs[7]:
    st.subheader("How it is calculated")
    st.markdown("**1. Bearing capacity: Meyerhof (1963), gross**")
    st.latex(r"q_{\mathrm{ult}} = c\,N_c\,s_c\,d_c \;+\; q\,N_q\,s_q\,d_q \;+\; \tfrac{1}{2}\,\gamma\,B\,N_\gamma\,s_\gamma\,d_\gamma,"
             r"\qquad q = \gamma D_f")
    st.latex(r"N_q = e^{\pi\tan\phi}\,\tan^2\!\left(45^\circ+\tfrac{\phi}{2}\right),\quad N_c=(N_q-1)\cot\phi,"
             r"\quad N_\gamma=(N_q-1)\tan(1.4\phi)")
    st.latex(r"s_c = 1+0.2K_p\frac{B}{L},\qquad s_q=s_\gamma=1+0.1K_p\frac{B}{L},\qquad "
             r"K_p=\tan^2\!\left(45^\circ+\tfrac{\phi}{2}\right)")
    st.latex(r"d_c = 1+0.2\sqrt{K_p}\,\frac{D_f}{B},\qquad d_q=d_\gamma=1+0.1\sqrt{K_p}\,\frac{D_f}{B}")
    st.markdown(r"For $\phi = 0$: $N_c$ = 5.14, $N_q$ = 1, $N_\gamma$ = 0 and $s_q = d_q = 1$.")
    st.latex(r"q_{\mathrm{all}} = \frac{q_{\mathrm{ult}}}{FS}")
    st.markdown("**2. Contact pressure**")
    st.latex(r"p = \frac{P + W_f}{A},\qquad p_{\mathrm{max}} = K_{\mathrm{max}}\,p,\qquad p_{\mathrm{min}} = K_{\mathrm{min}}\,p")
    st.latex(r"K = a + b\,\ln K_r,\qquad K_r = \frac{E_c}{E_s}\left(\frac{d}{B}\right)^3")
    st.markdown(r"$a$ and $b$ (separately for $K_{\mathrm{max}}$ and $K_{\mathrm{min}}$) fitted to the linear ELPLA runs (corner nodes excluded).")
    st.markdown("**3. Settlement**")
    st.latex(r"s_{\mathrm{lin}} = \int_{0}^{z_l - D_f} \frac{\sigma_z(z)}{E_{\mathrm{oed}}}\,dz,\qquad "
             r"E_{\mathrm{oed}} = \frac{E_s(1-\nu)}{(1+\nu)(1-2\nu)},\qquad s_{\mathrm{max}} = K_{s,\mathrm{max}}\,s_{\mathrm{lin}}")
    st.markdown(r"$\sigma_z$ is the Boussinesq stress under the characteristic point (0.37$L$, 0.37$B$ from the centre); "
                r"$K_{s,\mathrm{max}}$ and $K_{s,\mathrm{min}}$ are the ELPLA calibration factors for each soil type.")
    st.markdown("**4. Limit depth**")
    st.latex(r"\sigma_z(z_l) = 0.2\,\gamma\,z_l")
    st.markdown(r"**ELPLA model:** footing thickness $d$ = 0.5 m, concrete $E_c$ = 2×10⁷ kN/m², one soil layer to 10 m, "
                "groundwater at 20 m, method 7 (modulus of compressibility, elimination), linear subsoil model.")

    st.subheader("Project report")
    report = HERE / "static" / "Final_Report.pdf"
    if report.exists():
        r1, r2 = st.columns(2)
        r1.link_button("View report (PDF)", "app/static/Final_Report.pdf", width="stretch")
        r2.download_button("Download report (PDF)", report.read_bytes(), file_name="Final_Report.pdf",
                           mime="application/pdf", width="stretch")
    else:
        st.info("The report PDF is not included in this copy of the app.")

    st.subheader("Disclaimer")
    st.warning("""**Note.** This application is intended for the preliminary sizing of isolated footings and for
academic use. Bearing capacity is computed with Meyerhof's equation; contact pressure and settlement are elastic
estimates corrected with factors calibrated against ELPLA analyses. Soil moduli are taken from correlations and are
not site-specific, and consolidation settlement of clay is not included. Results apply only within the stated input
ranges. The output does not replace a site investigation or a detailed design to the relevant codes
(IS 6403 and IS 8009 Part 1), and any design must be checked by a qualified geotechnical engineer.""")

footer()
