"""Every table and figure the paper takes from the runs, written to paper/.

    python analysis/make_paper.py

Reads results/<run>/ (metrics.json, trace.nc) and writes
  paper/tables/   LaTeX rows for Table 3 (model comparison), Table 6 (the 6-Planet-H solution),
                  the planet-f period comparison and Appendix C, and numbers.txt with the numbers
                  quoted in the text (convergence, robustness checks)
  paper/figures/  the transit, RV and corner-plot figures, under the file names the manuscript uses
Medians with 16th-84th percentile intervals unless noted. Figures are drawn at the 6-Planet-H best
fit, which takes a few minutes to compute the first time and is then cached in
results/main_H6/best_fit.json.

The radii and densities of the non-transiting planets (marked ** in Table 6) use our own
implementation of the Chen & Kipping (2017) relation; the paper quotes the Forecaster package's
values, which differ within the relation's scatter.
"""
import contextlib
import functools
import json
import pathlib
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import arviz as az  # noqa: E402  (imported after the filter: arviz warns on import)
import astropy.units as u  # noqa: E402
import celerite2  # noqa: E402
import corner  # noqa: E402
import exoplanet as xo  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from celerite2 import terms  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hd219134.data import load_data  # noqa: E402
from hd219134.runs import RUNS, RUNS_BY_ID, prepare_data  # noqa: E402

RESULTS = ROOT / "results"
TABLES = ROOT / "paper" / "tables"
FIGURES = ROOT / "paper" / "figures"
X_REF = 2450000.0
G, M_SUN, R_SUN, M_EARTH, R_EARTH, AU = 6.674e-8, 1.989e33, 6.957e10, 5.972e27, 6.3781e8, 1.496e13   # cgs; IAU R_earth
R_EARTH_PER_R_SUN = R_SUN / R_EARTH
DAY = 86400.0
RNG = np.random.default_rng(219134)


# ================================================================ tables

@functools.cache
def metrics(run):
    return json.loads((RESULTS / run / "metrics.json").read_text(encoding="utf-8"))


@functools.cache
def draws(run):
    """Flattened posterior draws; per-planet variables as (n_draw, n_planet)."""
    post = az.from_netcdf(RESULTS / run / "trace.nc").posterior
    out = {}
    for name, da in post.data_vars.items():
        v = da.values
        out[name] = v.reshape(-1, *v.shape[2:])
    return out, metrics(run)["run"]["planets"]


def sig_round(err, nsig=2):
    """Decimal places that give `nsig` significant figures to `err`."""
    if err <= 0 or not np.isfinite(err):
        return 3
    return max(0, nsig - 1 - int(np.floor(np.log10(err))))


def fmt(x, nsig=2, dec=None):
    """Median with +/- 16-84% errors, as LaTeX."""
    lo, med, hi = np.percentile(x, [16, 50, 84])
    up, dn = hi - med, med - lo
    d = dec if dec is not None else sig_round(min(up, dn), nsig)
    if f"{up:.{d}f}" == f"{dn:.{d}f}":
        return f"${med:.{d}f} \\pm {up:.{d}f}$"
    return f"${med:.{d}f}^{{+{up:.{d}f}}}_{{-{dn:.{d}f}}}$"


def pm_(x, nsig=2):
    """Median +/- symmetric (mean of the two half-widths), plain text."""
    lo, med, hi = np.percentile(x, [16, 50, 84])
    e = 0.5 * (hi - lo)
    d = sig_round(e, nsig)
    return f"{med:.{d}f} \\pm {e:.{d}f}"


# ---------------------------------------------------------------- Chen & Kipping (2017) mass-radius
# Forecaster's relation (posterior-median hyperparameters, Table 1 of Chen & Kipping 2017):
# log10 R = log10 C_j + S_j log10 M, continuous at the transitions, with intrinsic scatter sigma_j (dex).
CK_T = [np.log10(2.04), np.log10(0.414 * 317.83), np.log10(0.0800 * 332946.0)]   # log10 M_earth
CK_S = [0.2790, 0.589, -0.044, 0.881]
CK_SIG = [0.0403, 0.146, 0.0737, 0.0441]
CK_C = [np.log10(1.008)]
for j in range(3):
    CK_C.append(CK_C[j] + (CK_S[j] - CK_S[j + 1]) * CK_T[j])


def forecast_radius(m_earth):
    """Radius draws [R_earth] for mass draws [M_earth], including the relation's intrinsic scatter."""
    logm = np.log10(m_earth)
    j = np.searchsorted(CK_T, logm)
    logr = np.take(CK_C, j) + np.take(CK_S, j) * logm + RNG.normal(0, 1, logm.shape) * np.take(CK_SIG, j)
    return 10 ** logr


def density(m_earth, r_earth):
    return m_earth * M_EARTH / (4 / 3 * np.pi * (r_earth * R_EARTH) ** 3)


# ---------------------------------------------------------------- tables
MAIN = [r for r in RUNS if r.group == "main"]       # Table 3, in its order
SOURCE = {"main_H6": r"\citet{Harada2025}", "main_V6": r"\citet{Vogt2015}", "main_M4": r"\citet{Motalebi2015}",
          "main_G4": r"\citet{Gillon2017}"}


def model_selection():
    ref = metrics("main_H6")
    print(f"% reference 6-Planet-H: ln L-hat = {ref['ll_hat']:.1f}, BIC = {ref['bic']:.1f}, n = {ref['n_obs']}")
    for r in MAIN:
        m = metrics(r.id)
        print(f"    {r.name:10s} & {', '.join(r.planets):16s} & {SOURCE.get(r.id, '--'):20s} & {m['k']} & "
              f"${m['ll_hat'] - ref['ll_hat']:+.1f}$ & ${m['bic'] - ref['bic']:+.1f}$ \\\\")


def convergence():
    """R-hat and ESS of each configuration, over all parameters and without the circular planets."""
    for r in MAIN:
        c = metrics(r.id)["convergence"]
        print(f"% {r.name:10s} R-hat max {c['rhat_max']:.3f} (without circular planets {c['rhat_core']:.3f}), "
              f"ESS min {c['ess_bulk_min']:.0f} ({c['ess_core']:.0f}), divergences {c['divergences']}")


def solution():
    d, names = draws("main_H6")
    n_draw = d["period"].shape[0]
    P, t0, e, w = d["period"], d["t0"], d["ecc"], d["omega"]
    m_pl, K, b = d["m_pl"], d["K"], d["b_all"]
    ms, rs = d["m_star"][:, None], d["r_star"][:, None]
    a = (G * (ms * M_SUN + m_pl * M_EARTH) * (P * DAY) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)       # cm
    ome2 = 1 - e ** 2
    cos_i = b * (1 + e * np.sin(w)) / ome2 * rs * R_SUN / a
    inc = np.degrees(np.arccos(cos_i))
    sin_i = np.sqrt(1 - cos_i ** 2)
    circular = metrics("main_H6")["run"]["circular"]
    nt = d["ror"].shape[1]
    k = d["ror"]
    r_earth = d["r_pl"] * R_SUN / R_EARTH
    t14 = (P[:, :nt] / np.pi * np.arcsin(rs * R_SUN / a[:, :nt] * np.sqrt((1 + k) ** 2 - b[:, :nt] ** 2)
                                          / sin_i[:, :nt]) * np.sqrt(ome2[:, :nt]) / (1 + e[:, :nt] * np.sin(w[:, :nt])))
    depth = d["ror"] ** 2      # (Rp/R*)^2, as in the draft; the fitted dip is shallower (b is grazing)

    rows = {}
    for j, p in enumerate(names):
        tr, circ = j < nt, p in circular
        r = {}
        r["P"] = fmt(P[:, j], 2)
        r["Tc"] = fmt(t0[:, j] + X_REF, 2)
        r["i"] = fmt(inc[:, j]) if tr else r"\tablenotemark{*}$90$"
        r["e"] = r"\tablenotemark{*}$0$" if circ else fmt(e[:, j])
        r["w"] = "--" if circ else fmt(np.degrees(w[:, j]), dec=1)
        r["a"] = fmt(a[:, j] / AU)
        r["depth"] = fmt(depth[:, j]) if tr else "--"
        r["T14"] = fmt(t14[:, j]) if tr else "--"
        r["b"] = fmt(b[:, j]) if tr else r"\tablenotemark{*}$0$"
        r["K"] = fmt(K[:, j])
        msini = m_pl[:, j] * sin_i[:, j]
        if tr:
            r["rho"] = fmt(density(m_pl[:, j], r_earth[:, j]))
            r["R"] = fmt(r_earth[:, j])
            r["M"] = fmt(m_pl[:, j])
        else:
            rf = forecast_radius(msini)
            r["R"] = r"\tablenotemark{**}" + fmt(rf)
            r["rho"] = r"\tablenotemark{**}" + f"${density(np.median(msini), np.median(rf)):.3f}$"
            r["M"] = "--"
        r["msini"] = fmt(msini)
        rows[p] = r

    labels = [("P", r"Period~[days]"), ("Tc", r"$T_{\mathrm{C}}~\mathrm{[BJD_{TDB}]}$"), ("i", "i [deg]"),
              ("e", "$e$"), ("w", r"$\omega$~[deg]"), ("a", "a~[au]"), ("depth", r"$\delta_{TESS}$ [frac]"),
              ("T14", r"$T_{14}$ [days]"), ("b", "$b$"), ("K", r"$K~[\mathrm{m/s}]$"),
              ("rho", r"$\rho_{\mathrm{P}}~[\mathrm{g\,cm^{-3}}]$"), ("R", r"\rplan~[\rearth]"),
              ("msini", r"$m\sin{i}$~[\mearth]"), ("M", r"\mplan~[\mearth]")]
    print("% planets: " + " ".join(names) + f"  ({n_draw} draws)")
    for key, lab in labels:
        print(f"        {lab} & " + " & ".join(rows[p][key] for p in names) + r" \\")
    print(f"        \\mstar~[\\msun] & & & {fmt(d['m_star'])} \\\\")
    print(f"        \\rstar~[\\rsun] & & & {fmt(d['r_star'])}")
    print(f"% C_act = {fmt(d['C_activity'])} m/s; P_rot = {fmt(d['P_rot'])} d")


def f_periods():
    ref = None
    rows = []
    for run, name in [("main_H6", "6-Planet-H"), ("main_V6", "6-Planet-V"), ("main_G4", "4-Planet-G")]:
        d, names = draws(run)
        P = d["period"][:, names.index("f")]
        lo, med, hi = np.percentile(P, [16, 50, 84])
        s = 0.5 * (hi - lo)
        ref = ref or (med, s)
        rows.append((name, fmt(P, 2, dec=4), med, s))
    lit = [(r"\citet{Vogt2015}", 22.805, 0.005), (r"\citet{Gillon2017}", 22.717, 0.015),
           (r"\citet{Rosenthal2021}", 22.795, 0.005), (r"\citet{Harada2025}", 22.793, 0.005)]
    for name, txt, med, s in rows:
        print(f"        {name} & {txt} & ${abs(med - ref[0]) / np.hypot(s, ref[1]):.2f}$ \\\\")
    for name, med, s in lit:
        print(f"        {name} & ${med:.3f} \\pm {s:.3f}$ & ${abs(med - ref[0]) / np.hypot(s, ref[1]):.2f}$ \\\\")


def conjunction(run, planet, epoch=2457000.0):
    """Draws of planet's conjunction time nearest epoch (BJD), relative to epoch [d]. The orbit
    number is fixed from main_H6 so that every run is compared at the same conjunction."""
    d, names = draws(run)
    j = names.index(planet)
    d0, n0 = draws("main_H6")
    k = n0.index(planet)
    n = np.round((epoch - X_REF - np.median(d0["t0"][:, k])) / np.median(d0["period"][:, k]))
    return d["t0"][:, j] + n * d["period"][:, j] - (epoch - X_REF)


def robustness():
    """The numbers of the robustness subsection (paper Section 5)."""
    m = {r: metrics(r) for r in ["main_M4", "main_H6", "main_P5", "test_M4+f", "test_M4+g", "test_H6_ecc",
                                 "test_H6_broadProt", "test_M4_broadProt"]}
    K = lambda run, p: draws(run)[0]["K"][:, draws(run)[1].index(p)]
    dll = lambda a, b: m[a]["ll_hat"] - m[b]["ll_hat"]
    dbic = lambda a, b: m[a]["bic"] - m[b]["bic"]
    hw = lambda x: 0.5 * np.subtract(*np.percentile(x, [84, 16]))   # 68% half-width, as quoted
    sig = lambda a, b: (np.median(a) - np.median(b)) / np.hypot(hw(a), hw(b))

    print("% 1. f and i one at a time, added to 4-Planet-M")
    for run, p in [("test_M4+f", "f"), ("main_P5", "i"), ("test_M4+g", "g")]:
        print(f"%    + {p}: d ln L-hat {dll(run, 'main_M4'):+.1f}, dBIC {dbic(run, 'main_M4'):+.1f}, "
              f"K_{p} {pm_(K(run, p))}, 2.5% {np.percentile(K(run, p), 2.5):.2f}")
    print(f"%    6-Planet-H: d ln L-hat {dll('main_H6', 'main_M4'):+.1f}")

    print("% 2. injections (x = injected planet, K = 2.3 m/s)")
    for r in ["inject_22.56d", "inject_22.56d_phase0.25", "inject_27d"]:
        print(f"%    {r}: K_x {pm_(K(r, 'x'))}, K_f {pm_(K(r, 'f'))}")

    print("% 3. broad P_rot prior, U(10, 60) d")
    for run in ["test_M4_broadProt", "test_H6_broadProt"]:
        P = draws(run)[0]["P_rot"]
        lo, hi = az.hdi(P, hdi_prob=0.94)
        print(f"%    {run}: P_rot {pm_(P)} d (94% HDI {lo:.1f}-{hi:.1f})")
    print(f"%    K_f {pm_(K('test_H6_broadProt', 'f'))}; dBIC H6 - M4 (both broad) "
          f"{dbic('test_H6_broadProt', 'test_M4_broadProt'):+.1f}; broad - main_H6 {dbic('test_H6_broadProt', 'main_H6'):+.1f}")

    print("% 4. RVs split at BJD 2457000")
    for p in ["f", "i"]:
        early, late = draws("test_H6_early"), draws("test_H6_late")
        Pe, Pl = (d["period"][:, n.index(p)] for d, n in (early, late))
        Ke, Kl = K("test_H6_early", p), K("test_H6_late", p)
        ce, cl = conjunction("test_H6_early", p), conjunction("test_H6_late", p)
        print(f"%    {p}: K {pm_(Ke)} / {pm_(Kl)} ({sig(Ke, Kl):+.1f} sigma), P {pm_(Pe)} / {pm_(Pl)} "
              f"({sig(Pe, Pl):+.1f} sigma), conjunctions differ by {np.median(ce) - np.median(cl):+.1f} "
              f"+/- {np.hypot(hw(ce), hw(cl)):.1f} d")

    print("% 5. f and i eccentric")
    e, names = draws("test_H6_ecc")[0]["ecc"], draws("test_H6_ecc")[1]
    print(f"%    d ln L-hat {dll('test_H6_ecc', 'main_H6'):+.1f}, dBIC {dbic('test_H6_ecc', 'main_H6'):+.1f}, "
          f"e_f 95% < {np.percentile(e[:, names.index('f')], 95):.2f}, e_i 95% < {np.percentile(e[:, names.index('i')], 95):.2f}, "
          f"K_f {pm_(K('test_H6_ecc', 'f'))}, K_i {pm_(K('test_H6_ecc', 'i'))}")


# ---------------------------------------------------------------- Appendix C comparison tables
APP_RUNS = [("main_H6", "6-Planet-H"), ("main_V6", "6-Planet-V"), ("main_P5", "5-Planet-2"),
            ("main_M4", "4-Planet-M"), ("main_G4", "4-Planet-G")]
NA = None      # "\cdots" in the table
FIXED0 = "fixed"   # e = 0 (fixed)

# Literature rows: (value, error) or (value, +error, -error) strings per column, exactly as in
# the papers' tables (compiled in the authors' lit_data CSVs). Planet i:
# Harada et al. (2025, Table 5, "HD 219134.04") and Hirsch et al. (2021, Table 5, their "g" at 192 d).
# Hirsch's M sin i is converted from M_J (x 317.83), for f and i.
C = r"\cite"
APP_LIT = {
    "b": [(C + "{Gillon2017}", [("3.092926", "0.000010"), ("1.602", "0.055"), FIXED0, ("0.9245", "0.0060"), ("85.05", "0.09"), ("2.381", "0.075"), NA]),
          (C + "{Harada2025}", [("3.092926", "0.000068", "0.000067"), NA, ("0.121", "0.084", "0.077"), NA, NA, ("2.12", "0.16"), ("3.73", "0.34", "0.33")]),
          (C + "{Rosenthal2021}", [("3.092947", "0.000076", "0.000079"), NA, ("0.0630", "0.0700", "0.0450"), NA, NA, ("2.13", "0.16", "0.17"), ("4.13", "0.32", "0.35")]),
          (C + "{Seager2021}", [("3.092920", "0.000011"), ("1.533", "0.097", "0.078"), NA, ("0.9293", "0.0045", "0.0051"), ("85.008", "0.091"), NA, NA]),
          (C + "{Motalebi2015}", [("3.0935", "0.0003"), ("1.606", "0.086"), ("0.020", "0.120", "0.000"), ("0.920", "0.010"), ("85.058", "0.080"), ("2.25", "0.22"), ("4.32", "0.44")]),
          (C + "{Vogt2015}", [("3.0931", "0.0001"), NA, FIXED0, NA, NA, ("1.9", "0.2"), ("3.8", "0.3")])],
    "c": [(C + "{Gillon2017}", [("6.76458", "0.00033"), ("1.511", "0.047"), ("0.0620", "0.0390"), ("0.813", "0.025"), ("87.28", "0.10"), ("1.697", "0.075"), NA]),
          (C + "{Harada2025}", [("6.76379", "0.00059", "0.00057"), NA, ("0.18", "0.13", "0.12"), NA, NA, ("1.39", "0.18", "0.17"), ("3.12", "0.42", "0.40")]),
          (C + "{Rosenthal2021}", [("6.76406", "0.00093", "0.00076"), NA, ("0.16", "0.12", "0.11"), NA, NA, ("1.44", "0.18"), ("3.56", "0.44")]),
          (C + "{Seager2021}", [("6.765149", "0.000033", "0.000036"), ("1.507", "0.074", "0.060"), NA, ("0.8479", "0.0079", "0.0084"), ("87.304", "0.059"), NA, NA]),
          (C + "{Motalebi2015}", [("6.767", "0.004"), NA, ("0.080", "0.450", "0.010"), NA, NA, ("1.14", "0.38", "0.23"), ("2.78", "0.61")]),
          (C + "{Vogt2015}", [("6.7635", "0.0006"), NA, FIXED0, NA, NA, ("1.4", "0.2"), ("3.5", "0.6")])],
    "d": [(C + "{Gillon2017}", [("46.859", "0.028"), ("0.138", "0.025"), ("3.34", "0.11"), NA]),
          (C + "{Harada2025}", [("46.7430", "0.0100", "0.0098"), ("0.048", "0.044", "0.033"), ("3.53", "0.17"), ("15.5", "1.1", "1.0")]),
          (C + "{Rosenthal2021}", [("46.734", "0.012"), ("0.0770", "0.0550", "0.0500"), ("3.43", "0.20", "0.18"), ("16.4", "1.0")]),
          (C + "{Motalebi2015}", [("46.66", "0.08"), ("0.46", "0.11"), ("2.10", "0.30"), ("8.940", "1.130")]),
          (C + "{Vogt2015}", [("46.71", "0.01"), FIXED0, ("4.4", "0.2"), ("21", "1")])],
    "f": [(C + "{Gillon2017}", [("22.717", "0.015"), ("0.148", "0.047"), ("1.92", "0.10"), NA]),
          (C + "{Harada2025}", [("22.7931", "0.0049", "0.0052"), ("0.0630", "0.0690", "0.0450"), ("1.87", "0.16"), ("6.43", "0.66", "0.64")]),
          (C + "{Hirsch2021}", [("22.794", "0.006"), ("0.08", "0.08", "0.05"), ("2.1", "0.2"), ("7.9", "0.6")]),
          (C + "{Rosenthal2021}", [("22.7945", "0.0047", "0.0056"), ("0.0720", "0.0780", "0.0510"), ("2.05", "0.19", "0.18"), ("7.72", "0.73", "0.70")]),
          (C + "{Vogt2015}", [("22.805", "0.005"), FIXED0, ("2.3", "0.2"), ("8.9", "1.0")])],
    "i": [(C + "{Harada2025}", [("192.32", "0.45", "0.39"), ("0.07", "0.08", "0.049"), ("2.03", "0.17"), ("14.2", "1.4")]),
          (C + "{Hirsch2021}", [("192.0", "0.5", "0.4"), ("0.16", "0.1"), ("2.0", "0.2"), ("15.3", "1.6")])],
    "h": [(C + "{Vogt2015}", [("2247", "43"), ("0.06", "0.04"), ("6.1", "0.3"), ("108", "6")]),
          (C + "{Harada2025}", [("2090.0", "14.0"), ("0.05", "0.03"), ("5.7", "0.2"), ("88.0", "5.4", "5.3")]),
          (C + "{Rosenthal2021}", [("2104", "16", "17"), ("0.025", "0.027", "0.018"), ("5.73", "0.22", "0.23"), ("97.9", "4.4")]),
          (C + "{Johnson2016}", [("2146", "64"), ("0.06", None), ("4.42", "0.62"), ("76.3", "10.8")]),
          (C + "{Motalebi2015}", [("1842", "4199", "292"), ("0.34", "0.17"), ("5.05", "1.57"), ("71.0", "60.0", "2.0")])],
}
APP_COLS = {
    True: [("P", r"$P$ [days]"), ("R", r"$R_p$ [$R_\oplus$]"), ("e", r"$e$"), ("b", r"$b$"),
           ("i", r"$i$ [deg]"), ("K", r"$K$ [m/s]"), ("msini", r"$M_p \sin i$ [$M_\oplus$]")],
    False: [("P", r"$P$ [days]"), ("e", r"$e$"), ("K", r"$K$ [m/s]"), ("msini", r"$M_p \sin i$ [$M_\oplus$]")],
}


def planet_draws(run, p):
    """Per-draw P, e, K, m sin i (and R_p, b, i for transiting planets) of planet p in a run."""
    d, names = draws(run)
    j = names.index(p)
    P, e, w, m_pl, b = d["period"][:, j], d["ecc"][:, j], d["omega"][:, j], d["m_pl"][:, j], d["b_all"][:, j]
    ms, rs = d["m_star"], d["r_star"]
    a = (G * (ms * M_SUN + m_pl * M_EARTH) * (P * DAY) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    cos_i = b * (1 + e * np.sin(w)) / (1 - e ** 2) * rs * R_SUN / a
    out = {"P": P, "e": e, "K": d["K"][:, j], "msini": m_pl * np.sqrt(1 - cos_i ** 2)}
    if j < d["ror"].shape[1]:
        out.update(R=d["r_pl"][:, j] * R_SUN / R_EARTH, b=b, i=np.degrees(np.arccos(cos_i)))
    return out


PL_TEX = {"b": r"\pb", "c": r"\pc", "f": r"\pf", "d": r"\pd", "i": r"\textit{i}", "h": r"\ph"}


def lit_txt(v):
    if v is NA:
        return r"$\cdots$"
    if v == FIXED0:
        return r"$0$ (fixed)"
    if v[1] is None:
        return f"${v[0]}$"
    return f"${v[0]} \\pm {v[1]}$" if len(v) == 2 else f"${v[0]}^{{+{v[1]}}}_{{-{v[2]}}}$"


def nsig(v, r):
    """|x - x_H| / sqrt(sigma^2 + sigma_H^2); literature errors are the mean of the two half-widths."""
    if v is NA or v == FIXED0 or v[1] is None or r is NA:
        return r"$\cdots$"
    err = np.mean([float(x) for x in v[1:]])
    return f"${abs(float(v[0]) - r[0]) / np.hypot(err, r[1]):.2f}$"


def appendix_rows(planet, keys, n):
    """Rows for one planet: our configurations, the literature, then sigma differences from 6-Planet-H."""
    ours = []
    for run, name in APP_RUNS:
        m = metrics(run)["run"]
        if planet not in m["planets"]:
            continue
        x = planet_draws(run, planet)
        circ = planet in m["circular"]
        txt, stats = [], []
        for k in keys:
            if k == "e" and circ:
                txt.append(lit_txt(FIXED0)); stats.append(NA)
                continue
            lo, med, hi = np.percentile(x[k], [16, 50, 84])
            txt.append(fmt(x[k])); stats.append((med, 0.5 * (hi - lo)))
        ours.append((name, txt, stats))
    ref = ours[0][2]
    as_lit = lambda s: NA if s is NA else (s[0], s[1])
    L = [rf"    \textbf{{{name}}} & " + " & ".join(txt) + r" \\" for name, txt, _ in ours]
    L.append(r"    \hline")
    L += [f"    {cite} & " + " & ".join(lit_txt(v) for v in vals) + r" \\" for cite, vals in APP_LIT[planet]]
    L += [r"    \hline", rf"    \multicolumn{{{n}}}{{c}}{{\textit{{$\sigma$ differences from \textbf{{6-Planet-H}}}}}} \\",
          r"    \hline"]
    L += [rf"    \textbf{{{name}}} & " + " & ".join(nsig(as_lit(s), r) for s, r in zip(stats, ref)) + r" \\"
          for name, _, stats in ours[1:]]
    if len(ours) > 1:
        L.append(r"    \hline")
    L += [f"    {cite} & " + " & ".join(nsig(v, r) for v, r in zip(vals, ref)) + r" \\" for cite, vals in APP_LIT[planet]]
    return L


def appendix(*planets):
    """One Appendix C table for one planet, or several stacked (e.g. appendix("f", "i")). b and c have
    seven columns and are rotated onto their own page; d and f + i span the page; h fits one column."""
    transiting = planets[0] in ("b", "c")
    env = "deluxetable" if planets == ("h",) else "deluxetable*"
    cols = APP_COLS[transiting]
    keys = [k for k, _ in cols]
    n = len(cols) + 1
    names = " and ".join(PL_TEX[p] + "{}" for p in planets)
    label = "".join(planets)
    L = [r"\begin{rotatetable*}"] if transiting else []
    L += [rf"\begin{{{env}}}{{l{'c' * len(cols)}}}",
         rf"\tablecaption{{Parameters of planet{'s' if len(planets) > 1 else ''} {names} from each of our configurations "
         r"and from the literature, and their differences from 6-Planet-H in units of $\sigma$, "
         r"$|x - x_{\rm H}|/\sqrt{\sigma^2 + \sigma_{\rm H}^2}$, where $\sigma$ is the half-width of the $68\%$ interval.}",
         rf"\label{{tab:planet_{label}}}",
         r"\tablehead{\colhead{Reference} & " + " & ".join(rf"\colhead{{{h}}}" for _, h in cols) + "}",
         r"\startdata"]
    for j, p in enumerate(planets):
        if len(planets) > 1:
            if j:
                L.append(r"    \hline")
            L.append(rf"    \multicolumn{{{n}}}{{c}}{{\textbf{{Planet {PL_TEX[p]}}}}} \\")
            L.append(r"    \hline")
        L += appendix_rows(p, keys, n)
    L += [r"\enddata", rf"\end{{{env}}}"] + ([r"\end{rotatetable*}"] if transiting else [])
    return "\n".join(L)


# ================================================================ figures
RUN = RUNS_BY_ID["main_H6"]
planet_names = list(RUN.planets)    # the order of the trace's planet axis
nplanet = len(planet_names)
ntransit = 2
BEST_FILE = RESULTS / RUN.id / "best_fit.json"

data = prepare_data(RUN, load_data(verbose=False))
x, y, yerr = data.x, data.y, data.yerr
x_rv, y_rv, yerr_rv, id_rv = data.x_rv, data.y_rv, data.yerr_rv, data.id_rv
inst_names, shk_rv_std = data.inst_names, data.shk_rv_std


def compute_best_fit():
    """Every model quantity at the L-hat point behind the run's BIC (hd219134.metrics.analyze): the best posterior draw,
    or the posterior mode reached from each chain's best draw, whichever has the higher ln L."""
    from hd219134.model import build_model
    from hd219134.metrics import make_point_builder, posterior_draws, posterior_mode, _draw

    print("Computing the best fit (a few minutes; cached afterwards)...")
    model = build_model(data, RUN.planets, catalog=RUN.catalog, circular=RUN.circular,
                        prot_prior=RUN.prot_prior)
    trace = az.from_netcdf(RESULTS / RUN.id / "trace.nc")
    to_point = make_point_builder(model)
    draws, n_total = posterior_draws(model, trace)
    n_chain, n_draw = trace.posterior.sizes["chain"], trace.posterior.sizes["draw"]
    loglike = model.compile_fn(model.datalogp, inputs=model.value_vars, on_unused_input="ignore")
    ll = np.array([loglike(to_point(_draw(draws, i))) for i in range(n_total)]).reshape(n_chain, n_draw)

    flat  = lambda pt_: np.concatenate([np.ravel(pt_[v.name]) for v in model.value_vars])
    scale = np.std([flat(to_point(_draw(draws, i))) for i in range(0, n_total, max(1, n_total // 500))], axis=0)
    scale[scale == 0] = 1.0

    best = None
    for c in range(n_chain):
        i_best = c * n_draw + int(np.argmax(ll[c]))
        start  = to_point(_draw(draws, i_best))
        mode, _ = posterior_mode(model, start, scale)
        for cand in (start, mode):
            ll_c = float(loglike(cand))
            if best is None or ll_c > best[0]:
                best = (ll_c, cand)
        print(f"  chain {c}: best draw {ll[c].max():.2f}, ln L-hat so far {best[0]:.2f}")

    # Every named quantity (free parameters and deterministics) at that point, natural scale
    names = [v.name for v in model.free_RVs + model.deterministics]
    outs  = model.replace_rvs_by_values([model[n] for n in names])
    vals  = model.compile_fn(outs, inputs=model.value_vars, on_unused_input="ignore")(best[1])
    pars  = {n: np.asarray(v) for n, v in zip(names, vals)}
    pars["ln_L_hat"] = np.asarray(best[0])
    BEST_FILE.write_text(json.dumps({k: v.tolist() for k, v in pars.items()}), encoding="utf-8")
    return pars


def best_fit():
    """The best fit, from the cache if it exists."""
    if BEST_FILE.exists():
        return {k: np.asarray(v) for k, v in json.loads(BEST_FILE.read_text(encoding="utf-8")).items()}
    return compute_best_fit()


def get_model_components(params, t_lc, t_rv):
    """
    Reconstructs the Keplerian model arrays (LC and RV) from a parameter dictionary.
    """
    p     = params['period']
    t0    = params['t0']
    ecc   = params['ecc']
    omega = params['omega']
    m_pl  = params['m_pl']

    b     = params['b_all']

    # --- 1. LIGHT CURVE (Transiting Only) ---
    u_star = [float(params['u1']), float(params['u2'])]
    star   = xo.LimbDarkLightCurve(u_star)
    r_pl = params['r_pl']

    orbit_lc = xo.orbits.KeplerianOrbit(
        r_star=params['r_star'],
        m_star=params['m_star'],
        period=p[:ntransit],
        t0=t0[:ntransit],
        b=b[:ntransit],
        m_planet=xo.units.with_unit(m_pl[:ntransit], u.Mearth),
        ecc=ecc[:ntransit],
        omega=omega[:ntransit]
    )

    lc_model = star.get_light_curve(
        orbit=orbit_lc, r=r_pl, t=t_lc, texp=120./86400
    ).eval() * 1e3

    # --- 2. RV (all planets) ---
    orbit_rv = xo.orbits.KeplerianOrbit(
        r_star=params['r_star'],
        m_star=params['m_star'],
        period=p, t0=t0, b=b,
        m_planet=xo.units.with_unit(m_pl, u.Mearth),
        ecc=ecc, omega=omega
    )

    rv_model = orbit_rv.get_radial_velocity(t_rv).eval()

    return lc_model, rv_model


def get_baselines(params, lc_comp_best, rv_comp_best):
    """
    Reconstructs the GP predictive means and Activity model strictly at observed timestamps.
    """
    # Shared rotation period
    P_rot = params['P_rot']

    # 1. LC GP (Rotation)
    total_lc_model = np.sum(lc_comp_best, axis=1) + float(params['mean_flux'])

    sigma_lc = np.exp(params['log_sigma_lc'])
    Q0_lc    = np.exp(params['log_Q0_lc'])
    dQ_lc    = np.exp(params['log_dQ_lc'])
    f_rot_lc = params['f_rot_lc']

    kernel_lc = terms.RotationTerm(sigma=sigma_lc, period=P_rot, Q0=Q0_lc, dQ=dQ_lc, f=f_rot_lc)
    gp_lc     = celerite2.GaussianProcess(kernel_lc, mean=0.0)
    gp_lc.compute(x, yerr=np.sqrt(yerr**2 + np.exp(2*params['log_jitter_lc'])))

    mu_gp_lc = gp_lc.predict(y - total_lc_model, t=x)

    # 2. RV Activity & GP (Rotation)
    # Using strict shk_rv_std directly mapped without interpolation
    activity_model = params['C_activity'] * shk_rv_std
    total_rv_mean  = np.sum(rv_comp_best, axis=1) + params['rv_offsets'][id_rv] + activity_model

    sigma_rv = np.exp(params['log_sigma_rv_gp'])
    Q0_rv    = np.exp(params['log_Q0_rv'])
    dQ_rv    = np.exp(params['log_dQ_rv'])
    f_rot_rv = params['f_rot_rv']

    kernel_rv = terms.RotationTerm(sigma=sigma_rv, period=P_rot, Q0=Q0_rv, dQ=dQ_rv, f=f_rot_rv)

    gp_rv = celerite2.GaussianProcess(kernel_rv, mean=0.0)
    gp_rv.compute(x_rv, yerr=np.sqrt(yerr_rv**2 + params['rv_jitters'][id_rv]**2 + 1e-4))

    mu_gp_rv = gp_rv.predict(y_rv - total_rv_mean, t=x_rv)

    return mu_gp_lc, mu_gp_rv, activity_model


def check_reconstruction(params):
    """The curves above rebuild the fitted model in numpy. At the best fit their ln L must
    equal the fit's own (metrics.json, best_fit ll_lc / ll_rv); otherwise the plots would be wrong."""
    lc_comp, rv_comp = get_model_components(params, x, x_rv)
    kernel_lc = terms.RotationTerm(sigma=np.exp(params['log_sigma_lc']), period=params['P_rot'],
                                   Q0=np.exp(params['log_Q0_lc']), dQ=np.exp(params['log_dQ_lc']),
                                   f=params['f_rot_lc'])
    gp_lc = celerite2.GaussianProcess(kernel_lc, mean=0.0)
    gp_lc.compute(x, yerr=np.sqrt(yerr**2 + np.exp(2*params['log_jitter_lc'])))
    ll_lc = gp_lc.log_likelihood(y - np.sum(lc_comp, axis=1) - float(params['mean_flux']))

    kernel_rv = terms.RotationTerm(sigma=np.exp(params['log_sigma_rv_gp']), period=params['P_rot'],
                                   Q0=np.exp(params['log_Q0_rv']), dQ=np.exp(params['log_dQ_rv']),
                                   f=params['f_rot_rv'])
    gp_rv = celerite2.GaussianProcess(kernel_rv, mean=0.0)
    gp_rv.compute(x_rv, yerr=np.sqrt(yerr_rv**2 + params['rv_jitters'][id_rv]**2 + 1e-4))
    rv_mean = np.sum(rv_comp, axis=1) + params['rv_offsets'][id_rv] + params['C_activity'] * shk_rv_std
    ll_rv = gp_rv.log_likelihood(y_rv - rv_mean)

    fit = metrics(RUN.id)["best_fit"]
    assert abs(ll_lc - fit["ll_lc"]) < 0.01 and abs(ll_rv - fit["ll_rv"]) < 0.01, \
        f"plotted model does not reproduce the fit: ln L_LC {ll_lc:.2f} vs {fit['ll_lc']:.2f}, " \
        f"ln L_RV {ll_rv:.2f} vs {fit['ll_rv']:.2f}"


def phase_fold(time, period, tc):
    return ((time - tc) / period + 0.5) % 1.0 - 0.5


_XKCD_COLORS = [
    'xkcd:tomato red', 'xkcd:bright orange', 'xkcd:golden yellow', 'xkcd:butter',
    'xkcd:bright green', 'xkcd:green', 'xkcd:jungle green', 'xkcd:aqua',
    'xkcd:bright cyan', 'xkcd:vivid blue', 'xkcd:indigo blue', 'xkcd:bright lilac',
    'xkcd:purple', 'xkcd:bright pink',
]
_MARKERS = ['.', 'o', '^', '8', 's', '>', 'p', '<', '*', 'h', 'X', 'D', 'v', '+']

def _inst_color(uid):
    return _XKCD_COLORS[int(uid) % len(_XKCD_COLORS)]

def _inst_marker(uid):
    return _MARKERS[int(uid) % len(_MARKERS)]

PAPER_INST = {'HARPS': 'HARPS-N', 'HJST': 'Tull coude', 'HIRES-post': 'HIRES',
              'Levy': 'APF/Levy', 'Hamilton': 'Hamilton'}   # the names used in the paper

def _inst_label(uid):
    """Instrument name as written in the paper."""
    name = inst_names[uid] if uid < len(inst_names) else f'Inst {uid}'
    return PAPER_INST.get(name, name)


def _phased_0to1(time, tc, period, values):
    """Phase-fold onto [0, 1) and sort by phase."""
    phase = ((time - tc) / period) - np.floor((time - tc) / period)
    sort  = np.argsort(phase)
    return phase[sort], values[sort]


def _weighted_bin(phase, rv, err, num_bins=20):
    """Inverse-variance-weighted binning."""
    weights = 1.0 / err**2
    sum_w,  _, _   = stats.binned_statistic(phase, weights,    statistic='sum', bins=num_bins)
    sum_wy, edges, _ = stats.binned_statistic(phase, rv*weights, statistic='sum', bins=num_bins)
    avg      = np.divide(sum_wy, sum_w,
                         out=np.full_like(sum_wy, np.nan), where=sum_w != 0)
    centers  = 0.5 * (edges[:-1] + edges[1:])
    bin_err  = np.where(sum_w > 0, 1.0 / np.sqrt(sum_w), np.nan)
    return centers, avg, bin_err


def _apply_shared_rcparams():
    """Apply the rcParams."""
    plt.rcParams['text.usetex']       = False   # use matplotlib mathtext instead
    plt.rcParams['mathtext.fontset']  = 'stix'  # closest look to LaTeX Computer Modern
    plt.rcParams['font.family']       = 'STIXGeneral'
    plt.rcParams['xtick.direction']   = 'in'
    plt.rcParams['ytick.direction']   = 'in'
    plt.rcParams.update({'font.size': 18})
    plt.rcParams['savefig.dpi']       = 150


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {FIGURES / name}")


def plot_rv_analysis(best_pars, ncol=2):
    """RV figure: (a) all RVs with the full Keplerian model and residuals, with the instrument legend
    in a row on top; below, one phase-folded panel per planet, ncol panels per row."""
    _apply_shared_rcparams()

    lc_comp_best, rv_comp_best = get_model_components(best_pars, x, x_rv)
    _, mu_gp_rv, activity_model = get_baselines(best_pars, lc_comp_best, rv_comp_best)

    offsets              = best_pars['rv_offsets']
    total_rv_keplerian   = np.sum(rv_comp_best, axis=1)   # at observed timestamps

    # Stellar baseline to remove: instrument offsets + SHK activity + GP red noise
    stellar_baseline = offsets[id_rv] + activity_model + mu_gp_rv

    # Offset-corrected data (all instruments aligned to zero systemic velocity)
    rv_aligned = y_rv - stellar_baseline

    # Full residuals (all Keplerians also removed)
    res_all = rv_aligned - total_rv_keplerian

    # Dense time/phase grid for smooth model curves
    t_dense = np.linspace(x_rv.min(), x_rv.max(), 5000)
    orb_dense = xo.orbits.KeplerianOrbit(
        r_star=best_pars['r_star'],
        m_star=best_pars['m_star'],
        period=best_pars['period'],
        t0=best_pars['t0'],
        m_planet=xo.units.with_unit(best_pars['m_pl'], u.Mearth),
        ecc=best_pars['ecc'],
        omega=best_pars['omega'],
    )
    rv_dense_all   = orb_dense.get_radial_velocity(t_dense).eval()  # (5000, nplanet)
    rv_dense_total = np.sum(rv_dense_all, axis=1)

    nrow = int(np.ceil(nplanet / ncol))
    fig = plt.figure(figsize=(5 * ncol, 7 + 4 * nrow))
    outer_gs = GridSpec(2, 1, height_ratios=[7, 4 * nrow], hspace=0.13)

    top_gs = GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer_gs[0],
        height_ratios=[10, 3], hspace=0.0)
    ax0 = fig.add_subplot(top_gs[0])
    ax1 = fig.add_subplot(top_gs[1], sharex=ax0)

    bottom_gs = GridSpecFromSubplotSpec(
        nrow, ncol, subplot_spec=outer_gs[1],
        hspace=0.0, wspace=0.0)
    phase_axes = [fig.add_subplot(bottom_gs[i // ncol, i % ncol]) for i in range(nplanet)]
    for ax in phase_axes[1:]:
        ax.sharey(phase_axes[0])     # x is not shared: shared axes share their ticks too

    props = dict(boxstyle='round', facecolor='lavender',
                 edgecolor='black', linewidth=1, alpha=0.65)

    for uid in np.unique(id_rv):
        mask  = id_rv == uid
        color = _inst_color(uid)
        mark  = _inst_marker(uid)
        lab   = _inst_label(uid)

        ax0.plot(x_rv[mask], rv_aligned[mask],
                 linestyle='None', marker=mark, c=color,
                 label=lab, alpha=0.50, zorder=0)
        ax0.errorbar(x_rv[mask], rv_aligned[mask],
                     yerr=yerr_rv[mask],
                     linestyle='None', marker=mark, c=color,
                     capsize=3, alpha=0.50, zorder=0)
        ax1.plot(x_rv[mask], res_all[mask],
                 linestyle='None', marker=mark, c=color, alpha=0.10)

    ax0.plot(t_dense, rv_dense_total,
             color='blue', linewidth=2, alpha=0.5, label='Full model')
    ax0.axhline(0, linestyle='--', color='black')
    ax0.set_ylabel(r'$\mathrm{RV\ (m/s)}$', fontsize=20)
    ax0.tick_params('x', labelbottom=False)
    ax0.text(0.01, 0.94, r'$\mathbf{a)}$',
             transform=ax0.transAxes, fontsize=12)
    ax0.xaxis.set_minor_locator(AutoMinorLocator())
    ax0.yaxis.set_minor_locator(AutoMinorLocator())

    ax1.axhline(0, linestyle='--', color='black')
    ax1.set_ylabel(r'$\mathrm{Residual}$', fontsize=20)
    ax1.set_xlabel(r'$\mathrm{BJD_{TDB} - 2450000}$')
    ax1.xaxis.set_minor_locator(AutoMinorLocator())
    ax1.yaxis.set_minor_locator(AutoMinorLocator())

    handles, labels_leg = ax0.get_legend_handles_labels()
    ax0.legend(handles, labels_leg, loc='lower center', bbox_to_anchor=(0.5, 1.02),
               ncol=len(labels_leg), borderaxespad=0., fontsize=14, frameon=True,
               handletextpad=0.3, columnspacing=1.0)

    for i, (ax, pname) in enumerate(zip(phase_axes, planet_names)):
        p    = best_pars['period'][i]
        t0   = best_pars['t0'][i]
        ecc_i = best_pars['ecc'][i]

        other_keplerian = total_rv_keplerian - rv_comp_best[:, i]
        y_planet_i      = rv_aligned - other_keplerian     # planet i signal only

        ph_data,  rv_data  = _phased_0to1(x_rv, t0, p, y_planet_i)
        _,        err_data = _phased_0to1(x_rv, t0, p, yerr_rv)
        _,        id_data  = _phased_0to1(x_rv, t0, p, id_rv.astype(float))
        id_data = id_data.astype(int)

        bin_ph, bin_rv, bin_err = _weighted_bin(ph_data, rv_data, err_data, num_bins=20)

        ph_model, rv_model_i = _phased_0to1(t_dense, t0, p, rv_dense_all[:, i])

        K_i = 0.5 * (rv_model_i.max() - rv_model_i.min())

        for uid in np.unique(id_data):
            mask  = id_data == uid
            color = _inst_color(uid)
            mark  = _inst_marker(uid)
            ax.plot(ph_data[mask], rv_data[mask],
                    linestyle='None', marker=mark, c=color,
                    alpha=0.10, zorder=0)
            ax.errorbar(ph_data[mask], rv_data[mask],
                        yerr=err_data[mask],
                        linestyle='None', marker=mark, c=color,
                        capsize=3, alpha=0.10, zorder=0)

        ax.plot(bin_ph, bin_rv, 'ko',
                markersize=7, markerfacecolor='none', zorder=2)
        ax.errorbar(bin_ph, bin_rv, yerr=bin_err,
                    fmt='o', markersize=7, markerfacecolor='none',
                    capsize=3, color='black', zorder=2)

        ax.plot(ph_model, rv_model_i, 'red', linewidth=3, zorder=1)

        ax.set_xlim([0, 1.0])
        ax.set_ylim([-24, 24])
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.xaxis.set_minor_locator(AutoMinorLocator())

        col = i % ncol
        if i + ncol >= nplanet:          # bottom row
            ax.set_xlabel(r'$\mathrm{Phase}$')
            # In a grid, end each column but the last at 0.8 so its labels do not collide with the next column's 0.0
            ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8] if col < ncol - 1 else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        else:
            ax.tick_params('x', labelbottom=False)
        if col == 0:
            ax.set_ylabel(r'$\mathrm{RV\ (m/s)}$', fontsize=20, labelpad=5)
            ax.set_yticks([-20, -10, 0, 10, 20])
            ax.set_yticklabels([r'$-20$', r'$-10$', r'$0$', r'$10$', r'$20$'])
        else:
            ax.tick_params('y', labelleft=False)

        p_str = f'{p:.0f}' if p > 100 else f'{p:.3f}'
        textstr = (f'$K_{{{pname}}} = {K_i:.2f}$ m/s'
                   f'   $P_{{{pname}}} = {p_str}$ d'
                   f'   $e_{{{pname}}} = {ecc_i:.3f}$')
        ax.text(0.5, 0.04, textstr, transform=ax.transAxes, fontsize=13,
                verticalalignment='bottom', ha='center', bbox=props)

        ax.text(0.02, 0.90, f'$\\mathbf{{{pname})}}$',
                transform=ax.transAxes, fontsize=12)

    save(fig, "HD219134_rv_6pH_2col.png")

def _corner_ticks(values, n=5):
    """About n round tick values inside the samples' range, and labels written out in full
    (no offset text such as '+9.2639e3'), with just enough decimals to tell them apart."""
    from matplotlib.ticker import MaxNLocator
    lo, hi = values.min(), values.max()
    pad = 0.05 * (hi - lo)      # no tick at the panel edges, where labels run into the next panel's
    ticks = [t for t in MaxNLocator(nbins=n, steps=[1, 2, 2.5, 4, 5, 10]).tick_values(lo, hi)
             if lo + pad <= t <= hi - pad]
    step = np.min(np.diff(ticks)) if len(ticks) > 1 else abs(ticks[0]) or 1.0
    d = max(0, int(np.ceil(-np.log10(step))))
    while len({f"{t:.{d}f}" for t in ticks}) < len(ticks) or not np.allclose(
            [float(f"{t:.{d}f}") for t in ticks], ticks, atol=step * 1e-3, rtol=0):
        d += 1
    return ticks, [f"${t:.{d}f}$" for t in ticks]


def plot_corners(trace, planets=("b", "c")):
    """Appendix corner plots: labels with units, R_p in Earth radii, a median and 68% interval above
    each histogram. The tick values are chosen from each posterior instead of being typed in by hand."""
    plt.rcParams.update({'text.usetex': False, 'mathtext.fontset': 'cm', 'font.family': 'serif',
                         'font.serif': ['cmr10'], 'axes.formatter.use_mathtext': True,
                         'xtick.direction': 'in', 'ytick.direction': 'in'})

    # trace variable: (axis label, diagonal title symbol, title format, scale to the plotted unit)
    spec = {
        "period":       (r'$\rm P~[days]$',                r'$\rm P$',          ".7f", 1.0),
        "t0":           (r'$\rm T_{0}~\rm [BJD_{TDB}]$',   r'$\rm T_{0}$',      ".4f", 1.0),
        "r_pl":         (r'$\rm R_{p}~\rm [R_{\oplus}]$',  r'$\rm R_{p}$',      ".3f", R_EARTH_PER_R_SUN),
        "b_transiting": (r'$b$',                           r'$b$',              ".3f", 1.0),
        "m_pl":         (r'$\rm M_{\rm p}~\rm [M_{\oplus}]$', r'$\rm M_{\rm p}$', ".2f", 1.0),
        "ecc":          (r'$e$',                           r'$e$',              ".3f", 1.0),
    }
    tick_fs = 12

    for i in [planet_names.index(p) for p in planets]:
        names = ["period", "t0", "r_pl", "b_transiting", "m_pl", "ecc"] if i < ntransit \
            else ["period", "t0", "m_pl", "ecc"]
        samples, used = [], []
        for v in names:
            val = trace.posterior[v].values[:, :, i].flatten() * spec[v][3]
            if np.ptp(val) > 0:                      # skip the fixed e of circular orbits
                samples.append(val)
                used.append(v)
        data = np.column_stack(samples)
        n = len(used)

        fig = corner.corner(data, labels=[spec[v][0] for v in used], quantiles=[0.16, 0.5, 0.84],
                            show_titles=False, label_kwargs={"fontsize": 20}, labelpad=0.15)
        fig.subplots_adjust(hspace=0.1, wspace=0.1)
        axes = np.array(fig.get_axes()).reshape(n, n)

        for j, v in enumerate(used):
            q16, q50, q84 = np.quantile(samples[j], [0.16, 0.5, 0.84])
            f = spec[v][2]
            axes[j, j].set_title(rf"{spec[v][1]} = ${q50:{f}}^{{+{q84-q50:{f}}}}_{{-{q50-q16:{f}}}}$",
                                 fontsize=15, pad=6)
            ticks, labels = _corner_ticks(samples[j])
            axes[n - 1, j].set_xticks(ticks)
            axes[n - 1, j].set_xticklabels(labels, rotation=45, fontsize=tick_fs)
            if j > 0:
                axes[j, 0].set_yticks(ticks)
                axes[j, 0].set_yticklabels(labels, rotation=45, fontsize=tick_fs)

        save(fig, f"HD219134_corner_{planet_names[i]}_6pH.png")

def plot_folded_transits(best_pars):
    """Transit figure: all five sectors phase-folded on planets b and c, each with a flux panel and a
    residuals panel. The GP and the other planet are removed before folding."""
    _apply_shared_rcparams()
    plt.rcParams.update({'font.size': 15})

    lc_comp_best, rv_comp_best = get_model_components(best_pars, x, x_rv)
    mu_gp_lc, _, _ = get_baselines(best_pars, lc_comp_best, rv_comp_best)

    mean_flux = float(best_pars['mean_flux'])

    # Convert from ppt to normalised flux (centred on 1.0)
    def to_norm(flux_ppt):
        return 1.0 + flux_ppt / 1e3

    fig, axes = plt.subplots(
        4, 1, sharex=True,      # one time axis: only the bottom panel is labelled
        gridspec_kw={'height_ratios': [10, 4, 10, 4]},
        figsize=(7, 10),
    )
    plt.subplots_adjust(wspace=0, hspace=0)

    model_colors = ['red', 'cyan']   # planet b, planet c

    for planet_idx, pname in enumerate(['b', 'c']):
        ax_data = axes[planet_idx * 2]
        ax_res  = axes[planet_idx * 2 + 1]
        color   = model_colors[planet_idx]

        p  = best_pars['period'][planet_idx]
        t0 = best_pars['t0'][planet_idx]

        # Remove all other planets and the GP baseline; keep only planet i signal
        other_keplerian = np.sum(lc_comp_best, axis=1) - lc_comp_best[:, planet_idx]
        signal_ppt  = y - other_keplerian - mean_flux - mu_gp_lc
        model_ppt   = lc_comp_best[:, planet_idx]

        y_norm    = to_norm(signal_ppt)
        mod_norm  = to_norm(model_ppt)
        res_norm  = y_norm - mod_norm

        # Phase-fold in hours
        ph_hours = phase_fold(x, p, t0) * p * 24

        sort_idx = np.argsort(ph_hours)
        ph_s  = ph_hours[sort_idx]
        yn_s  = y_norm[sort_idx]
        mn_s  = mod_norm[sort_idx]
        rn_s  = res_norm[sort_idx]
        err_s = (yerr / 1e3)[sort_idx]

        # 5-minute-equivalent binning (hours)
        n_bins = max(30, int((ph_s.max() - ph_s.min()) / (5.0 / 60.0)))
        bin_ph,  bin_flux, bin_ferr = _weighted_bin(ph_s, yn_s,  err_s, num_bins=n_bins)
        _,       bin_res,  bin_rerr = _weighted_bin(ph_s, rn_s,  err_s, num_bins=n_bins)

        # ── data panel ──────────────────────────────────────────────────────
        ax_data.plot(ph_s, yn_s, '.', color='lightgrey', alpha=0.25)
        ax_data.plot(bin_ph, bin_flux, 'k.', markersize=10)
        ax_data.errorbar(bin_ph, bin_flux, yerr=bin_ferr,
                         fmt='.', markersize=10, capsize=5, color='black',
                         label=fr'$\rm HD~219134~{pname}$')
        ax_data.plot(ph_s, mn_s, color=color, lw=2)

        xlim = 1.25
        ax_data.set_xlim(-xlim, xlim)
        ax_data.set_ylim(1 - 5e-4, 1 + 5e-4)
        tic_locs   = [1 - 4e-4, 1 - 2e-4, 1.0, 1 + 2e-4, 1 + 4e-4]
        tic_labels = [r'$0.9996$', r'$0.9998$', r'$1.0000$',
                      r'$1.0002$', r'$1.0004$']
        ax_data.set_yticks(tic_locs)
        ax_data.set_yticklabels(tic_labels)
        ax_data.set_ylabel(r'$\rm Normalized~Flux$', fontsize=20, labelpad=15)
        ax_data.legend(loc='upper right')
        ax_data.tick_params('x', labelbottom=False)
        ax_data.xaxis.set_minor_locator(AutoMinorLocator())
        ax_data.yaxis.set_minor_locator(AutoMinorLocator())

        # ── residuals panel ─────────────────────────────────────────────────
        ax_res.plot(ph_s, rn_s, '.', color='lightgrey', alpha=0.25)
        ax_res.axhline(y=0, linestyle='--', color=color)
        ax_res.plot(bin_ph, bin_res, 'k.', markersize=10)
        ax_res.errorbar(bin_ph, bin_res, yerr=bin_rerr,
                        fmt='.', capsize=5, color='black')

        ax_res.set_yticks([-5e-4, 0, 5e-4])
        ax_res.set_xlim(-xlim, xlim)
        ax_res.set_yticklabels([r'$-0.0005$', r'$0$', r'$0.0005$'])
        ax_res.set_ylim(-7e-4, 7e-4)
        ax_res.set_ylabel(r'$\rm Residuals$', fontsize=20)
        if planet_idx == 0:
            ax_res.tick_params('x', labelbottom=False)   # would overprint planet c's panel (hspace = 0)
        ax_res.xaxis.set_minor_locator(AutoMinorLocator())
        ax_res.yaxis.set_minor_locator(AutoMinorLocator())

    axes[-1].set_xlabel(
        r'$\rm Time~from~Transit~Midpoint~[hours]$', fontsize=20)

    save(fig, "HD219134_transits_6pH.png")



def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    appendix_all = lambda: print("\n\n".join([appendix(p) for p in "bcd"] + [appendix("f", "i"), appendix("h")]))
    for name, write in [("table3_model_comparison.tex", model_selection), ("table6_solution.tex", solution),
                        ("f_periods.tex", f_periods), ("appendix_c.tex", appendix_all),
                        ("numbers.txt", lambda: (convergence(), robustness()))]:
        with open(TABLES / name, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
            write()
        print(f"Saved {TABLES / name}")

    pars = best_fit()
    check_reconstruction(pars)
    trace = az.from_netcdf(RESULTS / RUN.id / "trace.nc")
    plot_folded_transits(pars)
    plot_rv_analysis(pars)
    plot_corners(trace)


if __name__ == "__main__":
    main()
