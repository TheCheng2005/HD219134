"""Every number the paper quotes from the runs, from results/<run>/.

    python analysis/paper_numbers.py                     all sections
    python analysis/paper_numbers.py robustness appendix only some (see SECTIONS at the bottom)

Prints LaTeX rows for Table 3 (model comparison), Table 6 (the 6-Planet-H solution), the planet-f
period comparison and Appendix C, and plain-text numbers for the convergence sentence and the
robustness subsection. Medians with 16th-84th percentile intervals unless noted.

The radii and densities of the non-transiting planets (marked ** in Table 6) use our own
implementation of the Chen & Kipping (2017) relation; the paper quotes the Forecaster package's
values, which differ within the relation's scatter.
"""
import functools
import json
import pathlib
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import arviz as az  # noqa: E402  (imported after the filter: arviz warns on import)

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hd219134.runs import RUNS as SUITE_RUNS  # noqa: E402

RUNS = ROOT / "results"
X_REF = 2450000.0
G, M_SUN, R_SUN, M_EARTH, R_EARTH, AU = 6.674e-8, 1.989e33, 6.957e10, 5.972e27, 6.3781e8, 1.496e13   # IAU nominal (equatorial) R_earth
DAY = 86400.0
RNG = np.random.default_rng(219134)


@functools.cache
def metrics(run):
    return json.loads((RUNS / run / "metrics.json").read_text())


@functools.cache
def draws(run):
    """Flattened posterior draws; per-planet variables as (n_draw, n_planet)."""
    post = az.from_netcdf(RUNS / run / "trace.nc").posterior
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
MAIN = [r for r in SUITE_RUNS if r.group == "main"]       # Table 3, in its order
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


SECTIONS = dict(
    model_selection=model_selection, convergence=convergence, solution=solution, f_periods=f_periods,
    robustness=robustness,
    appendix=lambda: print("\n\n".join([appendix(p) for p in "bcd"] + [appendix("f", "i"), appendix("h")])))

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        print(f"\n%%% {name}")
        SECTIONS[name]()
