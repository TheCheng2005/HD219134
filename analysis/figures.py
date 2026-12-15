"""The paper's figures for one run, drawn at the run's best fit.

    python analysis/figures.py            6-Planet-H (main_H6)
    python analysis/figures.py main_V6    any finished run in results/

Figures go to figures/<run>/. The first call computes the best-fit
parameters (a few minutes) and saves them to results/<run>/best_fit_params.xlsx
(one row per planet, plus star/GP and instrument sheets); later runs, and the plotting
functions, only need that file, the data, exoplanet and celerite2.
"""
import json
import pathlib

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import AutoMinorLocator
from matplotlib.collections import PolyCollection
from scipy import stats
import arviz as az
import corner
import astropy.units as u
import sys
import exoplanet as xo
import celerite2
from celerite2 import terms

# 1. CONFIGURATION
ROOT     = pathlib.Path(__file__).resolve().parents[1]     # the repository
RUN_ID   = sys.argv[1] if len(sys.argv) > 1 else "main_H6"  # any folder in results/
RUN_DIR  = ROOT / "results" / RUN_ID
OUT_DIR  = ROOT / "figures" / RUN_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_NAME   = str(OUT_DIR / RUN_ID)                         # prefix of every output file
TRACE_FILE = RUN_DIR / "trace.nc"
BEST_FILE  = RUN_DIR / "best_fit_params.xlsx"             # delete to recompute

sys.path.insert(0, str(ROOT))
from hd219134.data import load_data
from hd219134.runs import get_run, prepare_data

RUN = get_run(RUN_ID)

planet_names = list(RUN.planets)    # period order, the same order as the trace's planet axis
nplanet  = len(planet_names)
ntransit = 2

# 2. DATA LOADING
# The suite's loader: the same files, cuts and instrument order the fit used.
data = prepare_data(RUN, load_data(verbose=False))
x, y, yerr = data.x, data.y, data.yerr
x_rv, y_rv, yerr_rv, id_rv = data.x_rv, data.y_rv, data.yerr_rv, data.id_rv
inst_names, shk_rv_std = data.inst_names, data.shk_rv_std
print(f"Data Loaded: {len(x)} LC points, {len(x_rv)} RV points.")


# 3. BEST-FIT PARAMETERS
def compute_best_fit():
    """The L-hat point behind the run's BIC (hd219134.metrics.analyze): the best posterior draw,
    or the posterior mode reached from each chain's best draw, whichever has the higher ln L."""
    from hd219134.model import build_model
    from hd219134.metrics import make_point_builder, posterior_draws, posterior_mode, _draw

    print("Computing the best fit (a few minutes)...")
    model = build_model(data, RUN.planets, catalog=RUN.catalog, circular=RUN.circular,
                        prot_prior=RUN.prot_prior)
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
    write_best_fit(pars)
    return pars


# Excel layout of the best fit: (key in the model, column or row label, display format).
# Values are stored at full precision; the format only rounds what is shown.
PLANET_COLS = [("period", "Period [d]", "0.000000"), ("t0", "T0 [BJD_TDB]", "0.00000"),
               ("K", "K [m/s]", "0.000"), ("m_pl", "m sin i [M_earth]", "0.000"),
               ("ecc", "e", "0.0000"), ("omega", "omega [deg]", "0.00"),
               ("b_all", "Impact parameter b", "0.0000"), ("ror", "Rp/R*", "0.00000"),
               ("Rp", "Rp [R_earth]", "0.0000")]
STAR_ROWS = [("m_star", "Stellar mass [M_sun]"), ("r_star", "Stellar radius [R_sun]"),
             ("u1", "Limb darkening u1"), ("u2", "Limb darkening u2"),
             ("P_rot", "GP rotation period P_rot [d]"), ("mean_flux", "LC mean flux [ppt]"),
             ("log_jitter_lc", "ln LC jitter [ppt]"), ("log_sigma_lc", "ln LC GP amplitude [ppt]"),
             ("log_Q0_lc", "ln LC GP Q0"), ("log_dQ_lc", "ln LC GP dQ"), ("f_rot_lc", "LC GP f"),
             ("log_sigma_rv_gp", "ln RV GP amplitude [m/s]"), ("log_Q0_rv", "ln RV GP Q0"),
             ("log_dQ_rv", "ln RV GP dQ"), ("f_rot_rv", "RV GP f"),
             ("C_activity", "C_act [m/s per sigma of log R'HK]"), ("ln_L_hat", "ln L-hat (data log-likelihood)")]
R_EARTH_PER_R_SUN = float((1 * u.R_sun).to(u.R_earth).value)


def write_best_fit(pars):
    """Best fit to BEST_FILE: a Planets sheet (planet vs parameter), Star and GP, Instruments."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    wb = Workbook()
    head, body, note = Font(name="Arial", bold=True), Font(name="Arial"), Font(name="Arial", italic=True)

    ws = wb.active
    ws.title = "Planets"
    ws.append(["Planet"] + [label for _, label, _ in PLANET_COLS])
    for i, name in enumerate(planet_names):
        row = [name]
        for key, _, _ in PLANET_COLS:
            if key == "t0":
                row.append(float(pars["t0"][i]) + 2450000.0)
            elif key == "omega":
                row.append(float(np.degrees(pars["omega"][i])))
            elif key == "ror":
                row.append(float(pars["ror"][i]) if i < ntransit else None)
            elif key == "Rp":
                row.append(float(pars["r_pl"][i]) * R_EARTH_PER_R_SUN if i < ntransit else None)
            else:
                row.append(float(pars[key][i]))
        ws.append(row)
    for col, (_, _, fmt) in enumerate(PLANET_COLS, start=2):
        for r in range(2, nplanet + 2):
            ws.cell(r, col).number_format = fmt
    circular = ", ".join(RUN.circular) or "none"
    notes = [f"Best fit (the L-hat point behind the BIC) of run {RUN_ID}, "
             f"ln L-hat = {float(pars['ln_L_hat']):.2f}.",
             f"Circular orbits (e and omega fixed at 0): {circular}.",
             "b is fixed at 0 for the non-transiting planets, so m sin i is their minimum mass; "
             "Rp/R* and Rp exist only for the transiting planets b and c."]
    for k, text in enumerate(notes):
        ws.cell(nplanet + 3 + k, 1, text).font = note

    ws2 = wb.create_sheet("Star and GP")
    ws2.append(["Parameter", "Value", "Key in model"])
    for key, label in STAR_ROWS:
        ws2.append([label, float(pars[key]), key])

    ws3 = wb.create_sheet("Instruments")
    ws3.append(["Instrument", "RV offset [m/s]", "RV jitter [m/s]"])
    for k, name in enumerate(inst_names):
        ws3.append([name, float(pars["rv_offsets"][k]), float(pars["rv_jitters"][k])])

    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for c in row:
                if c.font != note:
                    c.font = head if c.row == 1 else body
        for column in sheet.columns:
            letter = column[0].column_letter
            width = max(len(str(c.value)) for c in column[:nplanet + 2] if c.value is not None)
            sheet.column_dimensions[letter].width = min(max(12, width + 2), 40)
        sheet.freeze_panes = "B2"
    wb.save(BEST_FILE)
    print(f"Saved {BEST_FILE} (ln L-hat = {float(pars['ln_L_hat']):.2f})")


def read_best_fit():
    """The plotting parameters back from BEST_FILE, in the model's own units."""
    from openpyxl import load_workbook

    wb = load_workbook(BEST_FILE, read_only=True)
    rows = list(wb["Planets"].iter_rows(min_row=2, max_row=nplanet + 1, values_only=True))
    assert [r[0] for r in rows] == planet_names, f"{BEST_FILE} is not for {RUN_ID}'s planets"
    cols = {key: np.array([r[j + 1] for r in rows], dtype=float) for j, (key, _, _) in enumerate(PLANET_COLS)}
    pars = {"period": cols["period"], "t0": cols["t0"] - 2450000.0, "K": cols["K"], "m_pl": cols["m_pl"],
            "ecc": cols["ecc"], "omega": np.radians(cols["omega"]), "b_all": cols["b_all"],
            "ror": cols["ror"][:ntransit]}
    for label, value, key in wb["Star and GP"].iter_rows(min_row=2, values_only=True):
        pars[key] = np.asarray(value, dtype=float)
    inst = list(wb["Instruments"].iter_rows(min_row=2, values_only=True))
    pars["rv_offsets"] = np.array([r[1] for r in inst], dtype=float)
    pars["rv_jitters"] = np.array([r[2] for r in inst], dtype=float)
    pars["r_pl"] = pars["ror"] * pars["r_star"]      # as in the model
    return pars


# 3b. LOAD RESULTS
print(f"Loading results for run: {RUN_ID}")
trace = az.from_netcdf(TRACE_FILE)
best_pars = read_best_fit() if BEST_FILE.exists() else compute_best_fit()
expected = json.loads((RUN_DIR / "metrics.json").read_text())["ll_hat"]
print(f"Best fit: ln L-hat = {float(best_pars['ln_L_hat']):.2f} (metrics.json: {expected:.2f})")


# 4. HELPERS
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
    equal the fit's own (metrics.json, best_fit ll_lc / ll_rv); otherwise the plots are wrong."""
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

    fit = json.loads((RUN_DIR / "metrics.json").read_text())["best_fit"]
    print(f"Reconstruction check: ln L_LC {ll_lc:.2f} (fit {fit['ll_lc']:.2f}), "
          f"ln L_RV {ll_rv:.2f} (fit {fit['ll_rv']:.2f})")
    return ll_lc, ll_rv


def phase_fold(time, period, tc):
    return ((time - tc) / period + 0.5) % 1.0 - 0.5


# 4b. PARAMETER TABLE
def write_parameters_with_errors(params, trace):
    """Best fit and 68% posterior interval of every parameter: one tab per planet, then the star/GP
    and the instruments. Columns: parameter, best fit, upper and lower bound of the 68% interval."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    post = trace.posterior
    flat = lambda v: post[v].values.reshape(-1, *post[v].shape[2:])
    m_star, r_star = flat("m_star"), flat("r_star")
    P, e, w, m_pl, b = flat("period"), flat("ecc"), flat("omega"), flat("m_pl"), flat("b_all")
    G, MSUN, MEARTH, RSUN, AU = 6.674e-8, 1.989e33, 5.972e27, 6.957e10, 1.496e13
    a = (G * (m_star[:, None] * MSUN + m_pl * MEARTH) * (P * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    cos_i = b * (1 + e * np.sin(w)) / (1 - e ** 2) * r_star[:, None] * RSUN / a

    def best_derived(i):
        a_b = (G * (float(params['m_star']) * MSUN + params['m_pl'][i] * MEARTH)
               * (params['period'][i] * 86400) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
        ci = params['b_all'][i] * (1 + params['ecc'][i] * np.sin(params['omega'][i])) \
            / (1 - params['ecc'][i] ** 2) * float(params['r_star']) * RSUN / a_b
        return a_b / AU, np.degrees(np.arccos(ci))

    # Each tab: (title, subtitle, rows); a row is (label, best, samples) or (label, text) for fixed values.
    tabs = []
    for i, name in enumerate(planet_names):
        a_best, i_best = best_derived(i)
        transiting, circ = i < ntransit, name in RUN.circular
        rows = [("Period (days)", params['period'][i], P[:, i]),
                ("Time of conjunction T_C (BJD_TDB)", params['t0'][i] + 2450000.0, flat("t0")[:, i] + 2450000.0),
                ("RV semi-amplitude K (m/s)", params['K'][i], flat("K")[:, i]),
                ("Mass (Earth masses)" if transiting else "Minimum mass m sin i (Earth masses)",
                 params['m_pl'][i], m_pl[:, i]),
                ("Semi-major axis a (au)", a_best, a[:, i] / AU)]
        if circ:
            rows += [("Eccentricity e", "0 (fixed, circular orbit)")]
        else:
            rows += [("Eccentricity e", params['ecc'][i], e[:, i]),
                     ("Argument of periastron omega (deg)", np.degrees(params['omega'][i]), np.degrees(w[:, i]))]
        if transiting:
            rows += [("Impact parameter b", params['b_all'][i], b[:, i]),
                     ("Inclination i (deg)", i_best, np.degrees(np.arccos(cos_i[:, i]))),
                     ("Radius ratio Rp/R*", params['ror'][i], flat("ror")[:, i]),
                     ("Radius Rp (Earth radii)", params['r_pl'][i] * R_EARTH_PER_R_SUN,
                      flat("r_pl")[:, i] * R_EARTH_PER_R_SUN)]
        else:
            rows += [("Inclination", "not constrained (does not transit)")]
        kind = "transiting" if transiting else "RV only"
        tabs.append((name, f"HD 219134 {name}", f"6-Planet-H, {kind}", rows))

    ex = lambda k: (float(np.exp(params[k])), np.exp(flat(k)))     # ln-parameters on their natural scale
    star = [("Stellar mass (solar masses)", float(params['m_star']), m_star),
            ("Stellar radius (solar radii)", float(params['r_star']), r_star),
            ("Limb darkening u1", float(params['u1']), flat("u1")),
            ("Limb darkening u2", float(params['u2']), flat("u2")),
            ("GP rotation period P_rot (days)", float(params['P_rot']), flat("P_rot")),
            ("Light curve: GP amplitude (ppt)", *ex("log_sigma_lc")),
            ("Light curve: GP Q0", *ex("log_Q0_lc")),
            ("Light curve: GP dQ", *ex("log_dQ_lc")),
            ("Light curve: GP f", float(params['f_rot_lc']), flat("f_rot_lc")),
            ("Light curve: jitter (ppt)", *ex("log_jitter_lc")),
            ("Light curve: mean flux (ppt)", float(params['mean_flux']), flat("mean_flux")),
            ("RV: GP amplitude (m/s)", *ex("log_sigma_rv_gp")),
            ("RV: GP Q0", *ex("log_Q0_rv")),
            ("RV: GP dQ", *ex("log_dQ_rv")),
            ("RV: GP f", float(params['f_rot_rv']), flat("f_rot_rv")),
            ("RV: activity coefficient C_act (m/s)", float(params['C_activity']), flat("C_activity"))]
    tabs.append(("Star and GP", "Star and stellar activity", "6-Planet-H", star))
    inst_label = {"HARPS": "HARPS-N"}
    inst = []
    for k, nm in enumerate(inst_names):
        nm = inst_label.get(nm, nm)
        inst += [(f"{nm}: RV offset (m/s)", params['rv_offsets'][k], flat("rv_offsets")[:, k]),
                 (f"{nm}: RV jitter (m/s)", params['rv_jitters'][k], flat("rv_jitters")[:, k])]
    tabs.append(("Instruments", "RV instruments", "6-Planet-H", inst))

    order = ["b", "c", "d", "f", "h", "i", "Star and GP", "Instruments"]
    tabs.sort(key=lambda tb: order.index(tb[0]))
    wb = Workbook()
    wb.remove(wb.active)
    for tab, _, _, rows in tabs:
        ws = wb.create_sheet(tab)
        ws.append(["Parameter", "Best fit", "Upper bound (84th percentile)", "Lower bound (16th percentile)"])
        for c in ws[1]:
            c.font = Font(bold=True)
        for row in rows:
            if len(row) == 2:
                if row[0] == "Eccentricity e":
                    ws.append([row[0], "0 (fixed)"])
                continue
            label, best, smp = row
            lo, hi = np.percentile(smp, [16, 84])
            ws.append([label, float(best), float(hi), float(lo)])
            sigma = 0.5 * (hi - lo)
            d = min(8, max(0, 1 - int(np.floor(np.log10(sigma))))) if sigma > 0 else 4   # 2 significant figures
            for c in ws[ws.max_row][1:]:
                c.number_format = "0" if d == 0 else "0." + "0" * d
        ws.column_dimensions["A"].width = 38
        for letter in "BCD":
            ws.column_dimensions[letter].width = 28
        ws.freeze_panes = "A2"
    path = RUN_DIR / f"{RUN_ID}_parameters.xlsx"
    wb.save(path)
    print(f"Saved {path}")


# 5. PLOT HELPERS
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


# 6. PLOTTING FUNCTIONS


# ---------------------------------------------------------------------------
def plot_rv_analysis(best_pars, ncol=1):
    """RV figure: (a) all RVs with the full Keplerian model and residuals; below, one phase-folded
    panel per planet. ncol=1 is the layout of the paper's original figure (panels stacked, legend
    beside them); ncol=2 puts the planets in rows of two, with the legend in a row on top."""
    print(f"Plotting RV Analysis ({ncol} column(s)) ...")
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
    if ncol == 1:
        fig = plt.figure(figsize=(10, 5 + 4 * nplanet))
        outer_gs = GridSpec(2, 1, height_ratios=[2, nplanet], hspace=0.13)
    else:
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

    if ncol == 1:
        # Narrow the phase panels to match the notebook's layout
        fig.canvas.draw()   # needed to get actual positions
        for ax in phase_axes:
            pos = ax.get_position()
            ax.set_position([pos.x0, pos.y0, pos.width * 0.7, pos.height])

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
    if ncol == 1:
        # Beside the phase panels, at mid-height (above panel 3 of 4 in the original; above panel 4 of 6 here)
        phase_axes[nplanet // 2].legend(handles, labels_leg,
                                        bbox_to_anchor=(1.05, 1.0), loc="lower left",
                                        borderaxespad=0., fontsize=12, frameon=True)
    else:
        # One centred row above panel (a)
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
        if ncol == 1:
            textstr = (f'$K_{{{pname}}} = {K_i:.2f}$ m/s'
                       f'     $P_{{{pname}}} = {p_str}$ days'
                       f'     $e_{{{pname}}} = {ecc_i:.3f}$')
            ax.text(0.12, 0.15, textstr, transform=ax.transAxes, fontsize=15,
                    verticalalignment='top', ha='left', bbox=props)
        else:
            textstr = (f'$K_{{{pname}}} = {K_i:.2f}$ m/s'
                       f'   $P_{{{pname}}} = {p_str}$ d'
                       f'   $e_{{{pname}}} = {ecc_i:.3f}$')
            ax.text(0.5, 0.04, textstr, transform=ax.transAxes, fontsize=13,
                    verticalalignment='bottom', ha='center', bbox=props)

        ax.text(0.02, 0.90, f'$\\mathbf{{{pname})}}$',
                transform=ax.transAxes, fontsize=12)

    suffix = "" if ncol == 1 else f"_{ncol}col"
    plt.savefig(f"{RUN_NAME}_rv_analysis{suffix}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {RUN_NAME}_rv_analysis{suffix}.png")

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


def plot_corners(trace):
    """Appendix corner plots in the style of the paper's other figures: labels with
    units, R_p in Earth radii, a median and 68% interval above each histogram. The tick values
    are chosen from each posterior instead of being typed in by hand."""
    print("Generating Corner Plots...")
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

    for i in range(nplanet):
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

        filename = f"{RUN_NAME}_corner_{planet_names[i]}.png"
        fig.savefig(filename, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"Saved {filename}")

def plot_folded_transits(best_pars):
    """
    Co-author notebook style (Cell 15): Combined all-sector phase-folded transit
    plots for planets b and c, each with a flux panel and a residuals panel
    (4 panels total).  Data are GP-detrended before folding so that only the
    planetary signal remains.
    """
    print("Plotting folded transits (planets b & c)...")
    _apply_shared_rcparams()
    plt.rcParams.update({'font.size': 15})

    lc_comp_best, rv_comp_best = get_model_components(best_pars, x, x_rv)
    mu_gp_lc, _, _ = get_baselines(best_pars, lc_comp_best, rv_comp_best)

    mean_flux = float(best_pars['mean_flux'])

    # Convert from ppt to normalised flux (centred on 1.0) for co-author style axes
    def to_norm(flux_ppt):
        return 1.0 + flux_ppt / 1e3

    fig, axes = plt.subplots(
        4, 1, sharex=True,      # one time axis: only the bottom panel is labelled
        gridspec_kw={'height_ratios': [10, 4, 10, 4]},
        figsize=(7, 10),
    )
    plt.subplots_adjust(wspace=0, hspace=0)

    model_colors = ['red', 'cyan']   # planet b = red, c = cyan  (matches notebook)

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

        # Phase-fold in hours (matches co-author's x-axis)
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

    plot_name = f"{RUN_NAME}_transits.png"
    plt.savefig(plot_name, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {plot_name}")


# ---------------------------------------------------------------------------
def plot_sector_lc(best_pars):
    """
    Co-author notebook style (Cell 22): Five-panel unfolded light curve, one
    panel per TESS sector (S17, S24, S57, S77, S84).  Grey scatter shows the
    unbinned data; black dots show 20-minute bins.  Coloured downward-pointing
    triangles mark predicted transit mid-times for planet b (magenta) and c
    (blue), computed from the best-fit orbital parameters.
    """
    print("Plotting sector light curves with transit markers...")
    _apply_shared_rcparams()
    plt.rcParams.update({'font.size': 17})

    mean_flux = float(best_pars['mean_flux'])
    y_norm    = 1.0 + (y - mean_flux) / 1e3     # normalised flux centred on 1

    # ── sector boundaries (gaps > 10 d) ─────────────────────────────────────
    gaps          = np.where(np.diff(x) > 10)[0]
    sector_bounds = [0] + list(gaps + 1) + [len(x)]
    sector_names  = ['17', '24', '57', '77', '84']

    # ── helpers ──────────────────────────────────────────────────────────────
    def bin_20min(t_sec, f_sec):
        """Simple mean-bin with ~20-minute cadence."""
        bin_width = 20.0 / (24.0 * 60.0)           # days
        n = max(10, int((t_sec.max() - t_sec.min()) / bin_width))
        f_bin, edges, _ = stats.binned_statistic(t_sec, f_sec,
                                                 statistic='mean', bins=n)
        centers = 0.5 * (edges[:-1] + edges[1:])
        valid   = ~np.isnan(f_bin)
        return centers[valid], f_bin[valid]

    def transit_times_in_window(t_lo, t_hi, t0_p, period_p):
        """All predicted mid-transit times within [t_lo, t_hi]."""
        n_lo = int(np.ceil((t_lo  - t0_p) / period_p))
        n_hi = int(np.floor((t_hi - t0_p) / period_p))
        if n_hi < n_lo:
            return np.array([])
        return t0_p + np.arange(n_lo, n_hi + 1) * period_p

    def make_triangles(xcoords, y_base, y_tip):
        """Build list of triangle vertices for PolyCollection."""
        half_w = 0.15           # half-width in days; matches notebook's 0.2/day scale
        tris = []
        for xm in xcoords:
            tris.append([[xm - half_w, y_base],
                         [xm + half_w, y_base],
                         [xm,          y_tip]])
        return tris

    # ── figure ───────────────────────────────────────────────────────────────
    plt.close()
    fig, axes = plt.subplots(5, 1, figsize=(7, 10))
    plt.subplots_adjust(wspace=0.2, hspace=0.3)

    tic_locs   = [1 - 5e-4, 1.0, 1 + 5e-4]
    tic_labels = [r'$\rm 0.9995$', r'$\rm 1.0000$', r'$\rm 1.0005$']

    for s_idx, (ax, snum) in enumerate(zip(axes, sector_names)):
        start, end = sector_bounds[s_idx], sector_bounds[s_idx + 1]

        t_sec = x[start:end]
        f_sec = y_norm[start:end]

        t_bin, f_bin = bin_20min(t_sec, f_sec)

        ax.plot(t_sec, f_sec, '.', color='grey', alpha=0.25,
                label=fr'$\rm Sector~{snum}$')
        ax.plot(t_bin, f_bin, '.', color='black')

        # Triangle marker positions: just below the visible data
        y_lo  = f_sec.min() - 1.2e-4
        y_tip = y_lo + 1.0e-4

        for planet_idx, tri_color in enumerate(['magenta', 'blue']):
            t0_p  = best_pars['t0'][planet_idx]
            per_p = best_pars['period'][planet_idx]
            t_mid = transit_times_in_window(t_sec.min(), t_sec.max(),
                                            t0_p, per_p)
            if len(t_mid):
                tris = make_triangles(t_mid, y_lo, y_tip)
                ax.add_collection(
                    PolyCollection(tris, color=tri_color, alpha=0.50))

        ylim_lo = min(f_sec.min() - 8e-4, 1 - 8e-4)
        ylim_hi = max(f_sec.max() + 8e-4, 1 + 8e-4)
        ax.set_ylim(ylim_lo, ylim_hi)
        ax.set_yticks(tic_locs)
        ax.set_yticklabels(tic_labels)
        ax.legend(loc='upper right', fontsize=12)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())

        if s_idx == len(sector_names) - 1:
            ax.set_xlabel(r'$\rm BJD_{TDB} - 2450000$')

    fig.text(-0.01, 0.5, r'$\rm Normalized~Flux$',
             va='center', rotation='vertical', fontsize=17)

    plot_name = f"{RUN_NAME}_sector_lc.png"
    plt.savefig(plot_name, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {plot_name}")


# =============================================================================
# 7. EXECUTION
# =============================================================================
if __name__ == "__main__":

    check_reconstruction(best_pars)
    write_parameters_with_errors(best_pars, trace)

    plot_folded_transits(best_pars)          # transit figure: phase-folded b and c with residuals
    plot_rv_analysis(best_pars)              # RV figure: RVs and phase-folded planets
    plot_rv_analysis(best_pars, ncol=2)      # RV figure as in the paper: planets in two columns
    plot_sector_lc(best_pars)                # Appendix: sector light curves with transit markers
    plot_corners(trace)                      # Appendix: corner plots per planet
