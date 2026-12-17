"""Every run in the suite, in the order they are started.

Groups
  main   the seven planet configurations compared in the paper (Table 3)
  test   the robustness checks of planets f and i (paper Section 5): 6-Planet-H with a planet
         injected at and away from the rotation period, a broad P_rot prior, each half of the
         RVs, and f and i eccentric

All runs: K ~ U(0, 20) m/s for every planet; f, g, i (and the injected planet x) on circular
orbits except in test_H6_ecc; P_rot ~ N(22.56, 0.29) d except in the broad-P_rot tests.

Injection runs are made by inject(P): `python run_suite.py --inject 30` fits 6-Planet-H plus a
2.3 m/s planet injected at 30 d, in results/inject_30d/.
"""
import pathlib
import re
import zlib
from dataclasses import dataclass

import numpy as np

from .data import RV_FILES, X_REF, select_rv
from .model import TESS_PROT, K_from_mass, inject_rv_signal
from .planets import CONFIGS, DISPUTED, PLANETS, injected_planet

SAMPLING = dict(chains=4, tune=1500, draws=1500, target_accept=0.98)
QUICK_SAMPLING = dict(chains=2, tune=10, draws=10, target_accept=0.9)

INIT_FILE = pathlib.Path(__file__).resolve().parent.parent / "data" / "init" / "m4_paper_posterior_draws.npz"
K_INJ = 2.3                     # m/s, about the K of planet f
T0_INJ = 2457000.0              # BJD, inside the dense HARPS-N/APF coverage
BROAD_PROT = ("uniform", 10.0, 60.0)
# One chain each: the TESS period, planet f's period, the ~41-d period of the draft's Table 9
# runs, and twice f's period (RotationTerm also has power at P_rot / 2, so this puts it on f)
BROAD_PROT_STARTS = (22.56, 22.79, 41.2, 45.6)
# BJD splitting the RVs into halves with ~58% / 42% of the weight (sum of 1/sigma^2); HARPS-N,
# which dominates the weight (2012.6-2015.9), is on both sides
RV_SPLIT = 2457000.0
# Each run's random seed is crc32 of its id. These runs were renamed after they ran, so they keep
# the seed of their original id.
SEEDS = {"main_M4+f": 3162505595, "main_M4+g": 3414634989, "inject_22.56d": 513319151,
         "inject_22.56d_phase0.25": 1386574861, "inject_27d": 3768173030}


@dataclass(frozen=True)
class Run:
    id: str
    group: str
    planets: tuple
    note: str
    injection: tuple = None      # (P [d], K [m/s], t0 [BJD]) added to the RVs before fitting
    prot_prior: tuple = TESS_PROT
    prot_starts: tuple = None    # P_rot [d] to start each chain at (default: the paper posterior draw)
    rv_window: tuple = None      # (first, last) BJD of the RVs fitted (default: all)
    eccentric: tuple = ()        # disputed planets fitted with free e and omega anyway

    @property
    def circular(self):
        """Disputed and injected planets are fitted on circular orbits."""
        return tuple(p for p in self.planets if (p in DISPUTED or p == "x") and p not in self.eccentric)

    @property
    def name(self):
        """The paper's name for a main run (e.g. 6-Planet-H), else the id."""
        return self.note.split(":")[0] if self.group == "main" else self.id

    @property
    def seed(self):
        return SEEDS.get(self.id, zlib.crc32(self.id.encode()))

    @property
    def catalog(self):
        if self.injection:
            return {**PLANETS, "x": injected_planet(self.injection[0], self.injection[2])}
        return PLANETS


def inject(P, phase=0.0):
    """6-Planet-H plus a circular planet x with K = K_INJ injected into the RVs at period P [d].
    phase shifts the injected conjunction from T0_INJ by that fraction of an orbit."""
    run_id = f"inject_{P:g}d" + (f"_phase{phase:g}" if phase else "")
    note = f"6-Planet-H + K = {K_INJ} m/s planet injected at {P:g} d" + (f", {phase:g} orbit later" if phase else "")
    planets = ("b", "c", "x") + tuple(CONFIGS["H6"][2:])  # x after the transiting planets
    return Run(run_id, "test", planets, note, injection=(P, K_INJ, T0_INJ + phase * P))


RUNS = [
    # The seven configurations of Table 3
    Run("main_H6", "main", tuple(CONFIGS["H6"]), "6-Planet-H: b c f d i h (Harada et al. 2025), adopted"),
    Run("main_V6", "main", tuple(CONFIGS["V6"]), "6-Planet-V: b c f d g h (Vogt et al. 2015)"),
    Run("main_M4+f", "main", tuple(CONFIGS["M4+f"]), "5-Planet-1: b c f d h"),
    Run("main_P5", "main", tuple(CONFIGS["P5"]), "5-Planet-2: b c d i h"),
    Run("main_M4+g", "main", tuple(CONFIGS["M4+g"]), "5-Planet-3: b c d g h"),
    Run("main_M4", "main", tuple(CONFIGS["M4"]), "4-Planet-M: b c d h (Motalebi et al. 2015)"),
    Run("main_G4", "main", tuple(CONFIGS["G4"]), "4-Planet-G: b c f d (Gillon et al. 2017)"),
    # Robustness of f and i
    inject(22.56),                # at the rotation period: does the GP absorb the planet?
    inject(22.56, phase=0.25),    # the same, a quarter orbit later: does recovery depend on phase?
    inject(27.0),                 # control, away from the rotation period
    Run("test_H6_broadProt", "test", tuple(CONFIGS["H6"]),
        "6-Planet-H with P_rot ~ U(10, 60) d: does f survive when the GP can move onto it?",
        prot_prior=BROAD_PROT, prot_starts=BROAD_PROT_STARTS),
    Run("test_M4_broadProt", "test", tuple(CONFIGS["M4"]),
        "4-Planet-M with the same broad P_rot prior; compare with test_H6_broadProt, not with main_M4",
        prot_prior=BROAD_PROT, prot_starts=BROAD_PROT_STARTS),
    Run("test_H6_early", "test", tuple(CONFIGS["H6"]), "6-Planet-H fitted to the RVs before BJD 2457000 only",
        rv_window=(2440000.0, RV_SPLIT)),
    Run("test_H6_late", "test", tuple(CONFIGS["H6"]), "6-Planet-H fitted to the RVs from BJD 2457000 on only",
        rv_window=(RV_SPLIT, 2470000.0)),
    Run("test_H6_ecc", "test", tuple(CONFIGS["H6"]), "6-Planet-H with f and i eccentric", eccentric=("f", "i")),
]
RUNS_BY_ID = {r.id: r for r in RUNS}
assert len(RUNS_BY_ID) == len(RUNS)


def get_run(run_id):
    """The run with this id: one of RUNS, or an injection at any period, e.g. inject_30d."""
    if run_id in RUNS_BY_ID:
        return RUNS_BY_ID[run_id]
    m = re.fullmatch(r"inject_([\d.]+)d(?:_phase([\d.]+))?", run_id)
    if not m:
        raise KeyError(f"unknown run id {run_id!r} (see python run_suite.py --list)")
    return inject(float(m[1]), float(m[2] or 0))


def all_runs(base):
    """RUNS plus any other injection runs that have a folder in base."""
    extra = [d.name for d in sorted(base.glob("inject_*")) if d.name not in RUNS_BY_ID]
    return RUNS + [get_run(i) for i in extra]


def prepare_data(run, data):
    """The data a run fits: the RVs with the injected signal added, if any, then cut to the
    run's time window, if any."""
    if run.injection:
        data = inject_rv_signal(data, *run.injection)
    if run.rv_window:
        data = select_rv(data, *run.rv_window)
    return data


def chain_initvals(run, n_chains, inst_names=None):
    """Start chain c from draw c of the converged paper 4-planet posterior.

    Planets in the 4-planet model start from that draw (its mass converted to K). Other
    planets start at their literature period, phase and mass (converted to K); the prior on
    K is uniform, so the starting point does not favour them. inst_names (default: all) selects
    the instruments' offsets and jitters when a run fits only some of them.
    """
    init = np.load(INIT_FILE)
    m4 = list(init["planets"])
    out = []
    for c in range(n_chains):
        d = {k: init[k][c] for k in init.files if k != "planets"}
        per_planet = {}
        for p in run.planets:
            if p in m4:
                j = m4.index(p)
                e = d["secosw"][j] ** 2 + d["sesinw"][j] ** 2
                K = K_from_mass(10 ** d["log_m_pl"][j], 10 ** d["log_period"][j], d["m_star"], e)
                per_planet[p] = dict(t0=d["t0"][j], log_period=d["log_period"][j], secosw=d["secosw"][j],
                                     sesinw=d["sesinw"][j], K=K)
            else:
                cat = run.catalog[p]
                per_planet[p] = dict(t0=cat["t0"] - X_REF, log_period=np.log10(cat["P"]),
                                     secosw=np.sqrt(cat["e_init"]), sesinw=0.01,
                                     K=K_from_mass(cat["mass"], cat["P"], d["m_star"]))
        ecc_planets = [p for p in run.planets if p not in run.circular]
        iv = {k: v for k, v in d.items() if k not in ("t0", "log_period", "log_m_pl", "secosw", "sesinw")}
        if inst_names is not None:
            idx = [[name for name, _, _ in RV_FILES].index(n) for n in inst_names]
            iv["rv_offsets"], iv["rv_jitters"] = iv["rv_offsets"][idx], iv["rv_jitters"][idx]
        iv["t0"] = np.array([per_planet[p]["t0"] for p in run.planets])
        iv["log_period"] = np.array([per_planet[p]["log_period"] for p in run.planets])
        iv["K_pl"] = np.array([per_planet[p]["K"] for p in run.planets])
        for k in ("secosw", "sesinw"):
            iv[k] = np.array([per_planet[p][k] for p in ecc_planets])
        if run.prot_starts:
            iv["P_rot"] = run.prot_starts[c % len(run.prot_starts)]
        out.append(iv)
    return out
