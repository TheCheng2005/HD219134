# HD 219134: joint TESS and radial-velocity modeling

This repository contains the orbital analysis of the HD 219134 planetary system in Elliott et al.
(in prep.). It fits five TESS sectors and 24 years of radial velocities (RVs) from five
spectrographs jointly, with `exoplanet`, PyMC and a `celerite2` Gaussian process (GP) for stellar
rotation. It compares seven planet configurations and tests whether the disputed planets f, g and
i are planets or stellar activity.

Two commands reproduce the paper:

```
python run_suite.py              # all fits (days; see "Running the fits")
python analysis/make_paper.py    # every table and figure, from the finished fits (minutes)
```

## Result

| Configuration | Planets | k | Δ ln L̂ | ΔBIC |
|---|---|---|---|---|
| **6-Planet-H** (Harada et al. 2025) | b, c, f, d, i, h | 56 | 0.0 | 0.0 |
| 6-Planet-V (Vogt et al. 2015) | b, c, f, d, g, h | 56 | −22.3 | +44.6 |
| 5-Planet-1 | b, c, f, d, h | 53 | −26.3 | +18.6 |
| 5-Planet-2 | b, c, d, i, h | 53 | −47.7 | +61.6 |
| 5-Planet-3 | b, c, d, g, h | 53 | −67.4 | +100.8 |
| 4-Planet-M (Motalebi et al. 2015) | b, c, d, h | 50 | −73.0 | +78.1 |
| 4-Planet-G (Gillon et al. 2017) | b, c, f, d | 48 | −199.1 | +307.7 |

6-Planet-H has the highest likelihood and the lowest BIC.
- Planet f (P = 22.79 d, K = 2.22 ± 0.20 m/s) is supported, although its period lies within 1σ of
  the stellar rotation period.
- Planet i (P = 193.9 d, K = 1.45 ± 0.19 m/s) is a strong candidate.
- There is no evidence for planet g.

## Installation

The code runs in a conda environment. It has been tested on macOS (Apple silicon) and Windows 11. On
Linux the same environment should work, since conda installs the C++ compiler PyTensor needs, but
this has not been tested; `tests/check_setup.py` will tell you whether it does.

1. Install [Miniforge](https://github.com/conda-forge/miniforge/releases/latest) (conda from
   conda-forge). On Windows, run the commands below in **Miniforge Prompt**.
2. Get the code and create the environment (10–20 minutes):
   ```
   git clone https://github.com/TheCheng2005/HD219134.git
   cd HD219134
   conda env create -f environment.yml
   conda activate hd219134
   ```
3. Check the setup (2–5 minutes):
   ```
   python tests/check_setup.py
   ```
   This checks the package versions and the C++ compiler, then builds every run's model and confirms
   that its log-probability matches the reference value (`tests/reference_logp.json`) to within
   0.01. It ends with "All checks passed" and an estimate of the time per run. If the compiler check
   fails, run `conda install -c conda-forge "pytensor=2.31.7" gxx` and try again.
4. Optionally, test the whole pipeline with tiny chains (15–30 minutes; the results are
   meaningless):
   ```
   python run_suite.py --quick --only main_M4
   ```
   Output goes to `results_quick/`, which can be deleted afterwards.

## Running the fits

```
python run_suite.py
```

This checks the setup, then works through every run that has not finished, a few at a time. After
each run it updates `results/summary/SUMMARY.md`. Finished runs are skipped and unfinished or failed
ones start over, so after a crash or reboot, run the same command again.

| Command | What it does |
|---|---|
| `python run_suite.py` | run everything not yet finished |
| `python run_suite.py --list` | status of every run (done, running, pending, FAILED) |
| `python run_suite.py --group main` | only the seven configurations (`--group test`: the robustness checks) |
| `python run_suite.py --only main_H6,main_M4` | only the runs named |
| `python run_suite.py --inject 30` | 6-Planet-H plus a 2.3 m/s planet injected at 30 d (any period; several as `30,35`) |
| `python run_suite.py --jobs 2` | number of runs at once (default: logical processors ÷ 4) |
| `python run_suite.py --skip-failed` | leave runs that failed before alone |
| `python run_suite.py --summary` | only rebuild `results/summary/` |

**Run time.** Each run samples 4 chains × 3000 iterations (1500 tuning, 1500 kept), one chain per
core. On a laptop with an Intel Core Ultra 5 and 16 GB of memory, running 3 at once, each run took
26–32 h. Most of that is the first ~500 tuning iterations, before the sampler has adapted to the
posterior. Each run's `results/<run>/log.txt` has a line per chain every 100 iterations with the
speed and the estimated time left. Each run uses 4 cores; on a CPU with hyperthreading, set `--jobs`
to the number of *physical* cores ÷ 4. Lower it if memory runs short.

**Keeping a long run going.**
- **Windows:** the suite keeps the computer awake while it runs, but logging off or restarting
  stops it, so pause Windows Update for the duration. Don't click inside the console window: Windows
  pauses a console's output after a click until a key is pressed. To prevent this, untick
  "QuickEdit Mode" in the window's Properties.
- **macOS:** start it with `caffeinate -i python run_suite.py` so the computer doesn't sleep.
- **Linux:** use `systemd-inhibit python run_suite.py`, or run it in `tmux` or `screen` on a machine
  that doesn't sleep.

Run only one copy of the suite over the same runs: two copies would write to the same folders. To
add runs while the suite is running, start them in a second window with
`python run_suite.py --only <run ids> --jobs 1`.

## Reproducing the paper's tables and figures

```
python analysis/make_paper.py
```

This reads the finished runs in `results/` and writes:
- `paper/tables/`: LaTeX rows for the model comparison (Table 3), the 6-Planet-H solution (Table 6),
  the planet-f period comparison and Appendix C. Also `numbers.txt`, with the convergence and
  robustness numbers quoted in the text.
- `paper/figures/`: the transit, RV and corner-plot figures, under the file names the manuscript
  uses.

Figures are drawn at the 6-Planet-H best fit. Computing it takes a few minutes the first time; it is
then cached in `results/main_H6/best_fit.json`. Before plotting, the script checks that the plotted
model reproduces the fit's log-likelihood exactly.

## The runs

| Run | Group | What it is |
|---|---|---|
| `main_H6` | main | 6-Planet-H: b c f d i h (adopted) |
| `main_V6` | main | 6-Planet-V: b c f d g h |
| `test_M4+f` | main | 5-Planet-1: b c f d h |
| `main_P5` | main | 5-Planet-2: b c d i h |
| `test_M4+g` | main | 5-Planet-3: b c d g h |
| `main_M4` | main | 4-Planet-M: b c d h |
| `main_G4` | main | 4-Planet-G: b c f d |
| `inject_22.56d` | test | 6-Planet-H + a planet injected at the rotation period |
| `inject_22.56d_phase0.25` | test | the same, a quarter orbit later |
| `inject_27d` | test | the same at 27 d, away from the rotation period (control) |
| `test_H6_broadProt` | test | 6-Planet-H with a broad rotation-period prior, P_rot ~ U(10, 60) d |
| `test_M4_broadProt` | test | 4-Planet-M with the same prior (compare with `test_H6_broadProt`) |
| `test_H6_early` | test | 6-Planet-H fitted to the 1178 RVs before BJD 2457000 |
| `test_H6_late` | test | 6-Planet-H fitted to the 846 RVs from BJD 2457000 on |
| `test_H6_ecc` | test | 6-Planet-H with f and i on eccentric orbits |

The ids `test_M4+f` and `test_M4+g` predate the paper's names and are kept so that existing result
folders still match. All runs are defined in `hd219134/runs.py`.

## Model

**Joint model** (`hd219134/model.py`):
- **Planets:** Keplerian orbits for every planet. Transits are modeled for b and c, with quadratic
  limb darkening.
- **Stellar activity:** a `celerite2` `RotationTerm` GP on both the light curve and the RVs. The two
  share one rotation period but have their own amplitudes and quality factors. The HARPS-N
  log R′HK index enters the RVs as one linear term, fitted together with everything else.
- **Instruments:** one offset and one jitter per instrument.

**Priors.**
- **Semi-amplitudes:** every planet's K ~ U(0, 20) m/s, and its mass is derived from K. The prior
  includes K = 0, so the data can switch a planet off, and a configuration with an extra planet
  contains the one without it. A prior centred on published masses would count the same RVs twice.
- **Orbits:** f, g, i and injected planets are fitted on circular orbits, which a ~2 m/s signal
  cannot distinguish from eccentric ones (`test_H6_ecc` improves ln L̂ by only 1.3 for four more
  parameters). b, c, d and h have free e and ω.
- **Star:** P_rot ~ N(22.56, 0.29) d from the TESS light curve; stellar mass and radius from
  asteroseismology and interferometry.

**Model comparison.** BIC = k ln n − 2 ln L̂, with n = 81,886 data points.
- **ln L̂:** the best fit with the priors in place. This is the higher of the best posterior draw and
  the posterior mode reached by optimizing from each chain's best draw.
- **Why the priors stay in:** the light curve barely constrains P_rot in this model. Without its
  prior, a likelihood-only optimizer moves P_rot to thousands of days, and the GP then absorbs
  planets.
- **Why not the median:** the median log-likelihood of the draws is reported for reference only. It
  falls further below ln L̂ the more parameters a model has, so a BIC built from it would penalize
  complexity twice.

**Convergence.** A run counts as converged with R̂ ≤ 1.01, bulk effective sample size ≥ 400 and no
divergences. The judgement leaves out the period, phase and K of circular planets, which are
unconstrained when K is near 0; `SUMMARY.md` also shows R̂ over all parameters. Every chain starts
from a different draw of a converged 4-planet posterior (`data/init/`). The other planets start at
their published period, phase and mass, which under a uniform prior only shortens tuning.

**Robustness checks on f and i** (the `test` runs):
- **Injection–recovery:** a circular K = 2.3 m/s planet is added to the RVs and fitted alongside
  6-Planet-H. At the rotation period it is recovered at 2.04 ± 0.19 m/s; at 27 d, at
  2.47 ± 0.21 m/s.
- **Broad rotation-period prior:** planet f is unchanged (K = 2.23 m/s), and the data still prefer
  P_rot near 22.6 d.
- **Split data:** fitted separately to the early and late RVs, f has consistent K, period and phase.
  i's period differs by 1.9σ.

## Output

Each run writes `results/<run>/`:
- `trace.nc`: the posterior samples;
- `metrics.json`: ln L̂, BIC, DIC, convergence diagnostics, the planets' posteriors, and the run's
  full settings, random seed and package versions;
- `summary.csv` and `diagnostics_all_parameters.csv`: posterior summaries;
- `log.txt`: the run's log.

`results/summary/` collects all runs in `SUMMARY.md`, `model_comparison.csv` and a LaTeX table.
`results/` and `paper/` are not tracked by git; a finished run takes about 5 MB.

## Layout

```
run_suite.py              runs the fits
hd219134/data.py          TESS and RV loading and cleaning
hd219134/planets.py       literature priors for every planet; the seven configurations
hd219134/model.py         the joint model; RV injection
hd219134/runs.py          the runs, starting points and sampling settings
hd219134/run_one.py       samples and analyzes one run
hd219134/metrics.py       ln L, ln L-hat, BIC, DIC, convergence, planet tables
hd219134/summarize.py     results/summary/
analysis/make_paper.py    the paper's tables and figures
tests/check_setup.py      setup and reproducibility check
data/                     TESS SPOC light curves (5 sectors), RVs (5 instruments), starting draws
```

## Data

- **Photometry:** TESS SPOC 2-minute light curves of sectors 17, 24, 57, 77 and 84.
- **RVs:**
  - HARPS-N (Gillon et al. 2017; includes Motalebi et al. 2015);
  - HIRES (Butler et al. 2017);
  - Tull/HJST Phase III (Johnson et al. 2016);
  - APF/Levy (Rosenthal et al. 2021);
  - Hamilton (Fischer et al. 2014, binned by Howard & Fulton 2016).

The HARPS-N velocities were provided by M. Gillon by private communication; please do not reuse them
without permission.

If you use this code, please cite Elliott et al. (in prep.).
