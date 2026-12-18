# HD 219134: joint TESS and radial-velocity modeling

This repository contains the orbital analysis of the HD 219134 planetary system in Elliott et al.
(in prep.). It fits five TESS sectors and 24 years of radial velocities (RVs) from five
spectrographs jointly, with `exoplanet`, PyMC and a `celerite2` Gaussian process for stellar
rotation. It compares seven planet configurations and tests whether the disputed planets f, g and
i are planets or stellar activity. More details are in the paper.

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

1. Install [Miniforge](https://github.com/conda-forge/miniforge/releases/latest). On Windows, use
   **Miniforge Prompt** for the commands below.
2. Create the environment:
   ```
   git clone https://github.com/TheCheng2005/HD219134.git
   cd HD219134
   conda env create -f environment.yml
   conda activate hd219134
   ```
3. Check the setup. This confirms every run's model reproduces the reference
   log-probability, and ends with "All checks passed":
   ```
   python tests/check_setup.py
   ```

## Usage

```
python run_suite.py              # run every fit 
python analysis/make_paper.py    # write the paper's tables and figures 
```

`run_suite.py` skips finished runs, so after a crash or reboot just run it again. Results go to
`results/<run>/`, with a summary of all runs in `results/summary/SUMMARY.md`.
`make_paper.py` writes `paper/tables/` and `paper/figures/`.

| Option | |
|---|---|
| `--list` | status of every run |
| `--group main` | only the seven configurations (`test`: the robustness checks) |
| `--only main_H6,main_M4` | only these two runs |
| `--inject 30` | 6-Planet-H plus a 2.3 m/s planet injected at 30 d (any period) |
| `--jobs 2` | 2 runs at once (default: total CPU cores ÷ 4) |
| `--quick` | quick run to test the pipeline (results in `results_quick/`) |
| `--summary` | only rebuild `results/summary/` |

Each run uses 4 cores and took 26–32 h on an Intel Corp Ultra 5 laptop. Please keep the
computer awake during the runs.

## Runs

All runs are defined in `hd219134/runs.py`.

| Run | Planet Config |
|---|---|
| `main_H6` | 6-Planet-H: b c f d i h (best) |
| `main_V6` | 6-Planet-V: b c f d g h |
| `main_M4+f` | 5-Planet-1: b c f d h |
| `main_P5` | 5-Planet-2: b c d i h |
| `main_M4+g` | 5-Planet-3: b c d g h |
| `main_M4` | 4-Planet-M: b c d h |
| `main_G4` | 4-Planet-G: b c f d |
| `inject_22.56d` | 6-Planet-H + injects a planet at the period=22.56 days |
| `inject_22.56d_phase0.25` | the same, a quarter orbit later |
| `inject_27d` | the same at 27 d, away from the rotation period |
| `test_H6_broadProt` | 6-Planet-H with P_rot ~ U(10, 60) d |
| `test_M4_broadProt` | 4-Planet-M with the same P_rot prior |
| `test_H6_early` | 6-Planet-H fitted to the RVs before BJD 2457000 |
| `test_H6_late` | 6-Planet-H fitted to the RVs after BJD 2457000 |
| `test_H6_ecc` | 6-Planet-H with f and i on eccentric orbits |

## Data

- **Photometry:** TESS SPOC 2-minute light curves of sectors 17, 24, 57, 77 and 84.
- **RVs:** HARPS-N (Gillon et al. 2017; includes Motalebi et al. 2015), HIRES (Butler et al. 2017),
  Tull/HJST Phase III (Johnson et al. 2016), APF/Levy (Rosenthal et al. 2021) and Hamilton
  (Fischer et al. 2014, binned by Howard & Fulton 2016).

The HARPS-N velocities were provided by M. Gillon by private communication; please do not reuse them
without permission.

## Citation

If you use this code, please cite Elliott et al. (in prep.) and the software it is built on:
`exoplanet` (Foreman-Mackey et al. 2021) and its dependencies `celerite2` (Foreman-Mackey et al.
2017; Foreman-Mackey 2018), `starry` (Luger et al. 2019; Agol et al. 2020), PyMC (Abril-Pla et
al. 2023), ArviZ (Kumar et al. 2019) and Astropy (Astropy Collaboration 2013, 2018). Inside a
model, `exoplanet.citations.get_citations_for_model()` prints the BibTeX.
