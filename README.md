# Solar Tower CSP Plant in Yazd (Iran) — Techno-Economic Simulation & Optimisation

Hourly annual simulation and NPV-based optimisation of a **molten-salt solar tower (CSP) plant** with two-tank thermal storage and a dry-cooled steam Rankine cycle, sited near Yazd, Iran.

Developed for the course **Solar and Biomass Power Generation** (Prof. G. Manzolini, Politecnico di Milano, A.Y. 2025–2026) as part of a due-diligence assessment of a CSP project. The full study is in [`docs/Yazd_CSP_Plant_report.pdf`](docs/Yazd_CSP_Plant_report.pdf).

## What the code does

Starting from the design-point optical efficiencies computed with **SolarPILOT**, the Python model:

1. computes solar geometry and **hourly optical efficiency** of the heliostat field (8760 h);
2. solves the **receiver thermal model** (radiation, mixed natural/forced convection, reflection losses; Dittus–Boelter for the internal film coefficient) and piping losses;
3. models a **steam Rankine power block with part-load behaviour** (HP/LP turbines, reheater, regenerator, boiler, condenser), calibrated to η<sub>PB</sub> = 42 % at full load;
4. dispatches the plant hour by hour with a **two-tank TES** and defocusing when storage is full;
5. computes **CAPEX, NPV and LCOE** over a 25-year life (inflation-adjusted discount rate, yearly degradation, decommissioning cost);
6. runs a **two-stage optimisation**: Solar Multiple (SM) at a reference TES size, then a full **SM × TES grid**;
7. exports CSV/Excel tables and figures (dashboard, seasonal operating profiles, 3D LCOE / η<sub>ste</sub> / AEP surfaces).

```
SolarPILOT design point ─► hourly optical η ─► receiver losses ─► HTF power (net of piping)
                                                                      │
                  weather (DNI, T_amb, wind) ─────────────────────────┘
                                                                      ▼
                         TES dispatch + Rankine part-load model ─► net electricity (AEP, CF)
                                                                      ▼
                                              CAPEX / OPEX / NPV / LCOE ─► optimise SM, TES
```

## Plant configuration

| Item | Value |
|---|---|
| Site | ~27 km WNW of Yazd, ≈ 1,200 m a.s.l. (31.90 °N, 54.35 °E in the model) |
| Heliostats | 12,294 × 81 m² (9 × 9 m), design η<sub>opt</sub> = 0.6804 |
| Tower / receiver | 230 m tower, external cylindrical receiver 21 m (D) × 26 m (H) |
| Receiver tubes | Inconel 625, 42 mm OD × 2 mm wall, 8 panels |
| HTF / storage | Solar salt (60 % NaNO₃ – 40 % KNO₃), 290 → 565 °C, two-tank direct TES |
| Power block | Steam Rankine with reheat, η<sub>PB</sub> = 42 %, **dry condenser** (T<sub>cond</sub> = 40 °C) due to water scarcity |
| Economics | Discount rate 7 %, inflation 2.5 %, 25 years, degradation 0.5 %/yr, FIT 110 $/MWh |

## Main results (from the project report)

Results obtained with the real hourly weather file for Yazd:

| Metric | Value |
|---|---|
| Optimal Solar Multiple (max NPV) | **2.0** |
| Optimal TES size (max NPV, SM = 2.0) | **11 h** |
| Power block size (net) | 113.1 MW (115 MW commercial turbine selected) |
| Annual energy production | 418.4 GWh/yr |
| CAPEX / OPEX (year 1) | 430.6 M$ / 5.2 M$/yr |
| NPV | 111.9 M$ |
| LCOE | 90.57 $/MWh |
| Min-LCOE design (SM × TES grid) | SM = 2.4, TES = 12 h → 88.11 $/MWh |

The report also covers a sensitivity analysis (FIT, OPEX, inflation) and a qualitative comparison with sCO₂ cycles, open-air Brayton cycles and desalination (RO / MED) as alternative uses of the plant.

## Repository structure

```
.
├── README.md
├── csp_plant_sim.py          # full simulation & optimisation script
├── csp_plant_sim.ipynb       # same code, split into documented notebook sections
├── requirements.txt
├── WeatherYazd.csv           # hourly weather file (NOT included, see below)
└── docs/
    └── Yazd_CSP_Plant_report.pdf
```

## Getting started

```bash
pip install -r requirements.txt
python csp_plant_sim.py          # or open csp_plant_sim.ipynb in Jupyter / Colab
```

A full run (10 SM values × 9 TES sizes ≈ 90 annual simulations) takes well under a minute on a laptop.

### Weather input

The model expects `WeatherYazd.csv` with 8760 hourly rows and no header (0-based columns: **4 = DNI [W/m²]**, **6 = ambient temperature [°C]**, **10 = wind speed [m/s]**). The file is searched in the Colab path set in the script, next to the script, and in the working directory. The project used a typical-year file assembled from NSRDB data, taking each month from a different year to avoid single-year anomalies (see report, §2).

> **If the file is missing, the script falls back to synthetic weather and prints a warning. Results in that case are *not* representative of Yazd.**

### Outputs

Written to the working directory:

- `stage1_SM_optimization.csv`, `stage2_TES_optimization.csv`, `stage2_TES_SM_grid_optimization.csv`
- `SM_TES_pivot_tables.xlsx` (η<sub>ste</sub>, AEP, LCOE, NPV pivots; CSV fallback if `openpyxl` is missing)
- `optimal_configuration_summary.csv`, `Energetic_Balances_Periods.csv`
- `optimization_results.png`, `profile_june.png`, `profile_february.png`, `profile_october.png`
- `LCOE_3D_Surface.png`, `eta_ste_3D_Surface.png`, `AEP_3D_Surface.png`

## Code overview

| Section | Content |
|---|---|
| 0–1 | TES capacity correction; plant, receiver, HTF and power-block parameters (from SolarPILOT) |
| Economics | Unit costs, BOP/EPC/contingency factors, financial assumptions |
| 2–3 | Solar-salt / air properties, receiver loss model, iterative design point |
| 4–4b | Weather loading, solar geometry, hourly optical efficiency and receiver profile |
| 5 | Rankine cycle with part-load efficiency curves |
| 6 | `simulate_year(SM, TES_h)`: dispatch, annual metrics, CAPEX, NPV, LCOE |
| 7–9 | Stage 1 (SM), Stage 2 (SM × TES grid), optimal configuration |
| 10–14 | Plots, CSV/Excel export, 3D surfaces, period energy balances |

## Modelling assumptions and limitations

- Hourly optical efficiency is **not** ray-traced per hour: it is the SolarPILOT design-point value scaled by a cosine-efficiency model and clipped to the min/max values of the field.
- Part-load turbine, boiler and regenerator behaviour uses **semi-empirical correlations**, normalised to the 42 % design efficiency.
- Receiver wall temperature in the annual loop is fixed (HTF mean + 100 K) rather than solved hour by hour; it is solved iteratively only at the design point.
- TES thermal losses are **not applied** in the hourly balance; usable TES capacity uses an empirical SM-dependent correction factor.
- Economics are in **USD with stable-inflation assumptions**, deliberately filtering out Iran's macroeconomic volatility (see report, §6).
- The power block runs only above a minimum technical load (25 %).

## Authors

Group project by Isacco Locatelli, Edoardo Moneta, Valentina Rampa and Amir Reza Kayvan — Politecnico di Milano, A.Y. 2025–2026.

## References

Main sources are listed in the report bibliography, including Wagner (2008) for receiver loss modelling, Churchill & Bernstein (1977), Incropera et al., IRENA cost data, and the NSRDB / SolarPILOT tools.
