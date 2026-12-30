# Solar Tower CSP Plant in Yazd (Iran) — Techno-Economic Simulation & Optimisation

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Model](https://img.shields.io/badge/model-8760%20h%20hourly-F2A900)
![Course](https://img.shields.io/badge/PoliMi-Solar%20%26%20Biomass%20Power%20Generation-1B3A57)

Hourly annual simulation and NPV-based optimisation of a **molten-salt solar tower (CSP) plant** with two-tank thermal storage and a dry-cooled steam Rankine cycle, sited near Yazd, Iran.

Developed for the course **Solar and Biomass Power Generation** (Prof. G. Manzolini, Politecnico di Milano, A.Y. 2025–2026) as part of a due-diligence assessment of a CSP project. The full study is in [`docs/Yazd_CSP_Plant_report.pdf`](docs/Yazd_CSP_Plant_report.pdf).

![Plant layout](figures/plant_schematic.png)

---

## Key results

Results of `csp_plant_sim.py` with the hourly typical-year weather file for Yazd (DNI = 2,050 kWh/m²/yr):

| Metric | Value |
|---|---|
| Optimal Solar Multiple (Stage 1, max NPV) | **2.0** |
| Optimal TES size (Stage 2, max NPV at SM = 2.0) | **12 h** (1,708 MWh) |
| Power block size (net) | 113.1 MW |
| Annual energy production / capacity factor | 425.3 GWh/yr / 42.9 % |
| Annual solar-to-electric efficiency | 20.8 % |
| CAPEX / OPEX (year 1) | 421.9 M$ / 5.2 M$/yr |
| NPV | **131.8 M$** |
| LCOE | **88.32 $/MWh** |
| Best NPV in the full SM × TES grid | SM = 2.2, TES = 12 h → 136.9 M$ |
| Min-LCOE design in the full grid | SM = 2.4, TES = 12 h → 85.85 $/MWh |

> The project report presents the results of an earlier run of the model (TES 11 h, AEP 418.4 GWh, NPV 111.9 M$, LCOE 90.57 $/MWh). The main conclusions are unchanged: optimal SM = 2.0, LCOE around 90 $/MWh, positive NPV with a 110 $/MWh feed-in tariff.

The report also covers a sensitivity analysis (FIT, OPEX, inflation) and a qualitative comparison with sCO₂ cycles, open-air Brayton cycles and desalination (RO / MED) as alternative uses of the plant.

---

## What the code does

Starting from the design-point optical efficiencies computed with **SolarPILOT**, the Python model:

1. computes solar geometry and the **hourly optical efficiency** of the heliostat field (8760 h);
2. solves the **receiver thermal model** (radiation, mixed natural/forced convection, reflection losses; Dittus–Boelter for the internal film coefficient) and piping losses;
3. models a **steam Rankine power block with part-load behaviour** (HP/LP turbines, reheater, regenerator, boiler, condenser), calibrated to η<sub>PB</sub> = 42 % at full load;
4. dispatches the plant hour by hour with a **two-tank TES** and defocusing when storage is full;
5. computes **CAPEX, NPV and LCOE** over a 25-year life (inflation-adjusted discount rate, yearly degradation, decommissioning cost);
6. runs a **two-stage optimisation**: Solar Multiple (SM) at a reference TES size, then a full **SM × TES grid**;
7. exports tables and figures.

```
SolarPILOT design point ─► hourly optical η ─► receiver losses ─► HTF power (net of piping)
                                                                      │
                  weather (DNI, T_amb, wind) ─────────────────────────┘
                                                                      ▼
                         TES dispatch + Rankine part-load model ─► net electricity (AEP, CF)
                                                                      ▼
                                              CAPEX / OPEX / NPV / LCOE ─► optimise SM, TES
```

### From sunlight to the receiver

At the design point (DNI = 950 W/m²) about two thirds of the solar power reaching the field is absorbed by the receiver. Cosine losses and mirror reflectivity are the largest items.

![Design-point optical loss chain](figures/optical_losses_design.png)

### Power block at part load

When storage or sunshine cannot keep the turbine at full load, the efficiency of boiler and turbines drops. The cycle is normalised to 42 % at full load and switched off below 25 % load.

![Part-load curve](figures/part_load_curve.png)

---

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

---

## Optimisation

**Stage 1** varies the Solar Multiple with a 10-hour TES; **Stage 2** explores the full SM × TES grid (10 × 9 = 90 annual simulations). The maps show NPV, LCOE and annual production for every combination; the black box marks the optimum.

![SM × TES design space](figures/SM_TES_heatmaps.png)

A larger solar field and more storage increase production but also CAPEX. In Stage 1 the NPV curve is very flat around its maximum (128.1 M$ at SM = 2.0, 127.8 M$ at SM = 2.2). With SM = 2.0, Stage 2 selects 12 h of storage. The full grid shows that a slightly larger field (SM = 2.2, 12 h) would give a higher NPV (136.9 M$), and that the minimum LCOE is reached with SM = 2.4 and 12 h (85.85 $/MWh). In all cases the best storage size is the largest one explored (12 h).

![Optimisation dashboard](figures/optimization_results.png)

<details>
<summary>3D surfaces of LCOE, annual efficiency and AEP</summary>

![LCOE surface](figures/LCOE_3D_Surface.png)
![η_ste surface](figures/eta_ste_3D_Surface.png)
![AEP surface](figures/AEP_3D_Surface.png)

</details>

---

## Operation of the optimal plant

### Where the energy goes

Annual energy balance from the sunlight on the field to the net electricity delivered to the grid.

![Annual energy losses](figures/annual_losses.png)

### Over the year

Monthly production and capacity factor: production is highest from July to September and lowest in October.

![Monthly production](figures/monthly_production.png)

Each column is a day of the year and each row an hour of the day: the upper map shows when the plant produces, the lower one how full the storage is. Storage is what lets the plant keep running after sunset.

![Hourly operation over the year](figures/carpet_operation.png)

### Three typical days

Solar input, storage state of charge, net power, power-block load and component efficiencies over three days in summer, winter and autumn.

| June 21–23 | February 12–14 | October 20–22 |
|---|---|---|
| ![June](figures/profile_june.png) | ![February](figures/profile_february.png) | ![October](figures/profile_october.png) |

---

## Getting started

```bash
pip install -r requirements.txt
python csp_plant_sim.py                         # looks for WeatherYazd.csv
python csp_plant_sim.py --weather path/to/WeatherYazd.csv --no-show
```

or open `csp_plant_sim.ipynb` in Jupyter / Colab (same code, split into sections, figures shown inline).

A full run (≈ 90 annual simulations + figures) takes about 10 seconds on a laptop. `--no-show` saves the figures without opening windows.

### Weather input

The model expects `WeatherYazd.csv` with 8760 hourly rows and no header (0-based columns: **4 = DNI [W/m²]**, **6 = ambient temperature [°C]**, **10 = wind speed [m/s]**). The file is taken from `--weather`, otherwise searched in the Colab path set in the script, next to the script and in the working directory. Both comma-separated files without header and semicolon-separated files with decimal commas and a header row (e.g. NASA POWER exports) are recognised automatically. The project used a typical-year file assembled from NSRDB data, taking each month from a different year to avoid single-year anomalies (see report, §2).

> **If the file is missing, the script falls back to synthetic clear-sky weather, prints a warning and marks every weather-dependent figure with a "SYNTHETIC WEATHER" watermark. Results in that case are *not* representative of Yazd.**

### Outputs

| Folder | Files |
|---|---|
| `results/` | `stage1_SM_optimization.csv`, `stage2_TES_optimization.csv`, `stage2_TES_SM_grid_optimization.csv`, `SM_TES_pivot_tables.xlsx` (CSV fallback if `openpyxl` is missing), `optimal_configuration_summary.csv`, `Energetic_Balances_Periods.csv` |
| `figures/` | `plant_schematic.png`, `optical_losses_design.png`, `part_load_curve.png`, `SM_TES_heatmaps.png`, `optimization_results.png`, `annual_losses.png`, `monthly_production.png`, `carpet_operation.png`, `profile_*.png`, `*_3D_Surface.png` |

---

## Repository structure

```
.
├── README.md
├── csp_plant_sim.py          # full simulation & optimisation script
├── csp_plant_sim.ipynb       # same code, split into documented notebook sections
├── requirements.txt
├── WeatherYazd.csv           # hourly weather file (NOT included, see above)
├── figures/                  # generated figures (used in this README)
├── results/                  # generated tables
└── docs/
    └── Yazd_CSP_Plant_report.pdf
```

## Code overview

| Section | Content |
|---|---|
| Options | Command-line options, output folders, figure saving |
| 0–1 | TES capacity correction; plant, receiver, HTF and power-block parameters (from SolarPILOT) |
| Economics | Unit costs, BOP/EPC/contingency factors, financial assumptions |
| 2–3 | Solar-salt / air properties, receiver loss model, iterative design point |
| 4–4b | Weather loading, solar geometry, hourly optical efficiency and receiver profile |
| 5 | Rankine cycle with part-load efficiency curves |
| 6 | `simulate_year(SM, TES_h)`: dispatch, annual metrics, CAPEX, NPV, LCOE |
| 7–9 | Stage 1 (SM), Stage 2 (SM × TES grid), optimal configuration |
| 10–14 | Dashboard, seasonal profiles, CSV/Excel export, 3D surfaces, period energy balances |
| 15 | Additional figures: plant layout, loss chains, part-load curve, design-space maps, monthly and hourly operation |

## Modelling assumptions and limitations

- Hourly optical efficiency is **not** ray-traced per hour: it is the SolarPILOT design-point value scaled by a cosine-efficiency model and clipped to the min/max values of the field.
- Part-load turbine, boiler and regenerator behaviour uses **semi-empirical correlations**, normalised to the 42 % design efficiency.
- Receiver wall temperature in the annual loop is fixed (HTF mean + 100 K) rather than solved hour by hour; it is solved iteratively only at the design point.
- TES thermal losses are **not applied** in the hourly balance; usable TES capacity uses an empirical SM-dependent correction factor.
- Economics are in **USD with stable-inflation assumptions**, deliberately filtering out Iran's macroeconomic volatility (see report, §6).
- The power block runs only above a minimum technical load (25 %).
- The two-stage optimisation fixes SM at a 10 h reference storage before optimising TES, so it can miss the best point of the full grid (see the heatmaps). The TES range stops at 12 h, which is also where the optimum lies: larger storage sizes were not explored.

## Authors

Group project by Isacco Locatelli, Edoardo Moneta, Valentina Rampa and Amir Reza Kayvan — Politecnico di Milano, A.Y. 2025–2026.

## References

Main sources are listed in the report bibliography, including Wagner (2008) for receiver loss modelling, Churchill & Bernstein (1977), Incropera et al., IRENA cost data, and the NSRDB / SolarPILOT tools.
