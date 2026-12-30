"""
Solar Tower CSP Plant in Yazd (Iran) - techno-economic simulation & optimisation.

Hourly annual simulation (8760 h) of a molten-salt solar tower with two-tank TES and a
steam Rankine cycle, followed by an NPV-based optimisation of Solar Multiple and TES size.

Usage
-----
    python csp_plant_sim.py                          # looks for WeatherYazd.csv
    python csp_plant_sim.py --weather path/to/file.csv
    python csp_plant_sim.py --no-show                # save figures without opening windows

Outputs: figures in ./figures, tables in ./results (next to the script).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import fsolve
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib import cm
from matplotlib.patches import FancyBboxPatch


# =============================================================================
# OPZIONI E CARTELLE DI OUTPUT
# =============================================================================

_parser = argparse.ArgumentParser(description="CSP solar tower simulation - Yazd")
_parser.add_argument("--weather", default=None, help="file meteo orario (8760 righe)")
_parser.add_argument("--no-show", action="store_true", help="salva le figure senza mostrarle")
ARGS, _ = _parser.parse_known_args()   # parse_known_args: funziona anche in Jupyter/Colab

IN_NOTEBOOK = "ipykernel" in sys.modules
SHOW_FIGS = IN_NOTEBOOK or (not ARGS.no_show and matplotlib.get_backend().lower() != "agg")

_here = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
FIG_DIR = os.path.join(_here, "figures")
RES_DIR = os.path.join(_here, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

SYNTHETIC_WEATHER = False   # diventa True se manca il file meteo (vedi sezione 4)


def save_fig(fig, name, dpi=200, weather_dependent=True):
    """Salva la figura in figures/ e la mostra solo se si lavora in modo interattivo."""
    if SYNTHETIC_WEATHER and weather_dependent:
        fig.text(0.5, 0.5, "SYNTHETIC WEATHER\nnot representative of Yazd", ha="center", va="center",
                 fontsize=28, color="red", alpha=0.18, rotation=25, weight="bold")
    fig.savefig(os.path.join(FIG_DIR, name), dpi=dpi, bbox_inches="tight")
    if SHOW_FIGS:
        plt.show()
    else:
        plt.close(fig)


def res_path(name):
    return os.path.join(RES_DIR, name)


# =============================================================================
# 0. CAPACITÀ TES
# =============================================================================

def calc_TES_capacity_corrected(SM, TES_hours, Q_PB_nom):
    if SM < 1.5:
        correction_factor = 0.70
    elif SM < 2.0:
        correction_factor = 0.60
    elif SM < 2.5:
        correction_factor = 0.50
    elif SM < 3.0:
        correction_factor = 0.45
    else:
        correction_factor = 0.40
    return Q_PB_nom * TES_hours * correction_factor


# =============================================================================
# 1. DEFINIZIONE IMPIANTO (DA SIMULAZIONE SOLARPILOT)
# =============================================================================

print("=" * 80)
print("CSP SOLAR TOWER - PRELIMINARY DESIGN AND OPTIMIZATION")
print("=" * 80)

plant_name = "Yazd Solar Tower Plant"
lat, long = 31.90, 54.35
altitude = 1230
timezone = 3.5

N_heliostats = 12294
heliostat_area = 81
A_SF = N_heliostats * heliostat_area

DNI_des = 950
P_incident_field = 946023
P_absorbed_receiver = 643616
P_absorbed_HTF = 602731

eta_cloudiness = 1.0000
eta_shading = 1.0000
eta_cosine_design = 0.8341
eta_reflection = 0.9025
eta_blocking = 0.9967
eta_attenuation = 0.9216
eta_intercept = 0.9841
eta_absorption = 0.9400
eta_sf_optical_design = 0.6804
eta_optical_incl_receiver_design = 0.6396
eta_optical_mean = 0.6804
eta_optical_min = 0.5408
eta_optical_max = 0.8474
eta_optical_std = 0.0588
eta_cosine_min = 0.7649
eta_cosine_max = 0.9730

receiver_type = "Cylindrical External"
D_rec = 21
H_rec = 26
A_rec = np.pi * D_rec * H_rec
epsilon_re = 0.88
alpha_re = 0.94

tower_height = 230

HTF_name = "Solar Salt"
T_in_rec = 290 + 273.15
T_out_rec = 565 + 273.15
T_avg_fluid_K = (T_in_rec + T_out_rec) / 2

tube_material = "Inconel 625"
tube_OD, tube_th = 0.042, 0.002
tube_ID = tube_OD - 2 * tube_th
N_panels = 8
N_tubes_total = int(A_rec / (np.pi * tube_OD * H_rec))
A_flow_total = (N_tubes_total // N_panels) * (np.pi * (tube_ID / 2) ** 2)

# ── Ciclo Rankine ────────────────────────────────────────────────────────────
PB_type = "Steam Rankine"
eta_PB_design = 0.42           # efficienza di progetto del PB (riferimento)
T_condensation = 40 + 273.15   # K

T_steam_HP_in = 540 + 273.15   # K   ingresso turbina HP
P_steam_HP_in = 12.0e6         # Pa
T_steam_reheat = 535 + 273.15  # K   ingresso turbina LP dopo risurriscaldamento
P_steam_LP_in = 2.5e6          # Pa
P_condenser = 7400             # Pa  (~40 °C)

eta_is_HP_des = 0.88
eta_is_LP_des = 0.90
eta_pump_fw = 0.85
eta_mech = 0.990
eta_gen = 0.985
eta_boiler_des = 0.930
eta_regen_des = 0.920

TES_type = "Two-Tank"
TES_loss_rate = 0.0005   # (non applicato: vedi nota nel modello TES)

T_amb_des = 30 + 273.15
V_wind_des = 5

DT_piping = 2.0
Dp_pump_HTF = 30
eta_pump_hydr, eta_pump_mech_HTF = 0.85, 0.94
aux_cooling_factor = 0.02
aux_other_factor = 0.01

SM_range = np.round(np.arange(1.2, 3.2, 0.2), 1)
TES_ref = 10
TES_range = np.arange(4, 13, 1)

# =============================================================================
# PARAMETRI ECONOMICI
# =============================================================================

cost_heliostat = 120
cost_tower = 3e6
cost_receiver = 150
cost_PB = 950
cost_TES = 35
cost_piping = 250
cost_BOP_factor = 0.10
cost_EPC_factor = 0.20
cost_contingency = 0.10
pipe_length = 230 * 2 + 700 * 1.4 * 2

cost_OM_base = 45
decex_factor = 0.03
r_nom = 0.07
inflation = 0.025
d = (r_nom - inflation) / (1 + inflation)
plant_lifetime = 25
degradation_rate = 0.005
electricity_price = 110

print(f"Location: {plant_name} ({lat:.2f}°N, {long:.2f}°E)")
print(f"Area totale: {A_SF / 1e6:.3f} km²  |  Eliostati: {N_heliostats:,}")
print(f"Ciclo Rankine: T_HP={T_steam_HP_in - 273.15:.0f}°C, "
      f"P_HP={P_steam_HP_in / 1e6:.1f}MPa, T_cond={T_condensation - 273.15:.0f}°C")
print(f"Tasso reale d = {d * 100:.4f}%  |  OPEX base: {cost_OM_base} $/kW/yr")
print("=" * 80 + "\n")


# =============================================================================
# 2. MODELLI FISICI
# =============================================================================

sigma = 5.67e-8


def get_solar_salt_props(T_K):
    T_C = T_K - 273.15
    rho = 2090 - 0.636 * T_C
    cp = 1443 + 0.172 * T_C
    mu = max(0.001, (22.714 - 0.120 * T_C + 2.281e-4 * T_C ** 2) * 1e-3)
    k = 0.44 + 1.9e-4 * T_C
    return rho, cp, mu, k


def get_air_props(T_K):
    k = 1.5207e-11 * T_K ** 3 - 4.8574e-8 * T_K ** 2 + 1.0184e-4 * T_K - 3.9333e-4
    nu = -1.1555e-14 * T_K ** 3 + 9.5728e-11 * T_K ** 2 + 3.7604e-8 * T_K - 3.4484e-6
    return k, nu


def calc_h_internal(m_dot, T_avg):
    if m_dot <= 0.1:
        return 100
    rho, cp, mu, k = get_solar_salt_props(T_avg)
    v = m_dot / (rho * A_flow_total)
    Re = rho * v * tube_ID / mu
    Pr = mu * cp / k
    Nu = 0.023 * Re ** 0.8 * Pr ** 0.4 if Re > 10000 else 4.36
    return Nu * k / tube_ID


def calc_receiver_losses(T_wall, T_amb, V_wind, Q_incident=None):
    """Perdite ricevitore [W]: radiazione + convezione + riflessione."""
    epsilon_eff = epsilon_re * 0.92
    F_re_env = 0.85
    Q_rad = epsilon_eff * sigma * A_rec * F_re_env * (T_wall ** 4 - T_amb ** 4)
    Q_refl = Q_incident * (1 - alpha_re) if Q_incident is not None else 0
    T_film = (T_wall + T_amb) / 2
    k_air, nu_air = get_air_props(T_film)
    g = 9.81
    beta = 1 / T_film
    Ra = (g * beta * abs(T_wall - T_amb) * H_rec ** 3) / nu_air ** 2
    Nu_nat = (0.13 * Ra ** (1 / 3) if Ra > 1e9
              else 0.68 + 0.67 * Ra ** (1 / 4) / (1 + (0.492 / 0.7) ** (9 / 16)) ** (4 / 9))
    h_nat = Nu_nat * k_air / H_rec
    Re_wind = max(1, V_wind * D_rec / nu_air)
    Pr = 0.7
    Nu_for = (0.3 if Re_wind < 1
              else 0.3 + (0.62 * Re_wind ** 0.5 * Pr ** (1 / 3)) /
              (1 + (0.4 / Pr) ** (2 / 3)) ** (1 / 4) *
              (1 + (Re_wind / 282000) ** (5 / 8)) ** (4 / 5))
    h_for = Nu_for * k_air / D_rec
    Ri = Ra / max(Re_wind ** 2, 1)
    h_conv = (h_nat if Ri > 10 else h_for if Ri < 0.1
              else (h_nat ** 3 + h_for ** 3) ** (1 / 3))
    h_conv *= 1.15
    return Q_rad + h_conv * A_rec * (T_wall - T_amb) + Q_refl


def receiver_energy_balance(T_wall, T_HTF, Q_absorbed, T_amb, V_wind, h_int):
    Q_incident = Q_absorbed / alpha_re
    Q_loss = calc_receiver_losses(T_wall[0], T_amb, V_wind, Q_incident)
    Q_to_HTF = h_int * A_rec * (T_wall[0] - T_HTF)
    return Q_incident - Q_to_HTF - Q_loss


# =============================================================================
# 3. PUNTO DI PROGETTO
# =============================================================================

def calculate_design_point(SM):
    eta_opt = eta_sf_optical_design
    Q_sun = DNI_des * A_SF
    Q_incident_rec = Q_sun * eta_opt
    Q_absorbed = Q_incident_rec * alpha_re
    rho, cp, _, _ = get_solar_salt_props(T_avg_fluid_K)
    Q_HTF_gross = Q_absorbed * 0.80
    Q_loss_total = 0.0
    T_wall = T_avg_fluid_K + 80
    for _ in range(20):
        m_HTF = Q_HTF_gross / (cp * (T_out_rec - T_in_rec))
        h_int = calc_h_internal(m_HTF, T_avg_fluid_K)
        try:
            T_wall = fsolve(receiver_energy_balance, [T_avg_fluid_K + 80],
                            args=(T_avg_fluid_K, Q_absorbed, T_amb_des, V_wind_des, h_int))[0]
            T_wall = float(np.clip(T_wall, T_avg_fluid_K + 20, T_out_rec + 150))
        except Exception:
            T_wall = T_avg_fluid_K + 80
        Q_loss_total = calc_receiver_losses(T_wall, T_amb_des, V_wind_des, Q_incident_rec)
        Q_HTF_gross_new = Q_incident_rec - Q_loss_total
        if abs(Q_HTF_gross_new - Q_HTF_gross) < 1000:
            Q_HTF_gross = Q_HTF_gross_new
            break
        Q_HTF_gross = 0.6 * Q_HTF_gross + 0.4 * Q_HTF_gross_new
    Q_HTF_gross = max(Q_HTF_gross, 0)
    m_HTF = Q_HTF_gross / (cp * (T_out_rec - T_in_rec)) if Q_HTF_gross > 0 else 0
    Q_piping_loss = 2 * m_HTF * cp * DT_piping
    Q_HTF_net = (Q_HTF_gross - Q_piping_loss) / 1e6          # MW_th
    Q_PB_nom = Q_HTF_net / SM
    P_gross_des = Q_PB_nom * eta_PB_design
    P_pump = (m_HTF * Dp_pump_HTF * 1e5 / rho / eta_pump_hydr / eta_pump_mech_HTF / 1e6
              if m_HTF > 0 else 0)
    P_net = P_gross_des - P_pump - P_gross_des * (aux_cooling_factor + aux_other_factor)

    # η solare→elettrico al punto di progetto [%]
    eta_ste_des = P_net / (DNI_des * A_SF * 1e-6) * 100

    return {
        'P_net': P_net, 'P_gross': P_gross_des,
        'Q_PB_nom': Q_PB_nom, 'Q_HTF_net': Q_HTF_net,
        'Q_HTF_gross': Q_HTF_gross / 1e6,
        'Q_incident_rec': Q_incident_rec / 1e6,
        'Q_loss_receiver': Q_loss_total / 1e6,
        'm_HTF': m_HTF, 'rho': rho, 'P_pump': P_pump,
        'eta_opt': eta_opt,
        'eta_thermal': Q_HTF_gross / Q_incident_rec if Q_incident_rec > 0 else 0,
        'eta_piping': Q_HTF_net * 1e6 / Q_HTF_gross if Q_HTF_gross > 0 else 0,
        'eta_ste_des': eta_ste_des,
        'T_wall': T_wall,
    }


# =============================================================================
# 4. DATI METEO
# =============================================================================

weather_candidates = [ARGS.weather] if ARGS.weather else []
weather_candidates += [
    '/content/drive/MyDrive/Classroom/WeatherYazd.csv',
    os.path.join(_here, 'WeatherYazd.csv'),
    'WeatherYazd.csv',
]
weather_file = next((p for p in weather_candidates if os.path.exists(p)), None)

DNI = T_amb = V_wind = None
if weather_file is not None:
    print(f"Caricamento: {weather_file}")
    # riconosce sia CSV con virgola (senza intestazione) sia CSV con ';' e virgola decimale
    # (es. export NASA POWER con intestazione YEAR;MO;DY;HR;ALLSKY_SFC_SW_DNI;...)
    with open(weather_file, encoding='utf-8-sig') as _f:
        _first = _f.readline()
    _sep = ';' if _first.count(';') > _first.count(',') else ','
    df_w = pd.read_csv(weather_file, sep=_sep, header=None, dtype=str, engine='python')
    if _sep == ';':
        df_w = df_w.apply(lambda c: c.str.replace(',', '.', regex=False))
    df_w = df_w.apply(pd.to_numeric, errors='coerce')
    df_w = df_w.dropna(subset=[4, 6]).reset_index(drop=True)   # elimina eventuali righe di intestazione
    if len(df_w) >= 8760:
        DNI = np.clip(np.nan_to_num(df_w.iloc[:8760, 4].values), 0, None)
        T_amb = np.nan_to_num(df_w.iloc[:8760, 6].values, nan=30.0) + 273.15
        if df_w.shape[1] > 10:
            V_wind = np.nan_to_num(df_w.iloc[:8760, 10].values, nan=5.0)
        else:
            V_wind = np.full(8760, 5.0)
        print(f"DNI annuo: {np.sum(DNI) / 1000:.0f} kWh/m²/yr\n")
    else:
        print(f"ATTENZIONE: il file meteo ha solo {len(df_w)} righe valide (<8760) → dati sintetici\n")

if DNI is None:
    print("File meteo non trovato/valido - uso dati sintetici\n")
    SYNTHETIC_WEATHER = True
    DNI = np.array([950 * max(0, np.sin((h % 24 - 8) * np.pi / 10))
                    if 8 <= h % 24 <= 18 else 0 for h in range(8760)])
    T_amb = np.full(8760, 303.15)
    V_wind = np.full(8760, 5.0)

hours = np.arange(8760)
day = hours // 24 + 1
delta = -23.45 * np.sin(np.deg2rad(360 / 365 * (day + 284)))
omega = 15 * (hours % 24 - 12)
cos_theta = np.clip(
    np.sin(np.deg2rad(delta)) * np.sin(np.deg2rad(lat)) +
    np.cos(np.deg2rad(delta)) * np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(omega)),
    0, 1)
theta_z = np.degrees(np.arccos(cos_theta))

eta_cosine_hourly = (eta_cosine_min +
                     (eta_cosine_max - eta_cosine_min) * np.cos(np.deg2rad(theta_z)))
eta_opt_hourly = np.clip(
    (eta_cosine_hourly / eta_cosine_design) * eta_sf_optical_design,
    eta_optical_min, eta_optical_max)
eta_opt_hourly[theta_z >= 85] = 0


# =============================================================================
# 4b. PROFILO ORARIO SOLARE / RICEVITORE (indipendente da SM e TES → calcolato una volta)
# =============================================================================

cp_avg = 1550
Q_solar_h = DNI * A_SF / 1e6                      # MW_th sul campo
Q_inc_h = np.zeros(8760)                          # MW_th incidente sul ricevitore
Q_abs_h = np.zeros(8760)                          # MW_th assorbita dal ricevitore
Q_HTF_gross_h = np.zeros(8760)                    # MW_th all'HTF (lordo)
Q_HTF_net_h = np.zeros(8760)                      # MW_th all'HTF (netto tubazioni)

for _h in range(8760):
    if Q_solar_h[_h] > 0.01:
        Q_inc = Q_solar_h[_h] * eta_opt_hourly[_h]
        Q_inc_h[_h] = Q_inc
        Q_abs_h[_h] = Q_inc * alpha_re
        Q_loss = calc_receiver_losses(T_avg_fluid_K + 100, T_amb[_h], V_wind[_h],
                                      Q_inc * 1e6) / 1e6
        Q_g = max(0.0, Q_inc - Q_loss)
        Q_HTF_gross_h[_h] = Q_g
        if Q_g > 0:
            m_dot = Q_g * 1e6 / (cp_avg * (T_out_rec - T_in_rec))
            Q_pl = m_dot * cp_avg * 2 * DT_piping / 1e6
            Q_HTF_net_h[_h] = max(0.0, Q_g - Q_pl)


# =============================================================================
# 5. MODELLO CICLO RANKINE CON PART-LOAD
# =============================================================================

def _pb_unnormalized_eta(lf):
    """η (boiler·ciclo·mech·gen) NON normalizzata al carico lf. Restituisce anche i dettagli."""
    eta_boiler = eta_boiler_des * (0.92 + 0.08 * lf)

    # Turbina HP
    f_turb_HP = 1.0 - 0.35 * (1.0 - lf) ** 1.5
    eta_is_HP = eta_is_HP_des * f_turb_HP
    T_HP_ois = T_steam_HP_in * (P_steam_LP_in / P_steam_HP_in) ** ((1.28 - 1) / 1.28)
    T_HP_out = T_steam_HP_in - eta_is_HP * (T_steam_HP_in - T_HP_ois)
    cp_HP_avg = 2.10 + 0.0015 * ((T_steam_HP_in + T_HP_out - 2 * 273.15) / 2)
    w_HP = cp_HP_avg * (T_steam_HP_in - T_HP_out)

    # Turbina LP + condensatore
    f_turb_LP = 1.0 - 0.45 * (1.0 - lf) ** 1.8
    eta_is_LP = eta_is_LP_des * f_turb_LP
    T_cond_eff = T_condensation + 3.0 * lf
    P_cond_eff = P_condenser + 300.0 * (T_cond_eff - T_condensation)
    T_LP_ois = T_steam_reheat * (P_cond_eff / P_steam_LP_in) ** ((1.13 - 1) / 1.13)
    T_LP_out = T_steam_reheat - eta_is_LP * (T_steam_reheat - T_LP_ois)
    cp_LP_avg = 2.05 + 0.0012 * ((T_steam_reheat + T_LP_out - 2 * 273.15) / 2)
    w_LP = cp_LP_avg * (T_steam_reheat - T_LP_out)

    # Pompa acqua alimento
    w_pump = 0.001008 * (P_steam_HP_in - P_cond_eff) / (eta_pump_fw * 1000)

    # Rigeneratore
    eta_regen = min(eta_regen_des * (1.0 + 0.05 * (1.0 - lf)), 0.97)
    regen_frac = eta_regen * 0.12
    T_fw_in = (T_cond_eff - 273.15) + (T_HP_out - T_condensation) * eta_regen * 0.4 + 273.15

    q_in = 2.30 * (T_steam_HP_in - T_fw_in) + 2.20 * (T_steam_reheat - T_HP_out)
    w_net = w_HP + w_LP - w_pump
    eta_cycle = float(np.clip(w_net / q_in * (1.0 + regen_frac), 0.0, 0.60))

    eta_unnorm = eta_boiler * eta_cycle * eta_mech * eta_gen
    info = {
        'eta_boiler': eta_boiler, 'eta_is_HP': eta_is_HP, 'f_turb_HP': f_turb_HP,
        'eta_is_LP': eta_is_LP, 'f_turb_LP': f_turb_LP,
        'T_cond_eff_C': T_cond_eff - 273.15, 'eta_regen': eta_regen,
        'w_HP_kJ_kg': w_HP, 'w_LP_kJ_kg': w_LP, 'w_pump_kJ_kg': w_pump,
        'w_net_kJ_kg': w_net, 'q_in_kJ_kg': q_in, 'eta_cycle_raw': eta_cycle,
    }
    return eta_unnorm, info


# Calibrazione al punto di progetto (lf = 1) → η_PB(lf=1) = eta_PB_design
_pb_unnorm_fullload, _ = _pb_unnormalized_eta(1.0)
_PB_NORM_FACTOR = eta_PB_design / _pb_unnorm_fullload if _pb_unnorm_fullload > 0 else 1.0
print(f"Calibrazione PB: η(lf=1) non normalizzata = {_pb_unnorm_fullload * 100:.3f}%  "
      f"→ norm_factor = {_PB_NORM_FACTOR:.4f}  →  η_PB_design = {eta_PB_design * 100:.1f}%")


def power_block_model(Q_available, Q_PB_nom):
    """Ritorna (P_gross [MW_e], Q_to_PB [MW_th], dict componenti)."""
    if Q_PB_nom <= 0 or Q_available <= 0:
        return 0.0, 0.0, {}
    lf = min(Q_available / Q_PB_nom, 1.0)
    if lf < 0.25:                         # carico minimo tecnico
        return 0.0, 0.0, {}
    Q_to_PB = Q_available
    eta_unnorm, info = _pb_unnormalized_eta(lf)
    P_gross = max(0.0, Q_to_PB * eta_unnorm * _PB_NORM_FACTOR)
    info['load_frac'] = lf
    info['eta_cycle'] = info['eta_cycle_raw'] * _PB_NORM_FACTOR
    info['eta_PB_total'] = P_gross / Q_to_PB
    return P_gross, Q_to_PB, info


# =============================================================================
# 6. SIMULAZIONE ANNUALE
# =============================================================================

def simulate_year(SM, TES_h):
    design = calculate_design_point(SM)
    P_net_des = design['P_net']
    Q_PB_nom = design['Q_PB_nom']
    m_HTF_des = design['m_HTF']
    rho = design['rho']
    eta_ste_des = design['eta_ste_des']

    E_max_TES = calc_TES_capacity_corrected(SM, TES_h, Q_PB_nom)

    Q_to_PB = np.zeros(8760)
    Q_defocus = np.zeros(8760)
    P_gross = np.zeros(8760)
    P_out = np.zeros(8760)
    TES_SOC = np.zeros(8760)
    E_TES = np.zeros(8760)
    load_frac_arr = np.zeros(8760)
    eta_boiler_arr = np.zeros(8760)
    eta_is_HP_arr = np.zeros(8760)
    eta_is_LP_arr = np.zeros(8760)
    eta_regen_arr = np.zeros(8760)
    T_cond_arr = np.zeros(8760)
    eta_PB_arr = np.zeros(8760)

    for h in range(8760):
        Q_net = Q_HTF_net_h[h]
        E_start = 0.0 if h == 0 else E_TES[h - 1]

        # Energia disponibile per il PB (solare + scarica TES)
        Q_from_TES_max = min(E_start, max(0.0, Q_PB_nom - Q_net))
        Q_total_avail = min(Q_PB_nom, Q_net + Q_from_TES_max)

        P_gross[h], Q_to_PB[h], comp = power_block_model(Q_total_avail, Q_PB_nom)
        if comp:
            load_frac_arr[h] = comp['load_frac']
            eta_boiler_arr[h] = comp['eta_boiler']
            eta_is_HP_arr[h] = comp['eta_is_HP']
            eta_is_LP_arr[h] = comp['eta_is_LP']
            eta_regen_arr[h] = comp['eta_regen']
            T_cond_arr[h] = comp['T_cond_eff_C']
            eta_PB_arr[h] = comp['eta_PB_total']

        # Bilancio TES
        Q_solar_to_PB = min(Q_net, Q_to_PB[h])
        Q_solar_excess = Q_net - Q_solar_to_PB
        Q_from_TES = max(0.0, Q_to_PB[h] - Q_net)
        Q_to_TES = min(Q_solar_excess, E_max_TES - E_start)
        Q_defocus[h] = max(0.0, Q_solar_excess - Q_to_TES)
        E_TES[h] = np.clip(E_start + Q_to_TES - Q_from_TES, 0.0, E_max_TES)

        # Parassite
        if Q_to_PB[h] > 0 and Q_PB_nom > 0:
            lf_h = Q_to_PB[h] / Q_PB_nom
            P_pump_h = (m_HTF_des * lf_h * Dp_pump_HTF * 1e5
                        / rho / eta_pump_hydr / eta_pump_mech_HTF / 1e6)
            P_out[h] = max(0.0, P_gross[h] - P_pump_h
                           - P_gross[h] * (aux_cooling_factor + aux_other_factor))

        TES_SOC[h] = (E_TES[h] / E_max_TES * 100.0) if E_max_TES > 0 else 0.0

    # ── Metriche annuali ──────────────────────────────────────────────────
    E_sun_GWh = np.sum(Q_solar_h) / 1000
    E_inc_GWh = np.sum(Q_inc_h) / 1000
    E_abs_GWh = np.sum(Q_abs_h) / 1000
    E_HTF_gross_GWh = np.sum(Q_HTF_gross_h) / 1000
    E_HTF_net_GWh = np.sum(Q_HTF_net_h) / 1000
    E_to_PB_GWh = np.sum(Q_to_PB) / 1000
    E_el_gross_GWh = np.sum(P_gross) / 1000
    E_el_net_GWh = np.sum(P_out) / 1000
    E_defocus_GWh = np.sum(Q_defocus) / 1000

    AEP_GWh = E_el_net_GWh
    AEP_MWh = E_el_net_GWh * 1000

    CF = AEP_MWh / (P_net_des * 8760) * 100 if P_net_des > 0 else 0
    hours_on = int(np.sum(P_out > 0.1))

    eta_opt_ann = (E_inc_GWh / E_sun_GWh * 100) if E_sun_GWh > 0 else 0          # campo → ricevitore
    eta_th = (E_HTF_gross_GWh / E_abs_GWh * 100) if E_abs_GWh > 0 else 0         # assorbita → HTF lordo
    eta_pip = (E_HTF_net_GWh / E_HTF_gross_GWh * 100) if E_HTF_gross_GWh > 0 else 0
    eta_PB_ann = (E_el_gross_GWh / E_to_PB_GWh * 100) if E_to_PB_GWh > 0 else 0
    eta_aux = (E_el_net_GWh / E_el_gross_GWh * 100) if E_el_gross_GWh > 0 else 0
    eta_def = ((E_sun_GWh - E_defocus_GWh) / E_sun_GWh * 100) if E_sun_GWh > 0 else 0
    eta_ste = (E_el_net_GWh / E_sun_GWh * 100) if E_sun_GWh > 0 else 0           # annuale

    mask = load_frac_arr > 0
    mean_boiler = np.mean(eta_boiler_arr[mask]) if mask.any() else 0
    mean_is_HP = np.mean(eta_is_HP_arr[mask]) if mask.any() else 0
    mean_is_LP = np.mean(eta_is_LP_arr[mask]) if mask.any() else 0
    mean_regen = np.mean(eta_regen_arr[mask]) if mask.any() else 0
    mean_T_cond = np.mean(T_cond_arr[mask]) if mask.any() else 0

    # ── Economia ──────────────────────────────────────────────────────────
    CAPEX = (cost_heliostat * A_SF +
             cost_tower +
             cost_receiver * A_rec +
             cost_PB * P_net_des * 1000 +
             cost_TES * E_max_TES * 1000 +
             cost_piping * pipe_length) * \
            (1 + cost_BOP_factor) * (1 + cost_EPC_factor) * (1 + cost_contingency)
    CAPEX_M = CAPEX / 1e6
    base_opex = cost_OM_base * P_net_des * 1000
    DECEX = decex_factor * CAPEX

    capex_half = CAPEX / 2.0
    NPV = -capex_half * (1 + d) - capex_half
    for y in range(1, plant_lifetime + 1):
        revenue = AEP_MWh * electricity_price * (1 - degradation_rate) ** (y - 1)
        opex_y = base_opex * (1 + inflation) ** y
        profit = revenue - opex_y - (DECEX if y == plant_lifetime else 0)
        NPV += profit / (1 + d) ** y
    NPV_M = NPV / 1e6

    # LCOE: stessa convenzione di sconto dell'NPV (anno y → (1+d)^y)
    CAPEX_PV = capex_half * (1 + d) + capex_half
    OPEX_PV = sum(base_opex * (1 + inflation) ** y / (1 + d) ** y
                  for y in range(1, plant_lifetime + 1))
    DECEX_PV = DECEX / (1 + d) ** plant_lifetime
    AEP_PV = sum(AEP_MWh * (1 - degradation_rate) ** (y - 1) / (1 + d) ** y
                 for y in range(1, plant_lifetime + 1))
    LCOE = (CAPEX_PV + OPEX_PV + DECEX_PV) / AEP_PV if AEP_PV > 0 else np.nan

    CAPEX_detail = {
        'heliostats': cost_heliostat * A_SF,
        'tower': cost_tower,
        'receiver': cost_receiver * A_rec,
        'power_block': cost_PB * P_net_des * 1000,
        'TES': cost_TES * E_max_TES * 1000,
        'piping': cost_piping * pipe_length,
    }

    return {
        'SM': SM, 'TES_h': TES_h, 'TES_MWh': E_max_TES, 'P_net': P_net_des,
        'eta_ste_des_%': eta_ste_des,
        'eta_ste_%': eta_ste,
        'AEP_MWh': AEP_MWh,
        'AEP_GWh': AEP_GWh,
        'E_sun_GWh': E_sun_GWh, 'E_abs_GWh': E_abs_GWh,
        'E_HTF_gross_GWh': E_HTF_gross_GWh, 'E_HTF_net_GWh': E_HTF_net_GWh,
        'E_to_PB_GWh': E_to_PB_GWh, 'E_el_gross_GWh': E_el_gross_GWh,
        'E_el_net_GWh': E_el_net_GWh, 'E_defocus_GWh': E_defocus_GWh,
        'CF_%': CF, 'hours_on': hours_on,
        'eta_opt_%': eta_opt_ann, 'eta_th_%': eta_th, 'eta_pip_%': eta_pip,
        'eta_PB_%': eta_PB_ann, 'eta_aux_%': eta_aux, 'eta_def_%': eta_def,
        'mean_eta_boiler': mean_boiler, 'mean_eta_is_HP': mean_is_HP,
        'mean_eta_is_LP': mean_is_LP, 'mean_eta_regen': mean_regen,
        'mean_T_cond_C': mean_T_cond,
        'CAPEX_M$': CAPEX_M,
        'base_OPEX_k$': base_opex / 1000,
        'OPEX_y1_k$': base_opex * (1 + inflation) / 1000,
        'OPEX_y25_k$': base_opex * (1 + inflation) ** 25 / 1000,
        'DECEX_M$': DECEX / 1e6,
        'NPV_M$': NPV_M, 'LCOE_$/MWh': LCOE,
        # Array orari
        'Q_solar': Q_solar_h, 'Q_to_PB': Q_to_PB, 'P_out': P_out, 'TES_SOC': TES_SOC,
        'Q_HTF_gross_hourly_profile': Q_HTF_gross_h,
        'Q_HTF_net_hourly_profile': Q_HTF_net_h,
        'P_gross_hourly_profile': P_gross,
        'load_frac_hourly': load_frac_arr, 'eta_PB_hourly': eta_PB_arr,
        'eta_boiler_hourly': eta_boiler_arr,
        'eta_is_HP_hourly': eta_is_HP_arr, 'eta_is_LP_hourly': eta_is_LP_arr,
        'CAPEX_detail': CAPEX_detail,
    }


HOURLY_COLS = ['Q_solar', 'Q_to_PB', 'P_out', 'TES_SOC', 'CAPEX_detail',
               'Q_HTF_gross_hourly_profile', 'Q_HTF_net_hourly_profile',
               'P_gross_hourly_profile', 'load_frac_hourly', 'eta_PB_hourly',
               'eta_boiler_hourly', 'eta_is_HP_hourly', 'eta_is_LP_hourly']


# =============================================================================
# 7. STAGE 1: OTTIMIZZAZIONE SM (TES di riferimento)
# =============================================================================

print("\n" + "=" * 80)
print("STAGE 1: OTTIMIZZAZIONE SOLAR MULTIPLE")
print("=" * 80)
print(f"TES di riferimento: {TES_ref} ore\n")

results_SM = []
for SM in SM_range:
    res = simulate_year(SM, TES_ref)
    results_SM.append(res)
    print(f"SM={SM:.1f} | P_net={res['P_net']:.1f}MW | η_ste_des={res['eta_ste_des_%']:.2f}% | "
          f"η_ste={res['eta_ste_%']:.2f}% | AEP={res['AEP_MWh']:.0f}MWh | "
          f"LCOE=${res['LCOE_$/MWh']:.1f}/MWh | NPV=${res['NPV_M$']:.1f}M")

df_SM = pd.DataFrame(results_SM)
SM_opt = df_SM.loc[df_SM['NPV_M$'].idxmax(), 'SM']
row = df_SM[df_SM['SM'] == SM_opt].iloc[0]
print(f"\nSM OTTIMALE = {SM_opt:.1f}  |  P_net {row['P_net']:.1f} MW  |  "
      f"η_ste_des {row['eta_ste_des_%']:.2f}%  |  η_ste {row['eta_ste_%']:.2f}%  |  "
      f"AEP {row['AEP_MWh']:.0f} MWh  |  NPV ${row['NPV_M$']:.2f}M  |  "
      f"LCOE ${row['LCOE_$/MWh']:.2f}/MWh\n")


# =============================================================================
# 8. STAGE 2: GRIGLIA COMPLETA SM × TES  (η_ste_des, η_ste, AEP per ogni coppia)
# =============================================================================

print("=" * 80)
print("STAGE 2: GRIGLIA COMPLETA SM × TES")
print("=" * 80)
print(f"{len(SM_range)} SM × {len(TES_range)} TES = {len(SM_range) * len(TES_range)} simulazioni\n")

results_grid = []
for SM in SM_range:
    for TES_h in TES_range:
        # riusa Stage 1 quando la coppia coincide
        if TES_h == TES_ref:
            res = next(r for r in results_SM if r['SM'] == SM)
        else:
            res = simulate_year(SM, TES_h)
        results_grid.append(res)
        print(f"SM={SM:.1f} TES={TES_h:2d}h | TES_cap={res['TES_MWh']:.0f}MWh | CF={res['CF_%']:.1f}% | "
              f"η_ste_des={res['eta_ste_des_%']:.2f}% | η_ste={res['eta_ste_%']:.2f}% | "
              f"AEP={res['AEP_MWh']:.0f}MWh | NPV=${res['NPV_M$']:.1f}M | "
              f"LCOE=${res['LCOE_$/MWh']:.1f}")

df_grid = pd.DataFrame(results_grid)
df_TES = df_grid[np.isclose(df_grid['SM'], SM_opt)].reset_index(drop=True)   # slice a SM ottimo
TES_opt = df_TES.loc[df_TES['NPV_M$'].idxmax(), 'TES_h']

row = df_TES[df_TES['TES_h'] == TES_opt].iloc[0]
print(f"\nTES OTTIMALE (SM={SM_opt:.1f}) = {TES_opt:.0f}h ({row['TES_MWh']:.0f} MWh)  |  "
      f"CF {row['CF_%']:.1f}%  |  η_ste_des {row['eta_ste_des_%']:.2f}%  |  "
      f"η_ste {row['eta_ste_%']:.2f}%  |  AEP {row['AEP_MWh']:.0f} MWh  |  "
      f"NPV ${row['NPV_M$']:.2f}M  |  LCOE ${row['LCOE_$/MWh']:.2f}/MWh\n")


# =============================================================================
# 9. CONFIGURAZIONE OTTIMALE FINALE
# =============================================================================

optimal = df_TES[df_TES['TES_h'] == TES_opt].iloc[0]

print("=" * 80)
print("CONFIGURAZIONE OTTIMALE FINALE")
print("=" * 80)
print(f"Solar Multiple: {SM_opt:.1f}  |  TES: {TES_opt:.0f}h ({optimal['TES_MWh']:.0f} MWh)")
print(f"Power Block: {optimal['P_net']:.1f} MW netto")
print(f"AEP: {optimal['AEP_GWh']:.1f} GWh ({optimal['AEP_MWh']:.0f} MWh)  |  "
      f"CF: {optimal['CF_%']:.1f}%  |  Ore on: {optimal['hours_on']:.0f} h/yr")
print(f"\nFLUSSI ENERGETICI (GWh/yr):")
print(f"  Solare campo: {optimal['E_sun_GWh']:.1f}  |  Assorbita: {optimal['E_abs_GWh']:.1f}  |  "
      f"HTF lordo: {optimal['E_HTF_gross_GWh']:.1f}  |  HTF netto: {optimal['E_HTF_net_GWh']:.1f}")
print(f"  Al PB: {optimal['E_to_PB_GWh']:.1f}  |  El.lorda: {optimal['E_el_gross_GWh']:.1f}  |  "
      f"El.netta: {optimal['E_el_net_GWh']:.1f}  |  Defocus: {optimal['E_defocus_GWh']:.1f}")
print(f"\nEFFICIENZE (%):")
print(f"  η_ste design = {optimal['eta_ste_des_%']:.2f}   η_ste annuale = {optimal['eta_ste_%']:.2f}")
print(f"  η_opt={optimal['eta_opt_%']:.2f}  η_th={optimal['eta_th_%']:.2f}  "
      f"η_pip={optimal['eta_pip_%']:.2f}  η_PB={optimal['eta_PB_%']:.2f}  η_aux={optimal['eta_aux_%']:.2f}")
print(f"\nCOMPONENTI PB (medie sulle ore di funzionamento):")
print(f"  Boiler {optimal['mean_eta_boiler'] * 100:.2f}% (des {eta_boiler_des * 100:.1f}) | "
      f"HP {optimal['mean_eta_is_HP'] * 100:.2f}% (des {eta_is_HP_des * 100:.1f}) | "
      f"LP {optimal['mean_eta_is_LP'] * 100:.2f}% (des {eta_is_LP_des * 100:.1f}) | "
      f"Regen {optimal['mean_eta_regen'] * 100:.2f}% (des {eta_regen_des * 100:.1f}) | "
      f"T_cond {optimal['mean_T_cond_C']:.1f}°C")
capex_d = optimal['CAPEX_detail']
print(f"\nECONOMIA: CAPEX ${optimal['CAPEX_M$']:.1f}M  "
      f"(el:{capex_d['heliostats'] / 1e6:.0f} + torre:{capex_d['tower'] / 1e6:.0f} + "
      f"ric:{capex_d['receiver'] / 1e6:.0f} + PB:{capex_d['power_block'] / 1e6:.0f} + "
      f"TES:{capex_d['TES'] / 1e6:.0f} + tub:{capex_d['piping'] / 1e6:.1f})M")
print(f"  NPV ${optimal['NPV_M$']:.1f}M  |  LCOE ${optimal['LCOE_$/MWh']:.2f}/MWh")
print("=" * 80)


# =============================================================================
# 10. VISUALIZZAZIONE
# =============================================================================

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(3, 4, hspace=0.38, wspace=0.32)

ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(df_SM['SM'], df_SM['NPV_M$'], 'o-', lw=2, ms=7, color='steelblue')
ax1.plot(SM_opt, df_SM.loc[df_SM['SM'] == SM_opt, 'NPV_M$'].values[0], 'r*', ms=18,
         label=f'Opt SM={SM_opt:.1f}')
ax1.axhline(0, color='k', ls='--', alpha=0.3)
ax1.set_xlabel('Solar Multiple'); ax1.set_ylabel('NPV (M$)')
ax1.set_title('SM Optimization', fontweight='bold'); ax1.grid(alpha=0.3); ax1.legend(fontsize=8)

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(df_SM['SM'], df_SM['LCOE_$/MWh'], 's-', lw=2, ms=7, color='darkgreen')
ax2.plot(SM_opt, df_SM.loc[df_SM['SM'] == SM_opt, 'LCOE_$/MWh'].values[0], 'r*', ms=18)
ax2.set_xlabel('Solar Multiple'); ax2.set_ylabel('LCOE ($/MWh)')
ax2.set_title('LCOE vs SM', fontweight='bold'); ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(df_SM['SM'], df_SM['eta_ste_des_%'], 'D--', lw=2, ms=6, color='orange', label='η_ste design')
ax3.plot(df_SM['SM'], df_SM['eta_ste_%'], 'D-', lw=2, ms=6, color='crimson', label='η_ste annual')
ax3.set_xlabel('Solar Multiple'); ax3.set_ylabel('η_ste (%)')
ax3.set_title('η_ste vs SM', fontweight='bold'); ax3.grid(alpha=0.3); ax3.legend(fontsize=8)

ax3b = fig.add_subplot(gs[0, 3])
ax3b.plot(df_SM['SM'], df_SM['eta_PB_%'], 'D-', lw=2, ms=6, color='crimson', label='η_PB annual')
ax3b.axhline(eta_PB_design * 100, color='k', ls='--', alpha=0.5, label=f'Design {eta_PB_design * 100:.0f}%')
ax3b.plot(df_SM['SM'], df_SM['mean_eta_boiler'] * 100, '^-', lw=1.5, ms=5, color='orange', label='Boiler')
ax3b.plot(df_SM['SM'], df_SM['mean_eta_is_HP'] * 100, 'v-', lw=1.5, ms=5, color='blue', label='Turb HP')
ax3b.plot(df_SM['SM'], df_SM['mean_eta_is_LP'] * 100, 'p-', lw=1.5, ms=5, color='purple', label='Turb LP')
ax3b.set_xlabel('Solar Multiple'); ax3b.set_ylabel('Efficiency (%)')
ax3b.set_title('PB Components vs SM', fontweight='bold'); ax3b.grid(alpha=0.3); ax3b.legend(fontsize=7)

ax4 = fig.add_subplot(gs[1, 0])
ax4.plot(df_TES['TES_h'], df_TES['NPV_M$'], 'o-', lw=2, ms=7, color='purple')
ax4.plot(TES_opt, df_TES.loc[df_TES['TES_h'] == TES_opt, 'NPV_M$'].values[0], 'r*', ms=18,
         label=f'Opt {TES_opt:.0f}h')
ax4.axhline(0, color='k', ls='--', alpha=0.3)
ax4.set_xlabel('TES Size (h)'); ax4.set_ylabel('NPV (M$)')
ax4.set_title(f'TES Optimization (SM={SM_opt:.1f})', fontweight='bold')
ax4.grid(alpha=0.3); ax4.legend(fontsize=8)

ax5 = fig.add_subplot(gs[1, 1])
ax5.plot(df_TES['TES_h'], df_TES['CF_%'], 's-', lw=2, ms=7, color='steelblue')
ax5.plot(TES_opt, df_TES.loc[df_TES['TES_h'] == TES_opt, 'CF_%'].values[0], 'r*', ms=18)
ax5.set_xlabel('TES Size (h)'); ax5.set_ylabel('Capacity Factor (%)')
ax5.set_title('CF vs TES', fontweight='bold'); ax5.grid(alpha=0.3)

ax6 = fig.add_subplot(gs[1, 2])
ax6.plot(df_TES['TES_h'], df_TES['eta_ste_des_%'], 'D--', lw=2, ms=6, color='orange', label='η_ste design')
ax6.plot(df_TES['TES_h'], df_TES['eta_ste_%'], 'D-', lw=2, ms=6, color='crimson', label='η_ste annual')
ax6.set_xlabel('TES Size (h)'); ax6.set_ylabel('η_ste (%)')
ax6b = ax6.twinx()
ax6b.plot(df_TES['TES_h'], df_TES['AEP_GWh'], 'o-', lw=2, ms=6, color='navy', label='AEP (GWh)')
ax6b.set_ylabel('AEP (GWh/yr)', color='navy'); ax6b.tick_params(axis='y', labelcolor='navy')
ax6.set_title('η_ste & AEP vs TES', fontweight='bold'); ax6.grid(alpha=0.3)
_l1, _n1 = ax6.get_legend_handles_labels(); _l2, _n2 = ax6b.get_legend_handles_labels()
ax6.legend(_l1 + _l2, _n1 + _n2, fontsize=7, loc='lower right')

ax7 = fig.add_subplot(gs[1, 3])
lf_op = optimal['load_frac_hourly']
eta_op = optimal['eta_PB_hourly']
ax7.scatter(lf_op[lf_op > 0] * 100, eta_op[lf_op > 0] * 100, alpha=0.15, s=2, color='steelblue')
lf_curve = np.linspace(0.25, 1.0, 100)
eta_curve = [power_block_model(lf_c * 100, 100)[0] / (lf_c * 100) for lf_c in lf_curve]
ax7.plot(lf_curve * 100, np.array(eta_curve) * 100, 'r-', lw=2, label='Part-load curve')
ax7.axhline(eta_PB_design * 100, color='k', ls='--', alpha=0.5, label='Design')
ax7.set_xlabel('PB Load Fraction (%)'); ax7.set_ylabel('η_PB (%)')
ax7.set_title('Hourly η_PB Scatter', fontweight='bold'); ax7.grid(alpha=0.3); ax7.legend(fontsize=8)

ax8 = fig.add_subplot(gs[2, 0:2])
energies = [optimal['E_sun_GWh'], optimal['E_abs_GWh'], optimal['E_HTF_gross_GWh'],
            optimal['E_HTF_net_GWh'], optimal['E_to_PB_GWh'],
            optimal['E_el_gross_GWh'], optimal['E_el_net_GWh']]
labels = ['Solar\nField', 'Absorbed\nRec', 'HTF\nGross', 'HTF\nNet', 'To\nPB', 'El.\nGross', 'El.\nNet']
colors = ['gold', 'orange', 'darkorange', 'tomato', 'darkred', 'steelblue', 'navy']
bars = ax8.barh(labels, energies, color=colors, edgecolor='k', lw=1.2)
for i, (bar, e) in enumerate(zip(bars, energies)):
    ax8.text(e + max(energies) * 0.01, i, f'{e:.1f}', va='center', fontsize=9, fontweight='bold')
ax8.set_xlabel('Energy (GWh/year)'); ax8.set_title('Annual Energy Flows', fontweight='bold')
ax8.grid(axis='x', alpha=0.3)

ax9 = fig.add_subplot(gs[2, 2:4])
eff_labels = ['η_opt', 'η_th', 'η_pip', 'η_PB\n(annual)', 'η_aux', 'η_ste\ndesign', 'η_ste\nannual']
eff_values = [optimal['eta_opt_%'], optimal['eta_th_%'], optimal['eta_pip_%'],
              optimal['eta_PB_%'], optimal['eta_aux_%'],
              optimal['eta_ste_des_%'], optimal['eta_ste_%']]
eff_colors = ['gold', 'orange', 'coral', 'crimson', 'steelblue', 'sienna', 'darkgreen']
bars2 = ax9.bar(eff_labels, eff_values, color=eff_colors, edgecolor='k', lw=1.2)
ax9.axhline(eta_PB_design * 100, color='crimson', ls='--', alpha=0.4, label=f'PB design {eta_PB_design * 100:.0f}%')
for bar, val in zip(bars2, eff_values):
    ax9.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax9.set_ylabel('Efficiency (%)'); ax9.set_ylim(0, 105)
ax9.set_title('Efficiencies (Optimal Config.)', fontweight='bold'); ax9.grid(axis='y', alpha=0.3)
ax9.legend(fontsize=8)

plt.suptitle(f'CSP Tower Optimization — {plant_name}\n'
             f'Detailed Rankine Cycle Model (HP+LP Turbines, Reheater, Regenerator)',
             fontsize=14, fontweight='bold', y=0.998)
save_fig(fig, 'optimization_results.png')


# =============================================================================
# 11. PROFILI OPERATIVI STAGIONALI
# =============================================================================

def plot_operation_profile(start_day, title_date, filename):
    ds = (start_day - 1) * 24
    hp = np.arange(72)
    Q_sol = optimal['Q_solar'][ds:ds + 72]
    Q_pb = optimal['Q_to_PB'][ds:ds + 72]
    SOC = optimal['TES_SOC'][ds:ds + 72]
    P_o = optimal['P_out'][ds:ds + 72]
    lf = optimal['load_frac_hourly'][ds:ds + 72]
    eta_b = optimal['eta_boiler_hourly'][ds:ds + 72]
    eta_HP = optimal['eta_is_HP_hourly'][ds:ds + 72]
    eta_LP = optimal['eta_is_LP_hourly'][ds:ds + 72]

    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=True)

    axes[0].fill_between(hp, 0, Q_sol, alpha=0.2, color='gold')
    axes[0].plot(hp, Q_sol, 'o-', ms=4, color='orange', label='Solar Field')
    axes[0].plot(hp, Q_pb, 's-', ms=4, color='red', label='To PB')
    axes[0].set_ylabel('MW_th')
    axes[0].set_title(f'Operation: {title_date}', fontsize=13, fontweight='bold')

    axes[1].fill_between(hp, 0, SOC, alpha=0.3, color='steelblue')
    axes[1].plot(hp, SOC, '-', lw=2, color='navy', label='TES SOC')
    axes[1].set_ylabel('TES SOC [%]'); axes[1].set_ylim(0, 105)

    axes[2].fill_between(hp, 0, P_o, alpha=0.3, color='green')
    axes[2].plot(hp, P_o, '-', lw=2, color='darkgreen', label='Net power')
    axes[2].set_ylabel('Power [MW_e]')

    axes[3].bar(hp, lf * 100, color='steelblue', alpha=0.7, label='Load fraction')
    axes[3].axhline(100, color='k', ls='--', alpha=0.4)
    axes[3].axhline(25, color='red', ls='--', alpha=0.4, label='Min load 25%')
    axes[3].set_ylabel('PB Load [%]'); axes[3].set_ylim(0, 115)

    axes[4].plot(hp, eta_b * 100, 'o-', ms=4, color='orange', label='Boiler η')
    axes[4].plot(hp, eta_HP * 100, 's-', ms=4, color='blue', label='Turb HP η_is')
    axes[4].plot(hp, eta_LP * 100, 'D-', ms=4, color='purple', label='Turb LP η_is')
    axes[4].axhline(eta_boiler_des * 100, color='orange', ls='--', alpha=0.4)
    axes[4].axhline(eta_is_HP_des * 100, color='blue', ls='--', alpha=0.4)
    axes[4].axhline(eta_is_LP_des * 100, color='purple', ls='--', alpha=0.4)
    axes[4].set_ylabel('Component η (%)'); axes[4].set_ylim(50, 100)
    axes[4].set_xlabel('Hours from start of period')

    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(loc='upper right', fontsize=8)
        ax.axvline(24, color='k', ls='--', alpha=0.15)
        ax.axvline(48, color='k', ls='--', alpha=0.15)

    plt.tight_layout()
    save_fig(fig, filename)


plot_operation_profile(172, "21-22-23 Giugno", "profile_june.png")
plot_operation_profile(43, "12-13-14 Febbraio", "profile_february.png")
plot_operation_profile(293, "20-21-22 Ottobre", "profile_october.png")


# =============================================================================
# 12. EXPORT RISULTATI
# =============================================================================

df_SM.drop(columns=HOURLY_COLS, errors='ignore').to_csv(res_path('stage1_SM_optimization.csv'), index=False)

df_grid_export = (df_grid.drop(columns=HOURLY_COLS, errors='ignore')
                  .sort_values(['SM', 'TES_h']).reset_index(drop=True))
priority = ['SM', 'TES_h', 'eta_ste_des_%', 'eta_ste_%', 'AEP_MWh', 'AEP_GWh']
df_grid_export = df_grid_export[priority + [c for c in df_grid_export.columns if c not in priority]]
df_grid_export.to_csv(res_path('stage2_TES_SM_grid_optimization.csv'), index=False)
df_TES.drop(columns=HOURLY_COLS, errors='ignore').to_csv(res_path('stage2_TES_optimization.csv'), index=False)

pivots = {
    'eta_ste_des_%': df_grid_export.pivot(index='TES_h', columns='SM', values='eta_ste_des_%'),
    'eta_ste_annual_%': df_grid_export.pivot(index='TES_h', columns='SM', values='eta_ste_%'),
    'AEP_MWh': df_grid_export.pivot(index='TES_h', columns='SM', values='AEP_MWh'),
    'LCOE_$_MWh': df_grid_export.pivot(index='TES_h', columns='SM', values='LCOE_$/MWh'),
    'NPV_M$': df_grid_export.pivot(index='TES_h', columns='SM', values='NPV_M$'),
}
try:
    with pd.ExcelWriter(res_path('SM_TES_pivot_tables.xlsx'), engine='openpyxl') as writer:
        for name, pv in pivots.items():
            pv.to_excel(writer, sheet_name=name[:31])
    pivot_msg = "SM_TES_pivot_tables.xlsx"
except Exception as e:
    for name, pv in pivots.items():
        pv.to_csv(res_path(f"pivot_{name.replace('%', 'pct').replace('$', 'USD')}.csv"))
    pivot_msg = f"pivot_*.csv (openpyxl non disponibile: {e})"

summary_data = {
    'Parameter': [
        'Solar Field Area (km²)', 'Number of Heliostats', 'Solar Multiple',
        'TES Size (hours)', 'TES Size (MWh)', 'Power Block (MW)',
        'AEP (GWh)', 'AEP (MWh)', 'Capacity Factor (%)', 'Operating Hours (h/yr)',
        'η_optical (%)', 'η_thermal (%)', 'η_piping (%)', 'η_PB annual (%)', 'η_aux (%)',
        'η_ste design (%)', 'η_ste annual (%)',
        'Mean η_boiler (%)', 'Mean η_is_HP (%)', 'Mean η_is_LP (%)', 'Mean η_regen (%)', 'Mean T_cond (°C)',
        'CAPEX (M$)', 'OPEX y1 (k$/yr)', 'OPEX y25 (k$/yr)', 'DECEX (M$)', 'NPV (M$)', 'LCOE ($/MWh)'
    ],
    'Value': [
        f'{A_SF / 1e6:.3f}', f'{N_heliostats:,}', f'{SM_opt:.1f}',
        f'{TES_opt:.0f}', f'{optimal["TES_MWh"]:.0f}', f'{optimal["P_net"]:.1f}',
        f'{optimal["AEP_GWh"]:.1f}', f'{optimal["AEP_MWh"]:.0f}', f'{optimal["CF_%"]:.1f}',
        f'{optimal["hours_on"]:.0f}',
        f'{optimal["eta_opt_%"]:.2f}', f'{optimal["eta_th_%"]:.2f}', f'{optimal["eta_pip_%"]:.2f}',
        f'{optimal["eta_PB_%"]:.2f}', f'{optimal["eta_aux_%"]:.2f}',
        f'{optimal["eta_ste_des_%"]:.2f}', f'{optimal["eta_ste_%"]:.2f}',
        f'{optimal["mean_eta_boiler"] * 100:.2f}', f'{optimal["mean_eta_is_HP"] * 100:.2f}',
        f'{optimal["mean_eta_is_LP"] * 100:.2f}', f'{optimal["mean_eta_regen"] * 100:.2f}',
        f'{optimal["mean_T_cond_C"]:.1f}',
        f'{optimal["CAPEX_M$"]:.1f}', f'{optimal["OPEX_y1_k$"]:.0f}',
        f'{optimal["OPEX_y25_k$"]:.0f}', f'{optimal["DECEX_M$"]:.2f}',
        f'{optimal["NPV_M$"]:.1f}', f'{optimal["LCOE_$/MWh"]:.2f}'
    ]
}
pd.DataFrame(summary_data).to_csv(res_path('optimal_configuration_summary.csv'), index=False)


# =============================================================================
# 13. SUPERFICI 3D SM × TES  (LCOE, η_ste annuale, AEP) — dalla griglia già calcolata
# =============================================================================

SM_grid, TES_grid = np.meshgrid(SM_range, TES_range)


def surface_from_grid(col):
    Z = np.zeros_like(SM_grid, dtype=float)
    for i, tes_h in enumerate(TES_range):
        for j, sm in enumerate(SM_range):
            m = (np.isclose(df_grid_export['SM'], sm)) & (df_grid_export['TES_h'] == tes_h)
            Z[i, j] = df_grid_export.loc[m, col].values[0]
    return Z


def plot_surface(Z, zlabel, title, cmap, fname, use_min=True):
    f = plt.figure(figsize=(12, 8))
    ax = f.add_subplot(111, projection='3d')
    surf = ax.plot_surface(SM_grid, TES_grid, Z, cmap=cmap, linewidth=0.5, antialiased=True, alpha=0.9)
    ax.set_xlabel('Solar Multiple'); ax.set_ylabel('TES (h)'); ax.set_zlabel(zlabel)
    ax.set_title(title, fontweight='bold')
    f.colorbar(surf, shrink=0.5, aspect=10)
    idx = np.unravel_index(np.argmin(Z) if use_min else np.argmax(Z), Z.shape)
    ax.scatter(SM_grid[idx], TES_grid[idx], Z[idx], color='red', s=150, marker='*')
    ax.view_init(elev=30, azim=-135)
    plt.tight_layout(); save_fig(f, fname)
    return idx


LCOE_surface = surface_from_grid('LCOE_$/MWh')
ETA_surface = surface_from_grid('eta_ste_%')
AEP_surface = surface_from_grid('AEP_MWh') / 1000   # GWh

i_l = plot_surface(LCOE_surface, 'LCOE [$/MWh]', 'LCOE Sensitivity: SM × TES', cm.viridis_r,
                   'LCOE_3D_Surface.png', use_min=True)
i_e = plot_surface(ETA_surface, 'η_ste annual [%]', 'Annual Solar-to-Electric Efficiency: SM × TES',
                   cm.plasma, 'eta_ste_3D_Surface.png', use_min=False)
i_a = plot_surface(AEP_surface, 'AEP [GWh/yr]', 'Annual Energy Production: SM × TES',
                   cm.YlOrRd, 'AEP_3D_Surface.png', use_min=False)

print(f"\nMin LCOE: {LCOE_surface[i_l]:.2f} $/MWh @ SM={SM_grid[i_l]:.1f}, TES={TES_grid[i_l]:.0f}h")
print(f"Max η_ste annuale: {ETA_surface[i_e]:.2f}% @ SM={SM_grid[i_e]:.1f}, TES={TES_grid[i_e]:.0f}h")
print(f"Max AEP: {AEP_surface[i_a]:.1f} GWh @ SM={SM_grid[i_a]:.1f}, TES={TES_grid[i_a]:.0f}h")


# =============================================================================
# 14. EXPORT BILANCI ENERGETICI PERIODI SPECIFICI (stessi giorni dei grafici)
# =============================================================================

# giorno dell'anno d → ore da (d-1)*24 a (d+2)*24
periods = {
    'June_21_23': (171 * 24, 174 * 24),   # giorni 172-174
    'Feb_12_14': (42 * 24, 45 * 24),      # giorni 43-45  (12-14 febbraio)
    'Oct_20_22': (292 * 24, 295 * 24),    # giorni 293-295
}
rows = []
for p_name, (start, end) in periods.items():
    for h in range(start, end):
        rows.append({
            'Period': p_name.replace('_', ' '),
            'Hour_of_Year': h + 1,
            'DNI [W/m2]': DNI[h],
            'Optical Efficiency [-]': eta_opt_hourly[h],
            'Solar Power on Field [MW_th]': optimal['Q_solar'][h],
            'HTF Gross Power [MW_th]': optimal['Q_HTF_gross_hourly_profile'][h],
            'HTF Net Power [MW_th]': optimal['Q_HTF_net_hourly_profile'][h],
            'Power to Power Block [MW_th]': optimal['Q_to_PB'][h],
            'PB Load Fraction [-]': optimal['load_frac_hourly'][h],
            'η_boiler [-]': optimal['eta_boiler_hourly'][h],
            'η_is_HP [-]': optimal['eta_is_HP_hourly'][h],
            'η_is_LP [-]': optimal['eta_is_LP_hourly'][h],
            'η_PB_total [-]': optimal['eta_PB_hourly'][h],
            'Electricity Gross [MW_e]': optimal['P_gross_hourly_profile'][h],
            'Electricity Net [MW_e]': optimal['P_out'][h],
            'TES SOC [%]': optimal['TES_SOC'][h],
        })
pd.DataFrame(rows).to_csv(res_path('Energetic_Balances_Periods.csv'), index=False)

# =============================================================================
# 15. FIGURE AGGIUNTIVE (README / REPORT)
# =============================================================================

C_SUN, C_HTF, C_PB, C_EL, C_GREY = "#F2A900", "#D1495B", "#2E6F95", "#1B3A57", "#9AA5B1"


def fig_plant_schematic():
    """Schema concettuale dell'impianto: campo eliostati -> ricevitore -> TES -> ciclo Rankine."""
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13.9); ax.set_ylim(-0.3, 5.4); ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.5))
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=10.5, weight="bold")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.2, color="#333333")

    def arrow(p0, p1, c, conn="arc3"):
        ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="-|>", color=c, lw=2, connectionstyle=conn,
                                                shrinkA=0, shrinkB=0))

    def label(x, y, t, c, **kw):
        ax.text(x, y, t, color=c, fontsize=8.5, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1), **kw)

    # blocchi
    box(0.1, 1.9, 2.3, 1.7, "Heliostat field",
        f"{N_heliostats:,} × {heliostat_area} m²\nη_opt,des = {eta_sf_optical_design:.3f}", "#FFF4D6", C_SUN)
    box(3.2, 3.5, 3.2, 1.5, "Tower receiver",
        f"{tower_height} m tower · {D_rec} m × {H_rec} m external\nsolar salt {T_in_rec - 273.15:.0f} → "
        f"{T_out_rec - 273.15:.0f} °C", "#FBE3E6", C_HTF)
    box(3.2, 0.9, 1.3, 1.5, "Cold tank", f"{T_in_rec - 273.15:.0f} °C", "#E6EEF5", C_PB)
    box(5.1, 0.9, 1.3, 1.5, "Hot tank", f"{T_out_rec - 273.15:.0f} °C", "#FBE3E6", C_HTF)
    box(7.3, 0.9, 2.3, 1.5, "Steam generator", "preheat · evaporate\nsuperheat · reheat", "#FBE3E6", C_HTF)
    box(10.5, 3.5, 2.6, 1.5, "Steam Rankine cycle",
        f"HP {P_steam_HP_in / 1e6:.0f} MPa / {T_steam_HP_in - 273.15:.0f} °C, reheat\n"
        f"η_PB,des = {eta_PB_design * 100:.0f} %", "#E6EEF5", C_PB)
    box(10.5, 0.9, 2.6, 1.5, "Dry condenser", f"T_cond = {T_condensation - 273.15:.0f} °C (no water)",
        "#EEF1F4", C_GREY)

    # flussi
    arrow((2.4, 3.2), (3.2, 4.0), C_SUN);              label(2.55, 3.85, "concentrated\nsunlight", C_SUN)
    arrow((3.85, 2.4), (3.85, 3.5), C_PB)                # sale freddo al ricevitore
    arrow((5.75, 3.5), (5.75, 2.4), C_HTF)               # sale caldo al serbatoio
    arrow((6.4, 1.65), (7.3, 1.65), C_HTF);            label(6.85, 1.95, "hot salt", C_HTF)
    arrow((8.45, 0.9), (3.85, 0.9), C_PB, "arc,angleA=-90,angleB=-90,armA=25,armB=25,rad=8")
    label(6.15, 0.15, "cold salt back to cold tank", C_PB)
    arrow((9.6, 2.1), (10.5, 4.0), C_PB);              label(9.85, 3.3, "steam", C_PB)
    arrow((11.8, 3.5), (11.8, 2.4), C_GREY)
    arrow((10.5, 1.65), (9.6, 1.65), C_PB);            label(10.05, 1.95, "feedwater", C_PB)
    arrow((13.1, 4.25), (13.55, 4.25), C_EL);          ax.text(13.6, 4.25, "grid", fontsize=10,
                                                              weight="bold", color=C_EL, va="center")
    ax.text(0.1, 5.2, f"{plant_name} – plant layout (two-tank direct molten-salt storage)",
            fontsize=12, weight="bold")
    fig.tight_layout()
    save_fig(fig, "plant_schematic.png", weather_dependent=False)


def fig_optical_losses():
    """Catena delle efficienze ottiche al punto di progetto (dati SolarPILOT)."""
    steps = [("Cosine", eta_cosine_design), ("Reflection", eta_reflection), ("Blocking", eta_blocking),
             ("Attenuation", eta_attenuation), ("Intercept", eta_intercept),
             ("Receiver\nabsorption", eta_absorption)]
    level = 100.0
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.bar(0, level, color=C_SUN, edgecolor="k")
    ax.text(0, level + 1.5, "100 %", ha="center", weight="bold")
    for i, (name, eta) in enumerate(steps, start=1):
        loss = level * (1 - eta)
        ax.bar(i, loss, bottom=level - loss, color=C_HTF, edgecolor="k", alpha=0.85)
        ax.text(i, level + 1.5, f"−{loss:.1f}", ha="center", fontsize=9, color=C_HTF)
        level -= loss
        ax.plot([i - 0.4, i + 1.4], [level, level], color="k", lw=0.8, ls=":")
    ax.bar(len(steps) + 1, level, color=C_PB, edgecolor="k")
    ax.text(len(steps) + 1, level + 1.5, f"{level:.1f} %", ha="center", weight="bold")
    ax.set_xticks(range(len(steps) + 2), ["Sun on\nfield"] + [n for n, _ in steps] + ["Absorbed\nby receiver"])
    ax.set_ylabel("% of solar power on the field (DNI × A_SF)")
    ax.set_ylim(0, 112)
    ax.set_title("Design-point optical loss chain (SolarPILOT, DNI = 950 W/m²)", weight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "optical_losses_design.png", weather_dependent=False)


def fig_part_load():
    """Curva di rendimento a carico parziale del ciclo Rankine e dei suoi componenti."""
    lf = np.linspace(0.25, 1.0, 76)
    eta_pb, boiler, hp, lp = [], [], [], []
    for x in lf:
        P, Q, info = power_block_model(x * 100, 100)
        eta_pb.append(P / Q * 100); boiler.append(info["eta_boiler"] * 100)
        hp.append(info["eta_is_HP"] * 100); lp.append(info["eta_is_LP"] * 100)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    a1.plot(lf * 100, eta_pb, color=C_PB, lw=2.5)
    a1.axhline(eta_PB_design * 100, color="k", ls="--", alpha=0.5, label=f"design {eta_PB_design * 100:.0f} %")
    a1.axvspan(0, 25, color=C_GREY, alpha=0.25, label="below min. load (off)")
    a1.set_xlim(0, 102); a1.set_xlabel("Power-block load fraction (%)"); a1.set_ylabel("η_PB (%)")
    a1.set_title("Power-block efficiency at part load", weight="bold"); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(lf * 100, boiler, label="boiler", color=C_SUN, lw=2)
    a2.plot(lf * 100, hp, label="HP turbine (isentropic)", color=C_HTF, lw=2)
    a2.plot(lf * 100, lp, label="LP turbine (isentropic)", color=C_PB, lw=2)
    a2.set_xlabel("Power-block load fraction (%)"); a2.set_ylabel("Component efficiency (%)")
    a2.set_title("Component efficiencies", weight="bold"); a2.legend(); a2.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, "part_load_curve.png", weather_dependent=False)


def fig_grid_heatmaps():
    """Mappe SM × TES di NPV, LCOE e AEP con l'ottimo evidenziato."""
    panels = [("NPV_M$", "NPV (M$)", "RdYlGn", "max"), ("LCOE_$/MWh", "LCOE ($/MWh)", "RdYlGn_r", "min"),
              ("AEP_GWh", "AEP (GWh/yr)", "YlOrRd", None)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (col, label, cmap, best) in zip(axes, panels):
        pv = df_grid_export.pivot(index="TES_h", columns="SM", values=col)
        im = ax.imshow(pv.values, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(pv.columns)), [f"{c:.1f}" for c in pv.columns])
        ax.set_yticks(range(len(pv.index)), [f"{i:.0f}" for i in pv.index])
        ax.set_xlabel("Solar Multiple"); ax.set_ylabel("TES (h)"); ax.set_title(label, weight="bold")
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                v = pv.values[i, j]
                r, g, b, _ = im.cmap(im.norm(v))
                dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5   # testo bianco sulle celle scure
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if dark else "black")
        # configurazione scelta dall'ottimizzazione a due stadi (riquadro pieno)
        i_sel = list(pv.index).index(TES_opt)
        j_sel = int(np.argmin(np.abs(np.array(pv.columns, dtype=float) - SM_opt)))
        ax.add_patch(plt.Rectangle((j_sel - 0.5, i_sel - 0.5), 1, 1, fill=False, ec="k", lw=2.8))
        # valore migliore nell'intera griglia (riquadro tratteggiato), se diverso
        if best:
            i, j = np.unravel_index(np.nanargmax(pv.values) if best == "max" else np.nanargmin(pv.values),
                                    pv.shape)
            if (i, j) != (i_sel, j_sel):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=2.2, ls="--"))
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle("SM × TES design space — solid box: design selected by the two-stage optimisation · "
                 "dashed box: best value in the full grid", weight="bold")
    fig.tight_layout()
    save_fig(fig, "SM_TES_heatmaps.png")


def fig_monthly():
    """Energia solare sul campo, elettricità netta e capacity factor per mese (configurazione ottima)."""
    months = pd.date_range("2025-01-01", periods=8760, freq="h").month
    df_m = pd.DataFrame({"sun": optimal["Q_solar"], "el": optimal["P_out"], "m": months}).groupby("m").sum() / 1000
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    cf = df_m["el"] * 1000 / (optimal["P_net"] * days * 24) * 100
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(12, 4.3))
    x = np.arange(12)
    ax.bar(x - 0.2, df_m["sun"] / 10, 0.4, color=C_SUN, label="Solar energy on field ÷ 10 (GWh_th)")
    ax.bar(x + 0.2, df_m["el"], 0.4, color=C_PB, label="Net electricity (GWh_e)")
    ax.set_xticks(x, names); ax.set_ylabel("GWh per month"); ax.grid(axis="y", alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(x, cf, "o-", color=C_HTF, lw=2, label="Capacity factor")
    ax2.set_ylabel("Capacity factor (%)", color=C_HTF); ax2.set_ylim(0, 100)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5,
              frameon=False)
    ax.set_title(f"Monthly production – optimal plant (SM {SM_opt:.1f}, TES {TES_opt:.0f} h)", weight="bold")
    fig.tight_layout()
    save_fig(fig, "monthly_production.png")


def fig_carpet():
    """Carpet plot: potenza netta e stato di carica del TES per ogni ora dell'anno."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True)
    for ax, key, label, cmap in [(axes[0], "P_out", "Net power (MW_e)", "viridis"),
                                 (axes[1], "TES_SOC", "TES state of charge (%)", "magma")]:
        Z = optimal[key].reshape(365, 24).T
        im = ax.imshow(Z, aspect="auto", origin="lower", cmap=cmap, extent=[1, 365, 0, 24])
        ax.set_ylabel("Hour of day"); ax.set_yticks([0, 6, 12, 18, 24])
        fig.colorbar(im, ax=ax, pad=0.01, label=label)
    axes[0].set_title("Hourly operation over the year (optimal configuration)", weight="bold")
    starts = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]) + 1
    axes[1].set_xticks(starts, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    fig.tight_layout()
    save_fig(fig, "carpet_operation.png")


def fig_annual_losses():
    """Cascata delle perdite annuali: dal sole sul campo all'elettricità netta."""
    o = optimal
    E_inc = np.sum(Q_inc_h) / 1000
    steps = [("Optical\n(field)", o["E_sun_GWh"] - E_inc),
             ("Receiver\nreflection", E_inc - o["E_abs_GWh"]),
             ("Receiver\nthermal", o["E_abs_GWh"] - o["E_HTF_gross_GWh"]),
             ("Piping", o["E_HTF_gross_GWh"] - o["E_HTF_net_GWh"]),
             ("Defocus &\nunused heat", o["E_HTF_net_GWh"] - o["E_to_PB_GWh"]),
             ("Power-block\nconversion", o["E_to_PB_GWh"] - o["E_el_gross_GWh"]),
             ("Parasitics", o["E_el_gross_GWh"] - o["E_el_net_GWh"])]
    level = o["E_sun_GWh"]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.bar(0, level, color=C_SUN, edgecolor="k")
    ax.text(0, level * 1.01, f"{level:,.0f}", ha="center", weight="bold")
    for i, (name, loss) in enumerate(steps, start=1):
        ax.bar(i, loss, bottom=level - loss, color=C_HTF, edgecolor="k", alpha=0.85)
        ax.text(i, level * 1.01, f"−{loss:,.0f}\n({loss / o['E_sun_GWh'] * 100:.1f} %)", ha="center", fontsize=8)
        level -= loss
    ax.bar(len(steps) + 1, level, color=C_PB, edgecolor="k")
    ax.text(len(steps) + 1, level + o["E_sun_GWh"] * 0.01, f"{level:,.0f}\n(η_ste {o['eta_ste_%']:.1f} %)",
            ha="center", weight="bold", fontsize=9)
    ax.set_xticks(range(len(steps) + 2), ["Sun on\nfield"] + [n for n, _ in steps] + ["Net\nelectricity"])
    ax.set_ylabel("GWh/yr"); ax.set_ylim(0, o["E_sun_GWh"] * 1.12); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Annual energy losses – optimal configuration", weight="bold")
    fig.tight_layout()
    save_fig(fig, "annual_losses.png")


for _f in (fig_plant_schematic, fig_optical_losses, fig_part_load, fig_grid_heatmaps,
           fig_monthly, fig_carpet, fig_annual_losses):
    _f()


print("\n" + "=" * 80)
print("FILE ESPORTATI:")
print(f"  Tabelle in {RES_DIR}:")
print("    stage1_SM_optimization.csv, stage2_TES_SM_grid_optimization.csv, stage2_TES_optimization.csv")
print(f"    {pivot_msg}, optimal_configuration_summary.csv, Energetic_Balances_Periods.csv")
print(f"  Figure in {FIG_DIR}:")
print("    optimization_results.png, profile_*.png, *_3D_Surface.png, plant_schematic.png,")
print("    optical_losses_design.png, part_load_curve.png, SM_TES_heatmaps.png,")
print("    monthly_production.png, carpet_operation.png, annual_losses.png")
if SYNTHETIC_WEATHER:
    print("\n  ATTENZIONE: dati meteo SINTETICI - i risultati non rappresentano Yazd.")
print("=" * 80)
