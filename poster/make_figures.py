"""
make_figures.py  --  figures and numbers for the climate-physics poster
=======================================================================
Uses the same code (src/greenhouse_spectra) and data as notebooks/01_blackbody.ipynb,
so every number on the poster matches the notebook.

Run from the repo root (or anywhere) with the project environment:
    python poster/make_figures.py
Writes to poster/figures/:
    fig1_energy_balance.png   Deliverable 1: 4-panel Sun/Earth spectra with E490 data
    fig2_co2_spectrum.png     Deliverable 2: stick spectrum + Lorentzian cross-section and fit
    fig3_outgoing.png         Deliverable 3: outgoing spectrum with CO2 (the notch)
    fig4_warming.png          Deliverable 3: surface temperature against CO2 concentration
    results.tex               every number quoted on the poster, as LaTeX macros
Upload the figures folder to Overleaf and recompile poster.tex.

The poster is A2: each figure is drawn at about twice its printed width, so the font sizes
below (16-21 pt) print at roughly 8-10 pt.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.constants import c
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

from greenhouse_spectra.constants import (T_SUN, ALBEDO, ALBEDO_ERR, X_CO2, X_CO2_PRE)
from greenhouse_spectra.planck import planck_nu
from greenhouse_spectra.energy_balance import (solar_irradiance_nu, earth_emission_nu,
                                               integrate, absorbed_flux, balance_temperature)
from greenhouse_spectra.co2 import (load_hitran, lorentzian_cross_section,
                                    fit_effective_cross_section, effective_cross_section)
from greenhouse_spectra.atmosphere import (outgoing_flux, outgoing_radiance,
                                           tropopause_temperature, column_density, wn_to_hz)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# Poster palette: navy (main data), red (CO2 / fits), sky blue (Earth), grey
PURPLE, ORANGE, BLUE, GREY = "#1F3C88", "#C62828", "#2E8BD0", "#555555"
plt.rcParams.update({
    "font.size": 19, "axes.labelsize": 21, "legend.fontsize": 16,
    "xtick.labelsize": 18, "ytick.labelsize": 18, "axes.linewidth": 1.3,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": True, "savefig.dpi": 300,
    "font.family": "sans-serif", "mathtext.fontset": "dejavusans",
})
CM_TO_THZ = c * 100 / 1e12          # 1 cm^-1 = 0.0299792 THz
F_MIN, F_MAX = 18.0, 22.0           # THz, range of the CO2 plots (as booklet Fig. 15.1)


def wavenumber_axis(ax, label=True):
    t = ax.secondary_xaxis("top", functions=(lambda x: x / CM_TO_THZ, lambda x: x * CM_TO_THZ))
    if label:
        t.set_xlabel("Wavenumber $\\tilde{\\nu}$ (cm$^{-1}$)", labelpad=8)
    return t


# ----------------------------------------------------------------------------
# Deliverable 1: energy balance without an atmosphere
# ----------------------------------------------------------------------------
lam = np.logspace(-7, -3, 20000)                     # m
nu = c / lam                                          # Hz
S0 = integrate(solar_irradiance_nu(nu), nu)
outgoing = lambda T: integrate(earth_emission_nu(nu, T), nu)
T_E = balance_temperature(S0, ALBEDO, outgoing)
T_E_err = 0.5 * (balance_temperature(S0, ALBEDO - ALBEDO_ERR, outgoing)
                 - balance_temperature(S0, ALBEDO + ALBEDO_ERR, outgoing))
F_abs = absorbed_flux(S0, ALBEDO)

e490 = pd.read_excel(os.path.join(DATA, "e490_00a_amo.xls")).iloc[:, :2].dropna()
lam_um, irr_um = e490.iloc[:, 0].to_numpy(float), e490.iloc[:, 1].to_numpy(float)
S0_e490 = integrate(irr_um, lam_um)

print(f"Planck solar constant {S0:.1f}, E490 {S0_e490:.1f}, absorbed {F_abs:.1f} W/m^2")
print(f"No atmosphere: T_E = {T_E:.2f} +/- {T_E_err:.2f} K")

# 4-panel figure.  Sun = irradiance arriving at the Earth, Earth = pi*B per m^2 of surface.
thz, um = nu / 1e12, lam * 1e6
sun_nu, earth_nu = solar_irradiance_nu(nu) * 1e12, earth_emission_nu(nu, T_E) * 1e12   # per THz
sun_lam, earth_lam = sun_nu / 1e12 * nu**2 / c * 1e-6, earth_nu / 1e12 * nu**2 / c * 1e-6  # per um
e_thz = c / (lam_um * 1e-6) / 1e12
e_nu = irr_um * lam_um**2 * 1e-6 / c * 1e12          # W m^-2 THz^-1

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))
for row in range(2):
    for col in range(2):
        ax = axes[row, col]
        x, ys, ye = (thz, sun_nu, earth_nu) if col == 0 else (um, sun_lam, earth_lam)
        ax.plot(x, ys, color=PURPLE, lw=3, label=f"Sun, Planck {T_SUN:.0f} K")
        ax.plot(e_thz if col == 0 else lam_um, e_nu if col == 0 else irr_um,
                color="k", lw=0.9, label="Sun, E490 data")
        ax.plot(x, ye, color=BLUE, lw=3, label=f"Earth, Planck {T_E:.1f} K")
        if row == 1:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.axvspan(*((18, 22) if col == 0 else (c / 22e12 * 1e6, c / 18e12 * 1e6)),
                       color=ORANGE, alpha=0.25, lw=0)
        ax.tick_params(labelsize=22)
axes[0, 0].set_xlim(0, 1500); axes[0, 0].set_ylim(bottom=0)
axes[0, 1].set_xlim(0, 30); axes[0, 1].set_ylim(bottom=0)
axes[1, 0].set_xlim(1, 3000); axes[1, 0].set_ylim(1e-4, 40)
axes[1, 1].set_xlim(0.1, 300); axes[1, 1].set_ylim(1e-2, 6e3)
axes[1, 0].text(20, 2e-4, "CO$_2$", color=ORANGE, ha="center", fontsize=21, fontweight="bold")
axes[1, 1].text(15, 2.5e-2, "CO$_2$", color=ORANGE, ha="center", fontsize=21, fontweight="bold")
for ax, txt in zip(axes.flat, ["linear", "linear", "log-log", "log-log"]):
    ax.text(0.97, 0.9, txt, transform=ax.transAxes, ha="right", color=GREY, fontsize=21)
for col, (xl, yl) in enumerate([("Frequency $\\nu$ (THz)", "$F_\\nu$ (W m$^{-2}$ THz$^{-1}$)"),
                                ("Wavelength $\\lambda$ ($\\mu$m)", "$F_\\lambda$ (W m$^{-2}$ $\\mu$m$^{-1}$)")]):
    for row in range(2):
        axes[row, col].set_xlabel(xl, fontsize=24)
        axes[row, col].set_ylabel(yl, fontsize=24)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=22,
           bbox_to_anchor=(0.5, 1.05), columnspacing=1.0, handlelength=1.5)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(os.path.join(OUT, "fig1_energy_balance.png"), bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# Deliverable 2: CO2 absorption spectrum
# ----------------------------------------------------------------------------
lines = load_hitran(os.path.join(DATA, "CO2Min.txt"))
nu_i, S_i, gam_i = (lines[k].to_numpy() for k in ["nu", "sw", "gamma_air"])
n_lines, nu_Q = len(nu_i), nu_i[np.argmax(S_i)]

CUTOFF = 25.0                       # cm^-1, line-wing cutoff (as in the notebook)
wn = np.arange(nu_i.min() - CUTOFF, nu_i.max() + CUTOFF, 0.01)
sigma = lorentzian_cross_section(wn, nu_i, S_i, gam_i, cutoff=CUTOFF)
fit = fit_effective_cross_section(wn, sigma, fit_range=(600, 735), bin_width=5)
sig0, r, nu0 = fit["sigma0"], fit["r"], fit["nu0"]
print(f"{n_lines} lines {nu_i.min():.0f}-{nu_i.max():.0f} cm^-1; strongest at {nu_Q:.2f}")
print(f"Fit: sigma0 = {sig0:.3e} +/- {fit['sigma0_err']:.1e}, r = {r:.4f} +/- {fit['r_err']:.4f}, "
      f"nu0 = {nu0:.1f} +/- {fit['nu0_err']:.1f}, scatter factor {10**fit['rms_dex']:.1f}")

# Two stacked panels sharing the frequency axis: stick spectrum on top, cross-section below
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.8, 9.4), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.06})
show = (nu_i * CM_TO_THZ >= F_MIN) & (nu_i * CM_TO_THZ <= F_MAX)
floor = S_i[show].max() * 1e-5
a1.vlines(nu_i[show] * CM_TO_THZ, floor, S_i[show], color=PURPLE, lw=0.8)
a1.set_yscale("log")
a1.set_ylim(floor, S_i[show].max() * 12)
a1.set_ylabel("Line strength $S_i$\n(cm$^{-1}$ / molecule cm$^{-2}$)", fontsize=22)
ytxt = S_i[show].max() * 3.0
for x, lab in [(nu_Q - 22, "P branch\n$\\Delta J=-1$"), (nu_Q, "Q"), (nu_Q + 22, "R branch\n$\\Delta J=+1$")]:
    a1.text(x * CM_TO_THZ, ytxt, lab, ha="center", va="center", color=ORANGE,
            fontsize=21, fontweight="bold")
a1.text(0.015, 0.9, "(a)", transform=a1.transAxes, fontsize=22)
for f_hot in (18.53, 21.62):                    # Q branches of the weaker hot bands
    a1.text(f_hot, S_i[show].max() * 0.03, "hot\nband", ha="center", va="bottom", color=GREY,
            fontsize=18, linespacing=0.9)
wavenumber_axis(a1).tick_params(labelsize=22)
a1.tick_params(labelsize=22)

inside = (wn * CM_TO_THZ >= F_MIN) & (wn * CM_TO_THZ <= F_MAX)
a2.plot(wn * CM_TO_THZ, sigma, color=PURPLE, lw=0.7, alpha=0.85, label="Sum of Lorentzians, 1 atm")
a2.plot(fit["centres"] * CM_TO_THZ, fit["means"], "o", color="k", ms=7, label="5 cm$^{-1}$ average")
a2.plot(wn * CM_TO_THZ, effective_cross_section(wn, sig0, 1 / r, nu0), color=ORANGE, lw=3.5,
        label="Exponential fit, Eq. (5)")
a2.set_yscale("log")
a2.set_xlim(F_MIN, F_MAX)
a2.set_ylim(sigma[inside].min() * 0.5, sigma[inside].max() * 400)
a2.set_xlabel("Frequency (THz)", fontsize=24)
a2.set_ylabel("Cross-section $\\sigma$ (cm$^2$)", fontsize=22)
a2.tick_params(labelsize=22)
a2.legend(loc="upper left", frameon=False, fontsize=19, borderaxespad=0.3, handlelength=1.4, labelspacing=0.3)
a2.text(0.985, 0.9, "(b)", transform=a2.transAxes, fontsize=22, ha="right")
fig.savefig(os.path.join(OUT, "fig2_co2_spectrum.png"), bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------
# Deliverable 3: energy balance with CO2 (single-slab isothermal troposphere)
# ----------------------------------------------------------------------------
wn_wide = np.arange(1, 3000, 0.05)
sig_eff = effective_cross_section(wn_wide, sig0, 1 / r, nu0)


def solve_Ts(grid, sig, x, albedo=ALBEDO):
    return balance_temperature(S0, albedo, lambda T: outgoing_flux(T, grid, sig, x), bracket=(200, 350))


Ts = {}
for x in (X_CO2_PRE, X_CO2, 2 * X_CO2):
    Ts[x] = (solve_Ts(wn_wide, sig_eff, x), solve_Ts(wn, sigma, x))
Ts_eff, Ts_full = Ts[X_CO2]
Ts_err = 0.5 * (solve_Ts(wn_wide, sig_eff, X_CO2, ALBEDO - ALBEDO_ERR)
                - solve_Ts(wn_wide, sig_eff, X_CO2, ALBEDO + ALBEDO_ERR))
# Does increasing nu_max in the HITRAN file matter? Full HITRAN T_s at 420 ppm with the
# line list cut off at each nu_max (nu_min fixed at the lower end of the download)
NU_MAX_TEST = (700, 750, 800, 850)
Ts_numax = {}
for nm in NU_MAX_TEST:
    keep = nu_i <= nm
    sig_nm = lorentzian_cross_section(wn, nu_i[keep], S_i[keep], gam_i[keep], cutoff=CUTOFF)
    Ts_numax[nm] = solve_Ts(wn, sig_nm, X_CO2)
print("nu_max test:", {k: round(v, 2) for k, v in Ts_numax.items()})
T_trop = tropopause_temperature(Ts_eff)
# Uncertainty: albedo and choice of cross-section combined in quadrature
Ts_tot = np.hypot(Ts_err, Ts_eff - Ts_full)
# Sensitivity to the booklet's eta = 0.75: a warmer, more realistic tropopause
import greenhouse_spectra.atmosphere as _atm
ETA_LOW = 0.6
_eta0, _atm.ETA = _atm.ETA, ETA_LOW
Ts_eta_low = solve_Ts(wn_wide, sig_eff, X_CO2)
T_trop_eta_low = tropopause_temperature(Ts_eta_low)
_atm.ETA = _eta0
print(f"eta {ETA_LOW}: Ts = {Ts_eta_low:.2f} K, T_trop = {T_trop_eta_low:.1f} K; total err {Ts_tot:.2f} K")
OD_peak = column_density(X_CO2) * sig0
edge = np.log(OD_peak) / r                      # cm^-1 from the centre where OD = 1
dT_eff = Ts[2 * X_CO2][0] - Ts_eff
dT_full = Ts[2 * X_CO2][1] - Ts_full
per_wn = 100 * c
F2 = np.pi * outgoing_radiance(wn_wide, Ts_eff, sig_eff, 2 * X_CO2) * per_wn
F1 = np.pi * outgoing_radiance(wn_wide, Ts_eff, sig_eff, X_CO2) * per_wn
forcing = np.trapezoid(F1 - F2, wn_wide)
for x, (te, tf) in Ts.items():
    print(f"{x*1e6:.0f} ppm: Ts = {te:.2f} K (effective), {tf:.2f} K (full)")
print(f"T_trop {T_trop:.1f} K, peak OD {OD_peak:.0f}, notch edge +/-{edge:.0f} cm^-1, "
      f"forcing {forcing:.2f} W/m^2, Ts err {Ts_err:.2f} K")

# Outgoing spectrum at 420 ppm, in W m^-2 THz^-1 against frequency
sig_full_wide = np.interp(wn_wide, wn, sigma, left=0, right=0)
f_thz = wn_wide * CM_TO_THZ
to_thz = 1e12                                    # per Hz -> per THz
I_full = np.pi * outgoing_radiance(wn_wide, Ts_eff, sig_full_wide, X_CO2) * to_thz
I_eff = np.pi * outgoing_radiance(wn_wide, Ts_eff, sig_eff, X_CO2) * to_thz
bb = lambda T: np.pi * planck_nu(wn_to_hz(wn_wide), T) * to_thz

fig, ax = plt.subplots(figsize=(5.0, 2.95))
ax.plot(f_thz, bb(T_E), color=GREY, lw=1.5, label=f"No atmosphere")
ax.plot(f_thz, bb(Ts_eff), "k--", lw=1.8, label=f"$B(T_s)$, {Ts_eff:.0f} K")
ax.plot(f_thz, bb(T_trop), ":", color=BLUE, lw=2.5, label=f"$B(T_{{trop}})$, {T_trop:.0f} K")
ax.plot(f_thz, I_full, color=PURPLE, lw=0.6, label="Full HITRAN $\\sigma$")
ax.plot(f_thz, I_eff, color=ORANGE, lw=3, label="Exponential fit")
ax.set_xlim(0, 50)
ax.set_ylim(0, 13)
ax.yaxis.set_major_locator(MultipleLocator(5))
ax.set_xlabel("Frequency (THz)")
ax.set_ylabel("Flux (W m$^{-2}$ THz$^{-1}$)")
# no legend: printed this small on the A2 poster it would be unreadable; the caption names every line
wavenumber_axis(ax).xaxis.set_major_locator(MultipleLocator(500))
# Answers to the booklet questions drawn on the plot: where extra CO2 acts, and MODTRAN's spike
lo, hi = (nu0 - edge) * CM_TO_THZ, (nu0 + edge) * CM_TO_THZ
for x0, x1 in ((lo, lo - 4.5), (hi, hi + 4.5)):
    ax.annotate("", xy=(x1, 1.0), xytext=(x0 + (1.2 if x1 < x0 else -1.2), 1.0),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2, mutation_scale=16))
floor = float(np.interp(nu0 * CM_TO_THZ, f_thz, bb(T_trop)))
ax.annotate("MODTRAN spike:\nwarm stratosphere", xy=(nu0 * CM_TO_THZ, floor + 0.4),
            xytext=(49.5, 11.4), fontsize=14, color=GREY, va="center", ha="right",
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6, mutation_scale=14,
                            connectionstyle="arc3,rad=0.2"))
fig.savefig(os.path.join(OUT, "fig3_outgoing.png"), bbox_inches="tight")
plt.close(fig)

# Surface temperature against CO2 concentration (fit of Eq. 5), full HITRAN at three points
ppm = np.concatenate([[0.0], np.geomspace(1, 1000, 40)])
Ts_curve = np.array([solve_Ts(wn_wide, sig_eff, p * 1e-6) if p > 0 else T_E for p in ppm])
fig, ax = plt.subplots(figsize=(5.0, 3.3))
ax.plot(ppm, Ts_curve, color=PURPLE, lw=3, label="Exponential fit")
xs = np.array(sorted(Ts)) * 1e6
ax.plot(xs, [Ts[x][1] for x in sorted(Ts)], "s", color=GREY, ms=10, label="Full HITRAN $\\sigma$")
ax.plot(0, T_E, "o", color=BLUE, ms=13, zorder=5)
ax.text(25, T_E + 0.2, "No\natmosphere", color=BLUE, fontsize=14.5, fontweight="bold", va="bottom",
        linespacing=1.0)
ax.plot(X_CO2 * 1e6, Ts_eff, "o", color=ORANGE, ms=13, zorder=5)
ax.text(X_CO2 * 1e6, Ts_eff + 0.8, f"{X_CO2 * 1e6:.0f} ppm", color=ORANGE, fontsize=19,
        fontweight="bold", ha="center")
ax.annotate("", xy=(X_CO2 * 1e6, T_E), xytext=(X_CO2 * 1e6, Ts_eff - 0.3),
            arrowprops=dict(arrowstyle="<->", lw=2, color="k"))
ax.text(X_CO2 * 1e6 + 30, 0.5 * (T_E + Ts_eff), f"$\\Delta T$ = {Ts_eff - T_E:.1f} K", fontsize=19,
        fontweight="bold", va="center", ha="left")
ax.set_xlim(-20, 1000)
ax.set_ylim(T_E - 1, Ts_curve.max() + 2.5)
ax.set_xlabel("CO$_2$ concentration (ppm)")
ax.set_ylabel("$T_s$ (K)")
ax.yaxis.set_major_locator(MultipleLocator(5))
ax.yaxis.set_major_formatter(FormatStrFormatter("%d"))
# no legend: the caption explains the line and the squares
fig.savefig(os.path.join(OUT, "fig4_warming.png"), bbox_inches="tight")
plt.close(fig)


# ----------------------------------------------------------------------------
# Numbers for the poster
# ----------------------------------------------------------------------------
e = int(np.floor(np.log10(sig0)))
macros = {
    "ResTearth": f"{T_E:.1f}", "ResTerr": f"{T_E_err:.1f}",
    "ResSplanck": f"{S0:.0f}", "ResFabs": f"{F_abs:.0f}",
    "ResSEref": f"{S0_e490:.0f}", "ResSdiff": f"{100 * abs(S0 - S0_e490) / S0_e490:.1f}",
    "ResNlines": f"{n_lines}", "ResNuMin": f"{nu_i.min():.0f}", "ResNuMax": f"{nu_i.max():.0f}",
    "ResNuQ": f"{nu_Q:.1f}", "ResNuQTHz": f"{nu_Q * CM_TO_THZ:.1f}",
    "ResSigZero": f"({sig0 / 10**e:.2f}\\pm{fit['sigma0_err'] / 10**e:.2f})\\times10^{{{e}}}",
    "ResR": f"{r:.3f}\\pm{fit['r_err']:.3f}", "ResNuZero": f"{nu0:.1f}\\pm{fit['nu0_err']:.1f}",
    "ResEfold": f"{1 / r:.0f}", "ResFactor": f"{10**fit['rms_dex']:.1f}",
    "ResFitMin": "600", "ResFitMax": "735", "ResBin": "5", "ResCutoff": f"{CUTOFF:.0f}",
    "ResODpeak": f"{OD_peak:.0f}", "ResEdge": f"{edge:.0f}",
    "ResTs": f"{Ts_eff:.1f}", "ResTsErr": f"{Ts_err:.1f}", "ResTsFull": f"{Ts_full:.1f}",
    "ResTtrop": f"{T_trop:.0f}", "ResTsTot": f"{Ts_tot:.1f}",
    "ResEtaLow": f"{ETA_LOW}", "ResTsEtaLow": f"{Ts_eta_low:.1f}", "ResTtropEtaLow": f"{T_trop_eta_low:.0f}",
    "ResEtaShift": f"{Ts_eff - Ts_eta_low:.1f}",
    **{f"ResTsNuMax{tag}": f"{Ts_numax[nm]:.1f}" for tag, nm in zip("ABCD", NU_MAX_TEST)},
    "ResTsPreEff": f"{Ts[X_CO2_PRE][0]:.1f}", "ResTsPreFull": f"{Ts[X_CO2_PRE][1]:.1f}",
    "ResTsDblEff": f"{Ts[2 * X_CO2][0]:.1f}", "ResTsDblFull": f"{Ts[2 * X_CO2][1]:.1f}",
    "ResDTEff": f"{dT_eff:.1f}", "ResDTFull": f"{dT_full:.1f}",
    "ResDTpreEff": f"{Ts_eff - Ts[X_CO2_PRE][0]:.1f}",
    "ResWarm": f"{Ts_eff - T_E:.0f}", "ResTsDiff": f"{Ts_eff - Ts_full:.1f}", "ResWarmPrec": f"{Ts_eff - T_E:.1f}", "ResForcing": f"{forcing:.1f}",
}
with open(os.path.join(OUT, "results.tex"), "w") as fh:
    fh.write("% written by make_figures.py - do not edit by hand\n")
    for k, v in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"Done: figures and results.tex in {OUT}")
