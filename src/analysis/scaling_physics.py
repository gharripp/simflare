"""0D heating / confinement physics for the reactor scaling study.

These are pure functions (no I/O, no simsopt) used by the scaling workflow to turn a
geometric/field operating point ``(R, a, B)`` into a plasma operating point
``(n_e, T, beta)``. The chain mirrors the Helios 0D scoping step:

    B  --> n_e = frac * n_cutoff(B)         ECRH O-mode cutoff, n ~ B^2
    n_e, geometry, B, P --> tau_E (ISS04)   confinement-time scaling, H multiplier
    P, tau_E, n_e, V    --> T               power balance W = 3 n k T V
    n_e, T, B           --> beta            2 mu0 <p> / B^2

The temperature is the most uncertain output ("to be tested by experiment"); it is
derived from an assumed/heating power and a confinement scaling, not measured.

References
----------
ISS04: H. Yamada et al., Nucl. Fusion 45 (2005) 1684 (the ISS04 international
stellarator confinement scaling).
Sudo density limit: S. Sudo et al., Nucl. Fusion 30 (1990) 11.
"""

from __future__ import annotations

import numpy as np

# Physical constants (SI)
EPS0 = 8.8541878128e-12      # F/m
ME = 9.1093837015e-31        # kg
QE = 1.602176634e-19         # C
MU0 = 4.0e-7 * np.pi         # H/m
KB_EV = QE                   # J per eV (k_B * T with T in eV -> energy in J)

# Electron cyclotron frequency prefactor: f_ce = FCE_PER_T * B  [Hz], B in Tesla.
FCE_PER_T = QE / (2.0 * np.pi * ME)   # ~ 2.799e10 Hz/T (28 GHz/T)


def ecrh_cutoff_density(B: float, harmonic: int = 1) -> float:
    """O-mode plasma-frequency cutoff density [m^-3] for ECRH at ``harmonic * f_ce``.

    O-mode is cut off where the plasma frequency equals the wave frequency,
    f_pe = f_wave. With f_wave = harmonic * f_ce(B) and
    f_pe = (1/2pi) sqrt(n e^2 / (eps0 m_e)),

        n_cutoff = (2 pi f_wave)^2 eps0 m_e / e^2
                 = omega^2 eps0 m_e / e^2 .

    Since f_ce ~ B, the cutoff density scales as n_cutoff ~ (harmonic * B)^2.
    """
    f_wave = harmonic * FCE_PER_T * B
    omega = 2.0 * np.pi * f_wave
    return omega**2 * EPS0 * ME / QE**2


def operating_density(B: float, frac: float = 0.6, harmonic: int = 1) -> float:
    """Operating electron density [m^-3] as a fraction of the ECRH cutoff.

    Rule of thumb used in this study: run at ``frac`` (default 0.6) of the O-mode
    cutoff density. Scales as B^2.
    """
    return frac * ecrh_cutoff_density(B, harmonic=harmonic)


def plasma_volume(R: float, a: float) -> float:
    """Torus plasma volume [m^3] for major radius R and minor radius a.

    V = 2 pi^2 R a^2 (circular cross-section approximation).
    """
    return 2.0 * np.pi**2 * R * a**2


def iss04_tau_E(
    P_MW: float,
    n_e: float,
    B: float,
    a: float,
    R: float,
    iota: float,
    H: float = 1.0,
) -> float:
    """ISS04 energy confinement time [s] with enhancement factor ``H``.

    tau_E^ISS04 = 0.134 * a^2.28 * R^0.64 * P^-0.61 * nbar_e19^0.54
                  * B^0.84 * iota_2/3^0.41

    with a, R in m, P in MW, line-averaged density nbar in 1e19 m^-3, B in T, and
    iota the rotational transform at the 2/3 radius. Returns ``H * tau_E^ISS04``.
    """
    nbar_e19 = n_e / 1.0e19
    tau = (
        0.134
        * a**2.28
        * R**0.64
        * P_MW**-0.61
        * nbar_e19**0.54
        * B**0.84
        * iota**0.41
    )
    return H * tau


def temperature_from_power_balance(
    P_MW: float,
    n_e: float,
    tau_E: float,
    V: float,
    z_eff_dilution: float = 1.0,
) -> float:
    """Volume-averaged temperature [eV] from a 0D power balance.

    Assumes equal electron and ion temperatures and densities so the stored energy
    is W = 3 n_e k T V (electrons + ions), and steady state W = P tau_E. Thus

        T[eV] = P tau_E / (3 n_e V e) .

    ``z_eff_dilution`` (<=1) optionally reduces the effective heated density.
    """
    P_W = P_MW * 1.0e6
    n_eff = n_e * z_eff_dilution
    return P_W * tau_E / (3.0 * n_eff * V * QE)


def beta_from_nT(n_e: float, T_eV: float, B: float) -> float:
    """Volume-averaged beta = 2 mu0 <p> / B^2.

    Pressure p = n_e k T_e + n_i k T_i = 2 n_e k T (T_e=T_i, n_i=n_e).
    """
    p = 2.0 * n_e * T_eV * KB_EV
    return 2.0 * MU0 * p / B**2


def sudo_density_limit(P_MW: float, B: float, a: float, R: float) -> float:
    """Sudo line-averaged density limit [m^-3].

    n_sudo = 0.25 * sqrt(P[MW] * B[T] / (a^2 R))  in 1e20 m^-3 units, i.e.

        nbar_e20 = 0.25 * sqrt(P B / (a^2 R)) .
    """
    nbar_e20 = 0.25 * np.sqrt(P_MW * B / (a**2 * R))
    return nbar_e20 * 1.0e20


def operating_point(
    R: float,
    a: float,
    B: float,
    P_MW: float,
    iota: float = 0.46,
    H: float = 1.0,
    density_frac: float = 0.6,
    harmonic: int = 1,
) -> dict:
    """Full 0D operating point for a scaling grid node.

    Returns a dict with n_e, T_eV, tau_E, beta, V, and density limit margins.
    """
    n_e = operating_density(B, frac=density_frac, harmonic=harmonic)
    V = plasma_volume(R, a)
    tau_E = iss04_tau_E(P_MW, n_e, B, a, R, iota, H=H)
    T_eV = temperature_from_power_balance(P_MW, n_e, tau_E, V)
    beta = beta_from_nT(n_e, T_eV, B)
    n_sudo = sudo_density_limit(P_MW, B, a, R)
    return {
        "R": R,
        "a": a,
        "B": B,
        "P_MW": P_MW,
        "iota": iota,
        "H": H,
        "n_e": n_e,
        "n_cutoff": ecrh_cutoff_density(B, harmonic=harmonic),
        "V": V,
        "tau_E": tau_E,
        "T_eV": T_eV,
        "T_keV": T_eV / 1.0e3,
        "beta": beta,
        "beta_percent": beta * 100.0,
        "n_sudo": n_sudo,
        "sudo_frac": n_e / n_sudo,
    }
