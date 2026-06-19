"""Unit tests for the 0D scaling-physics module (no simsopt/cluster needed).

Run from the repo root with the env active. Works with or without pytest:
    python -m pytest workflows/scaling/tests/test_scaling_physics.py   # if pytest installed
    python workflows/scaling/tests/test_scaling_physics.py             # plain runner
"""

from __future__ import annotations

import numpy as np

try:
    import pytest
except ModuleNotFoundError:  # minimal shim so the file runs without pytest installed
    class _Approx:
        def __init__(self, expected, rel=1e-6, abs=0.0):
            self.expected, self.rel, self.abs = expected, rel, abs

        def __eq__(self, actual):
            tol = max(self.abs, self.rel * abs(self.expected))
            return abs(actual - self.expected) <= tol

    class _Pytest:
        @staticmethod
        def approx(expected, rel=1e-6, abs=0.0):
            return _Approx(expected, rel=rel, abs=abs)

    pytest = _Pytest()  # type: ignore

from analysis.scaling_physics import (
    FCE_PER_T,
    beta_from_nT,
    ecrh_cutoff_density,
    iss04_tau_E,
    operating_density,
    operating_point,
    plasma_volume,
    sudo_density_limit,
    temperature_from_power_balance,
)


def test_fce_prefactor_is_28ghz_per_tesla():
    # f_ce = 28 GHz/T is the textbook number.
    assert FCE_PER_T == pytest.approx(27.99e9, rel=1e-3)


def test_cutoff_density_scales_as_B_squared():
    n1 = ecrh_cutoff_density(1.0)
    n2 = ecrh_cutoff_density(2.0)
    assert n2 / n1 == pytest.approx(4.0, rel=1e-12)


def test_cutoff_density_value_at_known_frequency():
    # At B=1 T fundamental, f=28 GHz, the O-mode cutoff density is ~9.7e18 m^-3.
    n = ecrh_cutoff_density(1.0)
    assert n == pytest.approx(9.7e18, rel=0.05)


def test_operating_density_is_fraction_of_cutoff():
    B = 2.5
    assert operating_density(B, frac=0.6) == pytest.approx(0.6 * ecrh_cutoff_density(B))


def test_harmonic_scaling():
    # Second-harmonic heating shifts the resonant frequency up by 2x -> cutoff up 4x.
    assert ecrh_cutoff_density(1.0, harmonic=2) == pytest.approx(
        4.0 * ecrh_cutoff_density(1.0, harmonic=1)
    )


def test_plasma_volume_torus_formula():
    R, a = 8.0, 1.8
    assert plasma_volume(R, a) == pytest.approx(2 * np.pi**2 * R * a**2)
    # Helios: R=8, a=1.8 -> V ~ 511 m^3 (paper quotes ~500 m^3).
    assert plasma_volume(8.0, 1.8) == pytest.approx(500.0, rel=0.05)


def test_beta_roundtrips_to_pressure():
    n_e, T_eV, B = 1.0e20, 1.0e4, 2.0
    beta = beta_from_nT(n_e, T_eV, B)
    # Invert: <p> = beta B^2 / (2 mu0); recovered p should equal 2 n_e k T.
    mu0 = 4e-7 * np.pi
    p_recovered = beta * B**2 / (2 * mu0)
    p_expected = 2 * n_e * T_eV * 1.602176634e-19
    assert p_recovered == pytest.approx(p_expected, rel=1e-12)


def test_iss04_monotonic_in_field_and_density():
    base = dict(P_MW=10.0, n_e=1e20, B=2.5, a=0.5, R=1.65, iota=0.46)
    t0 = iss04_tau_E(**base)
    t_hiB = iss04_tau_E(**{**base, "B": 5.0})
    t_hiN = iss04_tau_E(**{**base, "n_e": 2e20})
    assert t_hiB > t0  # tau ~ B^0.84
    assert t_hiN > t0  # tau ~ n^0.54


def test_iss04_H_factor_is_linear_multiplier():
    base = dict(P_MW=10.0, n_e=1e20, B=2.5, a=0.5, R=1.65, iota=0.46)
    assert iss04_tau_E(**base, H=1.4) == pytest.approx(1.4 * iss04_tau_E(**base, H=1.0))


def test_temperature_power_balance_inverts_stored_energy():
    # W = 3 n k T V should equal P * tau_E.
    P_MW, n_e, tau_E, V = 10.0, 1e20, 0.5, 30.0
    T_eV = temperature_from_power_balance(P_MW, n_e, tau_E, V)
    W = 3 * n_e * T_eV * 1.602176634e-19 * V
    assert W == pytest.approx(P_MW * 1e6 * tau_E, rel=1e-12)


def test_sudo_limit_positive_and_scales():
    n1 = sudo_density_limit(P_MW=10.0, B=2.5, a=0.5, R=1.65)
    n2 = sudo_density_limit(P_MW=40.0, B=2.5, a=0.5, R=1.65)
    assert n1 > 0
    assert n2 / n1 == pytest.approx(2.0, rel=1e-12)  # ~ sqrt(P), 4x P -> 2x


def test_operating_point_keys_and_consistency():
    op = operating_point(R=8.0, a=1.8, B=6.0, P_MW=10.0, iota=0.46, H=1.4)
    for k in ("n_e", "T_keV", "beta_percent", "tau_E", "sudo_frac"):
        assert k in op
    # Re-derive beta from the reported n_e, T and check self-consistency.
    assert op["beta"] == pytest.approx(
        beta_from_nT(op["n_e"], op["T_eV"], 6.0), rel=1e-12
    )
    assert op["beta_percent"] > 0


if __name__ == "__main__":
    import sys
    import traceback

    fns = {k: v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)}
    failures = 0
    for name, fn in fns.items():
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(fns) - failures}/{len(fns)} passed")
    sys.exit(1 if failures else 0)
