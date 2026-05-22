# begin tests/test_results.py
#
# Assignment 124p: simulate a 2nd-order undamped mass-spring oscillator.
# Prompt-only variant: student writes prompt.md, LLM generates exercise.py.
#
# Required functions:
#   slope(t, xv, m, k) -> numpy.ndarray of shape (2,)
#       returns [v, -k/m * x] given state xv = [x, v].
#   simulate(t_start, t_end, x0, v0, m, k, n) -> dict
#       returns {
#           't_array': numpy.ndarray of length n (linspace from t_start to t_end),
#           'x_array': numpy.ndarray of length n (position at each time),
#           'v_array': numpy.ndarray of length n (velocity at each time),
#       }
#
# Truth: x(t) = x0*cos(w0*t) + v0/w0 * sin(w0*t),  w0 = sqrt(k/m).

import math
import os
import pathlib
import random
import sys

import numpy as np
import pytest


random.seed()


@pytest.fixture(autouse=True)
def exercise_module(proj_folder: pathlib.Path):
    sys.path.insert(0, str(proj_folder))
    import exercise
    yield exercise
    sys.path.pop(0)


@pytest.fixture
def slope(exercise_module):
    return exercise_module.slope


@pytest.fixture
def simulate(exercise_module):
    return exercise_module.simulate


@pytest.fixture
def m_kg() -> float:
    return random.uniform(0.5, 5.0)


@pytest.fixture
def k_Npm() -> float:
    return random.uniform(10.0, 200.0)


@pytest.fixture
def w0_rps(m_kg: float, k_Npm: float) -> float:
    return math.sqrt(k_Npm / m_kg)


@pytest.fixture
def x0_m() -> float:
    return random.uniform(-1.0, 1.0)


@pytest.fixture
def v0_mps() -> float:
    return random.uniform(-2.0, 2.0)


@pytest.fixture
def t_start_sec() -> float:
    return 0.0


@pytest.fixture
def t_end_sec(w0_rps: float) -> float:
    # ~2 to 4 natural periods so we sample several oscillations
    period = 2.0 * math.pi / w0_rps
    return period * random.uniform(2.0, 4.0)


@pytest.fixture
def n_samples() -> int:
    return random.randint(80, 200)


def expected_x(t: np.ndarray, x0: float, v0: float, w0: float) -> np.ndarray:
    return x0 * np.cos(w0 * t) + (v0 / w0) * np.sin(w0 * t)


def expected_v(t: np.ndarray, x0: float, v0: float, w0: float) -> np.ndarray:
    return -x0 * w0 * np.sin(w0 * t) + v0 * np.cos(w0 * t)


# ---------------------------- slope() ----------------------------


def test_slope__return_is_ndarray_of_shape_2(slope, m_kg, k_Npm):
    """slope must return a numpy.ndarray of shape (2,)."""
    out = slope(0.0, np.array([0.1, 0.2]), m_kg, k_Npm)
    assert isinstance(out, np.ndarray), (
        f"slope must return numpy.ndarray, got {type(out).__name__}.\n"
        f"slope 의 반환 자료형은 numpy.ndarray 이어야 함. 받은 자료형: {type(out).__name__}"
    )
    assert out.shape == (2,), (
        f"slope must return shape (2,), got {out.shape}.\n"
        f"slope 의 반환 형상은 (2,) 이어야 함. 받은 형상: {out.shape}"
    )


def test_slope__components_match_state_space(slope, m_kg, k_Npm):
    """[dx/dt, dv/dt] must equal [v, -k/m * x]."""
    x = random.uniform(-1.0, 1.0)
    v = random.uniform(-2.0, 2.0)
    out = slope(0.0, np.array([x, v]), m_kg, k_Npm)
    expected = np.array([v, -k_Npm / m_kg * x])
    np.testing.assert_allclose(
        out, expected, rtol=1e-9,
        err_msg=(
            f"slope({0.0}, [{x}, {v}], m={m_kg}, k={k_Npm}) should equal "
            f"[{v}, {-k_Npm/m_kg * x}], got {out}.\n"
            f"slope 의 반환값은 [v, -k/m·x] = {expected} 이어야 하나 {out} 반환됨."
        ),
    )


def test_slope__independent_of_t(slope, m_kg, k_Npm):
    """The undamped oscillator is autonomous — slope must not depend on t."""
    xv = np.array([0.3, 0.7])
    out1 = slope(0.0, xv, m_kg, k_Npm)
    out2 = slope(123.456, xv, m_kg, k_Npm)
    np.testing.assert_allclose(out1, out2, rtol=1e-12, err_msg=(
        "Undamped slope must not depend on t. Got different values at t=0 and t=123.456.\n"
        "감쇠 없는 진동계의 기울기는 t 와 무관해야 합니다."
    ))


# ---------------------------- simulate() ----------------------------


def test_simulate__return_dict_shape(simulate, t_start_sec, t_end_sec,
                                     x0_m, v0_mps, m_kg, k_Npm, n_samples):
    """simulate must return a dict with t_array, x_array, v_array of length n."""
    sol = simulate(t_start_sec, t_end_sec, x0_m, v0_mps, m_kg, k_Npm, n_samples)
    assert isinstance(sol, dict), (
        f"simulate must return dict, got {type(sol).__name__}.\n"
        f"simulate 의 반환 자료형은 dict 이어야 함."
    )
    expected_keys = {'t_array', 'x_array', 'v_array'}
    assert set(sol.keys()) == expected_keys, (
        f"simulate dict keys must be exactly {expected_keys}, got {set(sol.keys())}.\n"
        f"반환 dict 의 키는 정확히 {expected_keys} 이어야 함. 받은 키: {set(sol.keys())}"
    )
    for key in expected_keys:
        v = sol[key]
        assert isinstance(v, np.ndarray), (
            f"sol[{key!r}] must be numpy.ndarray, got {type(v).__name__}.\n"
            f"sol[{key!r}] 는 numpy.ndarray 이어야 함."
        )
        assert v.shape == (n_samples,), (
            f"sol[{key!r}] must have shape ({n_samples},), got {v.shape}.\n"
            f"sol[{key!r}] 의 형상은 ({n_samples},) 이어야 함. 받은 형상: {v.shape}"
        )


def test_simulate__t_array_endpoints(simulate, t_start_sec, t_end_sec,
                                     x0_m, v0_mps, m_kg, k_Npm, n_samples):
    """t_array must start at t_start, end at t_end, and be evenly spaced."""
    sol = simulate(t_start_sec, t_end_sec, x0_m, v0_mps, m_kg, k_Npm, n_samples)
    t = sol['t_array']
    assert math.isclose(t[0], t_start_sec, rel_tol=1e-9, abs_tol=1e-12), (
        f"t_array[0] should be t_start={t_start_sec}, got {t[0]}.\n"
        f"t_array[0] 는 t_start = {t_start_sec} 이어야 함."
    )
    assert math.isclose(t[-1], t_end_sec, rel_tol=1e-9, abs_tol=1e-9), (
        f"t_array[-1] should be t_end={t_end_sec}, got {t[-1]}.\n"
        f"t_array[-1] 는 t_end = {t_end_sec} 이어야 함."
    )
    # Even spacing
    dt = np.diff(t)
    np.testing.assert_allclose(
        dt, dt[0], rtol=1e-9,
        err_msg="t_array spacing must be uniform.\nt_array 의 간격은 균일해야 함.",
    )


def test_simulate__x_matches_analytical(simulate, t_start_sec, t_end_sec,
                                        x0_m, v0_mps, m_kg, k_Npm, w0_rps,
                                        n_samples):
    """x_array must match x(t) = x0 cos(w0 t) + v0/w0 sin(w0 t)."""
    sol = simulate(t_start_sec, t_end_sec, x0_m, v0_mps, m_kg, k_Npm, n_samples)
    x_exact = expected_x(sol['t_array'], x0_m, v0_mps, w0_rps)
    amplitude = math.sqrt(x0_m ** 2 + (v0_mps / w0_rps) ** 2)
    np.testing.assert_allclose(
        sol['x_array'], x_exact,
        rtol=1e-3, atol=amplitude * 1e-3,
        err_msg=(
            "x_array does not match the analytical solution "
            "x(t) = x0 cos(w0 t) + v0/w0 sin(w0 t).\n"
            "x_array 가 해석해와 일치하지 않습니다."
        ),
    )


def test_simulate__v_matches_analytical(simulate, t_start_sec, t_end_sec,
                                        x0_m, v0_mps, m_kg, k_Npm, w0_rps,
                                        n_samples):
    """v_array must match dx/dt of the analytical solution."""
    sol = simulate(t_start_sec, t_end_sec, x0_m, v0_mps, m_kg, k_Npm, n_samples)
    v_exact = expected_v(sol['t_array'], x0_m, v0_mps, w0_rps)
    v_amp = math.sqrt(v0_mps ** 2 + (x0_m * w0_rps) ** 2)
    np.testing.assert_allclose(
        sol['v_array'], v_exact,
        rtol=1e-3, atol=v_amp * 1e-3,
        err_msg=(
            "v_array does not match the analytical velocity "
            "v(t) = -x0 w0 sin(w0 t) + v0 cos(w0 t).\n"
            "v_array 가 해석해 속도와 일치하지 않습니다."
        ),
    )


if __name__ == "__main__":
    pytest.main(['--verbose', __file__])

# end tests/test_results.py
