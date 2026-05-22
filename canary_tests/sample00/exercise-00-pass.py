# Canary sample00: known-pass implementation of the 124p mass-spring spec.
# This is what we want a well-prompted LLM to produce.

import numpy as np
import scipy.integrate


def slope(t, xv, m, k):
    x, v = xv
    return np.array([v, -k / m * x])


def simulate(t_start, t_end, x0, v0, m, k, n):
    t_array = np.linspace(t_start, t_end, n)
    sol = scipy.integrate.solve_ivp(
        slope, (t_start, t_end), [x0, v0],
        args=(m, k),
        t_eval=t_array,
        rtol=1e-9, atol=1e-12,
    )
    return {
        't_array': t_array,
        'x_array': sol.y[0],
        'v_array': sol.y[1],
    }
