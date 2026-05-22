# Canary sample02 (FAIL): slope returns a python list instead of numpy.ndarray.
# The physics is correct, but the spec says ndarray. Caught by
# test_slope__return_is_ndarray_of_shape_2.

import numpy as np
import scipy.integrate


def slope(t, xv, m, k):
    x, v = xv
    return [v, -k / m * x]  # wrong type: list, not ndarray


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
