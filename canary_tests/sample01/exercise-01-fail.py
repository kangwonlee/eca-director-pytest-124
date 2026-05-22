# Canary sample01 (FAIL): slope has wrong sign — +k/m instead of -k/m.
# The "spring" pushes AWAY from equilibrium, giving exponential blow-up
# instead of oscillation. Caught by test_simulate__x_matches_analytical
# and test_slope__components_match_state_space.

import numpy as np
import scipy.integrate


def slope(t, xv, m, k):
    x, v = xv
    return np.array([v, +k / m * x])  # wrong sign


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
