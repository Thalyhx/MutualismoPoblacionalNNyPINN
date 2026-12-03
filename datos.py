import numpy as np
from scipy.integrate import solve_ivp


def parametros_mutualismo():
    """parametros, condición inicial y T"""
    params = {
        "r1": 0.8,
        "r2": 0.6,
        "K1": 100.0,
        "K2": 80.0,
        "alpha": 0.015,
        "beta": 0.012,
        "h1": 0.01,
        "h2": 0.01,
    }
    x0 = np.array([15.0, 10.0], dtype=np.float64)
    T = 20.0
    return params, x0, T


def edo_mutualismo(t, z, p):
    """Sistema"""
    x, y = z
    dx = p["r1"] * x * (1.0 - x / p["K1"]) + (p["alpha"] * x * y) / (1.0 + p["h1"] * y)
    dy = p["r2"] * y * (1.0 - y / p["K2"]) + (p["beta"] * x * y) / (1.0 + p["h2"] * x)
    return [dx, dy]


def generar_datos(n_obs=20, semilla=42, l_eval=1000):
    """Genera solucion, datos ruidosos y mallas"""
    params, x0, T = parametros_mutualismo()
    rng = np.random.default_rng(semilla)

    # Malla  [0, T] 
    t_eval = np.linspace(0.0, T, l_eval)
    sol = solve_ivp(
        fun=lambda t, z: edo_mutualismo(t, z, params),
        t_span=(0.0, T),
        y0=x0,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-11,
    )
    x_ref = sol.y.T  

    # Amplitud 
    amplitudes = np.max(x_ref, axis=0) - np.min(x_ref, axis=0)
    amplitudes = np.where(amplitudes == 0.0, 1.0, amplitudes)

    # N en [0, T/2] con ruido
    t_obs = np.linspace(0.0, T / 2.0, n_obs)
    sol_obs = solve_ivp(
        fun=lambda t, z: edo_mutualismo(t, z, params),
        t_span=(0.0, T),
        y0=x0,
        method="RK45",
        t_eval=t_obs,
        rtol=1e-8,
        atol=1e-11,
    )
    x_clean_obs = sol_obs.y.T
    ruido = rng.normal(loc=0.0, scale=0.02 * amplitudes, size=x_clean_obs.shape)
    x_obs = x_clean_obs + ruido

    return {
        "params": params,
        "x0": x0,
        "T": T,
        "t_eval": t_eval,
        "x_ref": x_ref,
        "amplitudes": amplitudes,
        "t_obs": t_obs,
        "x_obs": x_obs,
    }