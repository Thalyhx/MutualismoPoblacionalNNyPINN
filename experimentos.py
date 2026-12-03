import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datos import generar_datos
from redes import entrenar_modelo, predecir


def error_normalizado(x_pred, x_true, amplitudes, t_grid, t_inicio, t_fin, l_puntos=1000):
    """Calcula epsilon_k en [t_inicio, t_fin] usando una malla equiespaciada de L=1000 puntos."""
    malla = np.linspace(t_inicio, t_fin, l_puntos)
    pred_malla = np.column_stack([
        np.interp(malla, t_grid, x_pred[:, 0]),
        np.interp(malla, t_grid, x_pred[:, 1]),
    ])
    true_malla = np.column_stack([
        np.interp(malla, t_grid, x_true[:, 0]),
        np.interp(malla, t_grid, x_true[:, 1]),
    ])
    rmse = np.sqrt(np.mean((pred_malla - true_malla) ** 2, axis=0))
    return rmse / amplitudes


def evaluar_zonas(modelo, datos):
    """Devuelve epsilon_k en interpolacion [0, T/2] y extrapolacion (T/2, T]"""
    T = datos["T"]
    t_eval = datos["t_eval"]
    x_ref = datos["x_ref"]
    amp = datos["amplitudes"]
    x_pred = predecir(modelo, t_eval)

    eps_interp = error_normalizado(x_pred, x_ref, amp, t_eval, 0.0, T / 2.0)
    eps_extrap = error_normalizado(x_pred, x_ref, amp, t_eval, T / 2.0 + 1e-9, T)
    return eps_interp, eps_extrap, x_pred


def graficar_referencia(datos, carpeta_salida):
    """Genera las figuras """
    t = datos["t_eval"]
    x_ref = datos["x_ref"]
    T = datos["T"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(t, x_ref[:, 0], label="Población 1, $x(t)$", linewidth=2)
    axes[0].plot(t, x_ref[:, 1], label="Población 2, $y(t)$", linewidth=2, linestyle="--")
    axes[0].axvline(T / 2.0, color="gray", linestyle=":", label="$t = T/2$")
    axes[0].set_title("Solución de referencia en el tiempo")
    axes[0].set_xlabel("Tiempo $t$ [u.t.]")
    axes[0].set_ylabel("Tamaño poblacional [ind.]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Plano de fase
    axes[1].plot(x_ref[:, 0], x_ref[:, 1], color="tab:green", linewidth=2, label="Trayectoria")
    axes[1].scatter(x_ref[0, 0], x_ref[0, 1], color="black", zorder=5, label="Condición inicial $x_0$")
    axes[1].scatter(x_ref[-1, 0], x_ref[-1, 1], color="red", marker="X", s=70, zorder=5, label="Estado en $t=T$")
    axes[1].set_title("Plano de fase del sistema mutualista")
    axes[1].set_xlabel("Población 1, $x(t)$ [ind.]")
    axes[1].set_ylabel("Población 2, $y(t)$ [ind.]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(carpeta_salida / "fig1_referencia_fase.pdf", bbox_inches="tight")
    fig.savefig(carpeta_salida / "fig1_referencia_fase.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_predicciones_n20(datos, pred_nn, pred_pinn_global, pred_pinn_local, carpeta_salida):
    """Grafica predicciones con N=20 sobre la referencia y observaciones ruidosas."""
    t = datos["t_eval"]
    x_ref = datos["x_ref"]
    t_obs = datos["t_obs"]
    x_obs = datos["x_obs"]
    T = datos["T"]

    nombres_estados = ["Población 1, $x(t)$ [ind.]", "Población 2, $y(t)$ [ind.]"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)

    for k in range(2):
        ax = axes[k]
        ax.plot(t, x_ref[:, k], "k-", linewidth=2.2, label="Referencia (RK45)")
        ax.scatter(t_obs, x_obs[:, k], color="black", s=24, alpha=0.75, zorder=4, label="Datos con ruido ($N=20$)")
        ax.plot(t, pred_nn[:, k], "--", linewidth=1.8, label="NN")
        ax.plot(t, pred_pinn_local[:, k], "-.", linewidth=1.8, label="PINN col. $[0, T/2]$")
        ax.plot(t, pred_pinn_global[:, k], "-", linewidth=1.8, label="PINN col. $[0, T]$")
        ax.axvline(T / 2.0, color="gray", linestyle=":", linewidth=1.3, label="Frontera $T/2$")

        ax.set_xlabel("Tiempo $t$ [u.t.]")
        ax.set_ylabel(nombres_estados[k])
        ax.set_title(f"Predicción del estado {k + 1} ($N=20$)")
        ax.grid(True, alpha=0.3)
        if k == 0:
            ax.legend(fontsize=8.5, loc="best")

    plt.tight_layout()
    fig.savefig(carpeta_salida / "fig2_predicciones_N20.pdf", bbox_inches="tight")
    fig.savefig(carpeta_salida / "fig2_predicciones_N20.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    carpeta = Path("resultados")
    carpeta.mkdir(exist_ok=True)

    # datos compartidos
    cfg = {
        "semilla": 42,
        "m_col": 250,         
        "ocultas": (64, 64, 64),
        "lr": 1e-3,
        "epocas": 1200,
        "lambda_0": 1.0,
        "lambda_f": 1e-2,
    }

    #  Extrapolación (N=20) de N en {5, 10, 20, 50} 
    filas_datos = []
    cache_n20 = {}

    for n_obs in [5, 10, 20, 50]:
        datos = generar_datos(n_obs=n_obs, semilla=cfg["semilla"], l_eval=1000)
        t_col_global = np.linspace(0.0, datos["T"], cfg["m_col"])

        nn_mod, t_nn = entrenar_modelo(
            "nn", datos, ocultas=cfg["ocultas"], lr=cfg["lr"],
            epocas=cfg["epocas"], lambda_0=cfg["lambda_0"], semilla=cfg["semilla"]
        )
        pinn_mod, t_pinn = entrenar_modelo(
            "pinn", datos, t_col=t_col_global, ocultas=cfg["ocultas"], lr=cfg["lr"],
            epocas=cfg["epocas"], lambda_0=cfg["lambda_0"], lambda_f=cfg["lambda_f"],
            semilla=cfg["semilla"]
        )

        nn_int, nn_ext, pred_nn = evaluar_zonas(nn_mod, datos)
        pinn_int, pinn_ext, pred_pinn = evaluar_zonas(pinn_mod, datos)

        for modelo_nombre, eps_i, eps_e, tiempo in [
            ("NN", nn_int, nn_ext, t_nn),
            ("PINN_global", pinn_int, pinn_ext, t_pinn),
        ]:
            filas_datos.append({
                "N": n_obs,
                "Modelo": modelo_nombre,
                "eps_x_interp": eps_i[0],
                "eps_y_interp": eps_i[1],
                "eps_x_extrap": eps_e[0],
                "eps_y_extrap": eps_e[1],
                "tiempo_s": tiempo,
            })

        if n_obs == 20:
            cache_n20 = {
                "datos": datos,
                "nn_mod": nn_mod,
                "pinn_global_mod": pinn_mod,
                "pred_nn": pred_nn,
                "pred_pinn_global": pred_pinn,
                "t_nn": t_nn,
                "t_pinn_global": t_pinn,
            }

    df_cantidad = pd.DataFrame(filas_datos)
    df_cantidad.to_csv(carpeta / "tabla_cantidad_datos.csv", index=False)

    # con N=20, mismo M
    datos_20 = cache_n20["datos"]
    T = datos_20["T"]
    t_col_local = np.linspace(0.0, T / 2.0, cfg["m_col"])

    pinn_local_mod, t_pinn_local = entrenar_modelo(
        "pinn", datos_20, t_col=t_col_local, ocultas=cfg["ocultas"], lr=cfg["lr"],
        epocas=cfg["epocas"], lambda_0=cfg["lambda_0"], lambda_f=cfg["lambda_f"],
        semilla=cfg["semilla"]
    )
    pl_int, pl_ext, pred_pinn_local = evaluar_zonas(pinn_local_mod, datos_20)

    modelos_n20 = {
        "NN": (cache_n20["nn_mod"], cache_n20["pred_nn"], cache_n20["t_nn"]),
        "PINN_local_[0,T/2]": (pinn_local_mod, pred_pinn_local, t_pinn_local),
        "PINN_global_[0,T]": (cache_n20["pinn_global_mod"], cache_n20["pred_pinn_global"], cache_n20["t_pinn_global"]),
    }

    filas_colocacion = []
    for nombre, (mod, _, tiempo) in modelos_n20.items():
        ei, ee, _ = evaluar_zonas(mod, datos_20)
        filas_colocacion.append({
            "Modelo": nombre,
            "eps_x_interp": ei[0],
            "eps_y_interp": ei[1],
            "eps_x_extrap": ee[0],
            "eps_y_extrap": ee[1],
            "tiempo_s": tiempo,
        })

    df_colocacion = pd.DataFrame(filas_colocacion)
    df_colocacion.to_csv(carpeta / "tabla_colocacion_N20.csv", index=False)

    # predicción H en {T/8, T/4, T/2} sin reentrenar con n=20 
    filas_horizonte = []
    for nombre, (_, pred, _) in modelos_n20.items():
        for etiqueta_h, frac in [("T/8", 1 / 8), ("T/4", 1 / 4), ("T/2", 1 / 2)]:
            eps_h = error_normalizado(
                pred,
                datos_20["x_ref"],
                datos_20["amplitudes"],
                datos_20["t_eval"],
                T / 2.0 + 1e-9,
                T / 2.0 + frac * T,
                l_puntos=1000,
            )
            filas_horizonte.append({
                "Modelo": nombre,
                "Horizonte": etiqueta_h,
                "H_valor": frac * T,
                "eps_x": eps_h[0],
                "eps_y": eps_h[1],
            })

    df_horizonte = pd.DataFrame(filas_horizonte)
    df_horizonte.to_csv(carpeta / "tabla_horizontes_N20.csv", index=False)

    # guarda resultados
    resumen = {
        "parametros_modelo": datos_20["params"],
        "condicion_inicial": datos_20["x0"].tolist(),
        "T": T,
        "amplitudes": datos_20["amplitudes"].tolist(),
        "configuracion_entrenamiento": cfg,
        "cantidad_datos": filas_datos,
        "colocacion_N20": filas_colocacion,
        "horizontes_N20": filas_horizonte,
    }
    with open(carpeta / "resumen_experimentos.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    # graficas
    graficar_referencia(datos_20, carpeta)
    graficar_predicciones_n20(
        datos_20,
        cache_n20["pred_nn"],
        cache_n20["pred_pinn_global"],
        pred_pinn_local,
        carpeta,
    )

    print("=== Tabla 1: Cantidad de datos ===")
    print(df_cantidad.to_string(index=False))
    print("\n=== Tabla 2: Papel de la colocación (N=20) ===")
    print(df_colocacion.to_string(index=False))
    print("\n=== Tabla 3: Horizontes de predicción (N=20) ===")
    print(df_horizonte.to_string(index=False))
    print(f"\nArchivos y figuras guardados en: {carpeta.resolve()}")


if __name__ == "__main__":
    main()