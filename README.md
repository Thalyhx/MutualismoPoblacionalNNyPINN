# Mutualismo poblacional con NN y PINN

## Descripción general

Este proyecto implementa un sistema dinámico no lineal de dos poblaciones con crecimiento logístico e interacción mutualista saturable. A partir de una solución numérica de referencia, genera observaciones ruidosas en la primera mitad del horizonte temporal y compara una red neuronal convencional (NN) con redes neuronales informadas por la física (PINN).

## Objetivo

Evaluar cómo se comportan NN y PINN al aproximar las trayectorias del modelo, especialmente al cambiar la cantidad de observaciones, la región usada para los puntos de colocación y el horizonte de evaluación. La PINN añade a la pérdida de ajuste de datos un término basado en el residuo de las ecuaciones diferenciales.

## Modelo matemático

Los estados son $x(t)$ y $y(t)$, interpretados en el código como los tamaños de dos poblaciones. El modelo implementado es:

\[
\begin{aligned}
\frac{dx}{dt} &= r_1x\left(1-\frac{x}{K_1}\right)
 + \frac{\alpha xy}{1+h_1y},\\
\frac{dy}{dt} &= r_2y\left(1-\frac{y}{K_2}\right)
 + \frac{\beta xy}{1+h_2x}.
\end{aligned}
\]

Los parámetros definidos en `datos.py` son $r_1=0.8$, $r_2=0.6$, $K_1=100$, $K_2=80$, $\alpha=0.015$, $\beta=0.012$ y $h_1=h_2=0.01$. En el modelo, $r_i$ controlan el crecimiento logístico, $K_i$ son las escalas de capacidad de carga, $\alpha,\beta$ determinan la interacción positiva y $h_i$ regulan su saturación. El repositorio no documenta unidades empíricas ni una fuente externa para estos valores.

La condición inicial es $(x(0),y(0))=(15,10)$, y el horizonte es $[0,T]$, con $T=20$.

## NN y PINN

Ambos modelos usan una red densa con una entrada temporal, tres capas ocultas de 64 neuronas con activación `Tanh` y dos salidas. La NN minimiza el error cuadrático medio de las observaciones y una penalización de condición inicial. La PINN utiliza la misma arquitectura y añade una penalización por el residuo entre las derivadas temporales predichas y el campo definido por las ecuaciones diferenciales.

## Estructura del repositorio

```text
.
├── datos.py
├── redes.py
├── experimentos.py
├── LICENSE
├── README.md
└── resultados/
    ├── fig1_referencia_fase.pdf / .png
    ├── fig2_predicciones_N20.pdf / .png
    ├── resumen_experimentos.json
    ├── tabla_cantidad_datos.csv
    ├── tabla_colocacion_N20.csv
    └── tabla_horizontes_N20.csv
```

- `datos.py`: parámetros y ecuaciones, integración de referencia con `solve_ivp`/`RK45` y generación de observaciones con ruido.
- `redes.py`: arquitectura, pérdidas NN/PINN, derivadas automáticas, entrenamiento y predicción.
- `experimentos.py`: configuración y ejecución de los experimentos, métricas, exportaciones y gráficas.
- `resultados/`: artefactos existentes generados por el flujo experimental.

## Requisitos y dependencias

El código importa Python y los paquetes `numpy`, `scipy`, `torch`, `pandas` y `matplotlib`. El repositorio no incluye un archivo de dependencias ni fija versiones. Para reproducir resultados, use una instalación de Python compatible con versiones de esos paquetes que funcionen conjuntamente; la instalación de PyTorch puede depender del sistema operativo y del hardware disponible.

## Instalación y configuración del entorno

1. Cree y active un entorno virtual de Python según su sistema operativo.
2. Instale los paquetes indicados en **Requisitos y dependencias** en ese entorno.
3. Ejecute los comandos desde la raíz del repositorio, donde se encuentran los módulos importados por el script.

No se proporciona un archivo de entorno ni un comando de instalación verificado en este repositorio.

## Ejecución

El punto de entrada está protegido por `if __name__ == "__main__":` en `experimentos.py`. Con las dependencias instaladas, desde la raíz del repositorio se ejecuta con:

```bash
python experimentos.py
```

El script guarda sus tablas, resumen y figuras en `resultados/`, usando los mismos nombres que los artefactos existentes. Una nueva ejecución puede sobrescribir esos archivos.

## Experimentos implementados

- **Cantidad de observaciones:** compara NN y PINN global para $N=5,10,20,50$, midiendo errores de interpolación y extrapolación.
- **Colocación:** para $N=20$, compara NN, PINN con colocación en $[0,T/2]$ y PINN con colocación en $[0,T]$. Los puntos de colocación son entradas para el residuo físico; no son observaciones ruidosas.
- **Horizonte:** evalúa las predicciones ya entrenadas para $H=T/8,T/4,T/2$, sin volver a entrenar por horizonte.
- **Predicciones para $N=20$:** genera curvas de ambos estados junto con la referencia y las observaciones ruidosas.

La configuración del código fija la semilla en 42, usa 250 puntos de colocación, capas ocultas `(64, 64, 64)`, Adam con tasa $10^{-3}$, 1200 épocas, $\lambda_0=1$ y $\lambda_f=10^{-2}$.

## Resultados disponibles

- `fig1_referencia_fase`: trayectorias temporales de referencia y plano de fase.
- `fig2_predicciones_N20`: predicciones de NN, PINN local y PINN global frente a referencia y observaciones.
- `tabla_cantidad_datos.csv`: errores por modelo, estado, zona y número de observaciones; incluye tiempo de entrenamiento.
- `tabla_colocacion_N20.csv`: errores y tiempos de los tres modelos del experimento de colocación.
- `tabla_horizontes_N20.csv`: errores por modelo y horizonte de evaluación.
- `resumen_experimentos.json`: parámetros, configuración y resultados tabulados en formato JSON.

Las métricas y figuras incluidas son los artefactos que actualmente están en el repositorio; no se garantiza aquí una reproducción independiente de sus valores.

## Integrantes, video y repositorio

- **Integrantes:** [Agregar nombres de integrantes]
- **Video de sustentación:** [Agregar enlace cuando esté disponible]
- **Repositorio remoto:** [Agregar enlace cuando esté disponible]

