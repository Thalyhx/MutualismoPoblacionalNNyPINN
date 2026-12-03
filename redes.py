import time
import torch
import torch.nn as nn


def fijar_semilla(semilla):
    """Fija semilla para reproducibilidad en CPU/GPU."""
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


class RedMutualismo(nn.Module):
    """Red neuronal densa compartida: recibe t y estima [x_hat(t), y_hat(t)]."""

    def __init__(self, ocultas=(64, 64, 64), escala_entrada=1.0, escala_salida=None):
        super().__init__()
        self.escala_entrada = float(escala_entrada)
        if escala_salida is None:
            self.register_buffer("escala_salida", torch.ones(2, dtype=torch.float32))
        else:
            self.register_buffer(
                "escala_salida", torch.as_tensor(escala_salida, dtype=torch.float32)
            )

        capas = []
        dim_in = 1
        for h in ocultas:
            capas.append(nn.Linear(dim_in, h))
            capas.append(nn.Tanh())
            dim_in = h
        capas.append(nn.Linear(dim_in, 2))
        self.net = nn.Sequential(*capas)

    def forward(self, t):
        t_norm = t / self.escala_entrada
        return self.net(t_norm) * self.escala_salida


def perdida_nn(modelo, t_obs, x_obs, t0, x0, lambda_0):
    """L_NN: MSE en observaciones + condición inicial ponderada por lambda_0."""
    pred_obs = modelo(t_obs)
    loss_datos = torch.mean((pred_obs - x_obs) ** 2)

    pred_0 = modelo(t0)
    loss_ic = torch.mean((pred_0 - x0) ** 2)

    return loss_datos + lambda_0 * loss_ic


def residuo_fisico(modelo, t_col, params):
    """Calcula d(x_hat)/dt por autograd y devuelve el residuo de la EDO."""
    t_req = t_col.clone().detach().requires_grad_(True)
    x_hat = modelo(t_req)  # (M, 2)

    x1 = x_hat[:, 0:1]
    x2 = x_hat[:, 1:2]

    dx1_dt = torch.autograd.grad(
        outputs=x1,
        inputs=t_req,
        grad_outputs=torch.ones_like(x1),
        create_graph=True,
        retain_graph=True,
    )[0]
    dx2_dt = torch.autograd.grad(
        outputs=x2,
        inputs=t_req,
        grad_outputs=torch.ones_like(x2),
        create_graph=True,
        retain_graph=True,
    )[0]
    dx_dt = torch.cat([dx1_dt, dx2_dt], dim=1)

    p = params
    f1 = p["r1"] * x1 * (1.0 - x1 / p["K1"]) + (p["alpha"] * x1 * x2) / (1.0 + p["h1"] * x2)
    f2 = p["r2"] * x2 * (1.0 - x2 / p["K2"]) + (p["beta"] * x1 * x2) / (1.0 + p["h2"] * x1)
    f_val = torch.cat([f1, f2], dim=1)

    return torch.mean((dx_dt - f_val) ** 2)


def entrenar_modelo(
    modo,
    datos,
    t_col=None,
    ocultas=(64, 64, 64),
    lr=1e-3,
    epocas=3000,
    lambda_0=1.0,
    lambda_f=1e-4,
    semilla=42,
):
    """Entrena una NN o una PINN bajo condiciones idénticas."""
    assert modo in ("nn", "pinn"), "El modo debe ser 'nn' o 'pinn'."
    fijar_semilla(semilla)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = RedMutualismo(
        ocultas=ocultas,
        escala_entrada=datos["T"],
        escala_salida=datos["amplitudes"],
    ).to(device)

    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)

    t_obs = torch.tensor(datos["t_obs"], dtype=torch.float32, device=device).unsqueeze(1)
    x_obs = torch.tensor(datos["x_obs"], dtype=torch.float32, device=device)
    t0 = torch.tensor([[0.0]], dtype=torch.float32, device=device)
    x0 = torch.tensor(datos["x0"], dtype=torch.float32, device=device).unsqueeze(0)

    if t_col is not None:
        t_col_tensor = torch.tensor(t_col, dtype=torch.float32, device=device).unsqueeze(1)
    else:
        t_col_tensor = None

    t_inicio = time.perf_counter()
    for _ in range(epocas):
        optimizador.zero_grad()
        loss = perdida_nn(modelo, t_obs, x_obs, t0, x0, lambda_0)
        if modo == "pinn":
            loss = loss + lambda_f * residuo_fisico(modelo, t_col_tensor, datos["params"])
        loss.backward()
        optimizador.step()
    tiempo_entrenamiento = time.perf_counter() - t_inicio

    return modelo, tiempo_entrenamiento


def predecir(modelo, t_array):
    """Evalúa el modelo entrenado sobre un arreglo 1D de tiempos."""
    modelo.eval()
    device = next(modelo.parameters()).device
    t_tensor = torch.tensor(t_array, dtype=torch.float32, device=device).unsqueeze(1)
    with torch.no_grad():
        pred = modelo(t_tensor).cpu().numpy()
    return pred