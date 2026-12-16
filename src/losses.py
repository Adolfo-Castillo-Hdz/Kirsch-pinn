"""Funcion de perdida compuesta multiobjetivo para la PINN de Kirsch (Fase 4).

Implementa el funcional de residuos ponderados sin datos supervisados internos:
    L(theta) = w_pde * L_PDE
             + w_hole * L_hole
             + w_sym * L_sym
             + w_outer * L_outer

donde:
- L_PDE   : MSE de las ecuaciones de equilibrio de Cauchy div(sigma) = 0 en Omega_tilde.
- L_hole  : MSE de la condicion de agujero libre de tracciones sigma @ n = 0 en Gamma_hole.
- L_sym   : MSE de las condiciones mixtas de simetria D2:
            (u = 0, sigma_xy = 0) en Gamma_{sym,x} y (v = 0, sigma_xy = 0) en Gamma_{sym,y},
            que eliminan el nucleo de movimientos rigidos ker(epsilon) = {0}.
- L_outer : MSE de las tracciones objetivo t_target = sigma @ n en Gamma_right y Gamma_top.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from src.physics import compute_boundary_traction, compute_pde_residuals, compute_strain_and_stress


def prepare_collocation_tensors(
    colloc_np: Dict[str, Any],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Convierte los conjuntos de colocacion de NumPy a tensores PyTorch en ``device``.

    Parameters
    ----------
    colloc_np : dict[str, Any]
        Estructura devuelta por ``src.geometry.generate_collocation_sets``.
    device : torch.device
        Dispositivo destino (CPU o CUDA).
    dtype : torch.dtype, default=torch.float32
        Precision numerica de los tensores (``torch.float32`` o ``torch.float64``).

    Returns
    -------
    dict[str, Any]
        Diccionario espejo con todos los arreglos convertidos a ``torch.Tensor``.
    """

    def _t(arr) -> torch.Tensor:
        """Convierte un arreglo NumPy a tensor PyTorch en el dispositivo y dtype objetivo."""
        return torch.tensor(arr, dtype=dtype, device=device)

    return {
        "interior": _t(colloc_np["interior"]),
        "hole": {
            "xy": _t(colloc_np["hole"]["xy"]),
            "n": _t(colloc_np["hole"]["n"]),
            "t_target": _t(colloc_np["hole"]["t_target"]),
        },
        "sym_x": {
            "xy": _t(colloc_np["sym_x"]["xy"]),
            "n": _t(colloc_np["sym_x"]["n"]),
        },
        "sym_y": {
            "xy": _t(colloc_np["sym_y"]["xy"]),
            "n": _t(colloc_np["sym_y"]["n"]),
        },
        "right": {
            "xy": _t(colloc_np["right"]["xy"]),
            "n": _t(colloc_np["right"]["n"]),
            "t_target": _t(colloc_np["right"]["t_target"]),
        },
        "top": {
            "xy": _t(colloc_np["top"]["xy"]),
            "n": _t(colloc_np["top"]["n"]),
            "t_target": _t(colloc_np["top"]["t_target"]),
        },
    }


def compute_total_loss(
    model: nn.Module,
    tensors: Dict[str, Any],
    weights: Dict[str, float],
    E: float = 1.0,
    nu: float = 0.3,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Evalua la perdida total ponderada y sus cuatro componentes fisicas.

    Parameters
    ----------
    model : nn.Module
        Instancia de ``KirschPINN``.
    tensors : dict
        Tensores de colocacion preparados con ``prepare_collocation_tensors``.
    weights : dict
        Pesos ``pde``, ``hole``, ``sym`` y ``outer`` definidos en ``configs/default.yaml``.
    E, nu : float
        Constantes elasticas adimensionales.

    Returns
    -------
    loss_total : torch.Tensor
        Escalar diferenciable para retropropagacion.
    components : dict[str, float]
        Valores escalares (float) de ``total, pde, hole, sym, outer`` para logging.
    """
    # 1. Residuo de equilibrio elastostatico en el interior: div(sigma) = 0
    out_int = compute_pde_residuals(model, tensors["interior"], E=E, nu=nu)
    loss_pde = torch.mean(out_int["res_x"] ** 2 + out_int["res_y"] ** 2)

    # 2. Agujero libre de tracciones en Gamma_hole: sigma @ n = 0
    out_hole = compute_boundary_traction(
        model, tensors["hole"]["xy"], tensors["hole"]["n"], E=E, nu=nu
    )
    loss_hole = torch.mean(
        (out_hole["tx"] - tensors["hole"]["t_target"][:, 0:1]) ** 2
        + (out_hole["ty"] - tensors["hole"]["t_target"][:, 1:2]) ** 2
    )

    # 3. Simetria D2 en Gamma_{sym,x} (u=0, sigma_xy=0) y Gamma_{sym,y} (v=0, sigma_xy=0)
    out_sx = compute_boundary_traction(
        model, tensors["sym_x"]["xy"], tensors["sym_x"]["n"], E=E, nu=nu
    )
    out_sy = compute_boundary_traction(
        model, tensors["sym_y"]["xy"], tensors["sym_y"]["n"], E=E, nu=nu
    )
    loss_sym = torch.mean(out_sx["u"] ** 2 + out_sx["sigma_xy"] ** 2) + torch.mean(
        out_sy["v"] ** 2 + out_sy["sigma_xy"] ** 2
    )

    # 4. Fronteras exteriores Gamma_right y Gamma_top (traccion de Kirsch o placa finita)
    out_r = compute_boundary_traction(
        model, tensors["right"]["xy"], tensors["right"]["n"], E=E, nu=nu
    )
    out_t = compute_boundary_traction(
        model, tensors["top"]["xy"], tensors["top"]["n"], E=E, nu=nu
    )
    loss_right = torch.mean(
        (out_r["tx"] - tensors["right"]["t_target"][:, 0:1]) ** 2
        + (out_r["ty"] - tensors["right"]["t_target"][:, 1:2]) ** 2
    )
    loss_top = torch.mean(
        (out_t["tx"] - tensors["top"]["t_target"][:, 0:1]) ** 2
        + (out_t["ty"] - tensors["top"]["t_target"][:, 1:2]) ** 2
    )
    loss_outer = loss_right + loss_top

    loss_total = (
        float(weights["pde"]) * loss_pde
        + float(weights["hole"]) * loss_hole
        + float(weights["sym"]) * loss_sym
        + float(weights["outer"]) * loss_outer
    )

    components = {
        "total": float(loss_total.item()),
        "pde": float(loss_pde.item()),
        "hole": float(loss_hole.item()),
        "sym": float(loss_sym.item()),
        "outer": float(loss_outer.item()),
    }
    return loss_total, components


def probe_kt_at_hole_apex(
    model: nn.Module,
    a: float = 1.0,
    E: float = 1.0,
    T: float = 1.0,
    nu: float = 0.3,
) -> float:
    """Evalua el factor de concentracion predicho Kt = sigma_xx(0, a) / T.

    Se usa exclusivamente como metrica observacional durante el entrenamiento
    (no participa en la funcion de perdida ni invoca ``.backward()``, por lo que
    no modifica los gradientes acumulados en los parametros del modelo).

    Parameters
    ----------
    model : nn.Module
        Instancia de ``KirschPINN``.
    a, E, T, nu : float
        Parametros fisicos adimensionales del problema.

    Returns
    -------
    float
        Valor escalar predicho del factor de concentracion de esfuerzos en (0, a).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    x = torch.tensor([[0.0]], dtype=dtype, device=device, requires_grad=True)
    y = torch.tensor([[a]], dtype=dtype, device=device, requires_grad=True)
    uv = model(torch.cat([x, y], dim=1))
    fields = compute_strain_and_stress(uv[:, 0:1], uv[:, 1:2], x, y, E=E, nu=nu)
    return float((fields["sigma_xx"] / T).item())
