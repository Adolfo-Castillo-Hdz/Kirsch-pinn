"""Operadores diferenciales tensoriales de elastostatica en PyTorch autograd (Fase 3).

Construye el grafo computacional exacto de diferenciacion automatica para:
1. Cinematica infinitesimal: epsilon = 0.5 * (grad u + (grad u)^T).
2. Ley constitutiva de Hooke en tension plana:
       sigma_xx = (E / (1 - nu^2)) * (eps_xx + nu * eps_yy)
       sigma_yy = (E / (1 - nu^2)) * (eps_yy + nu * eps_xx)
       sigma_xy = (E / (1 + nu)) * eps_xy
3. Ecuaciones de equilibrio de Cauchy (segundas derivadas con create_graph=True):
       r_x = d(sigma_xx)/dx + d(sigma_xy)/dy = 0
       r_y = d(sigma_xy)/dx + d(sigma_yy)/dy = 0
4. Vector de traccion en fronteras:
       t = sigma @ n = (sigma_xx * n_x + sigma_xy * n_y, sigma_xy * n_x + sigma_yy * n_y).

Incluye ademas ``verify_autograd_physics`` para comprobar que los operadores
anulan exactamente los residuos sobre la solucion analitica de Kirsch y que los
gradientes fluyen limpiamente hacia los pesos de ``KirschPINN``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn


def _grad(output: torch.Tensor, wrt: torch.Tensor) -> torch.Tensor:
    """Calcula la derivada parcial elemento a elemento d(output)/d(wrt) preservando el grafo.

    Mantiene ``create_graph=True`` y ``retain_graph=True`` para habilitar derivadas
    espaciales de segundo orden (equilibrio de Cauchy) y retropropagacion hacia los
    pesos entrenables de la red neuronal.

    Parameters
    ----------
    output : torch.Tensor
        Campo escalar diferenciable de forma ``(N, 1)``.
    wrt : torch.Tensor
        Variable coordenada con ``requires_grad=True`` de forma ``(N, 1)``.

    Returns
    -------
    torch.Tensor
        Tensor de derivadas parciales de forma ``(N, 1)`` conectado al grafo autograd.
    """
    return torch.autograd.grad(
        outputs=output,
        inputs=wrt,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
    )[0]


def compute_strain_and_stress(
    u: torch.Tensor,
    v: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    E: float = 1.0,
    nu: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """Calcula deformaciones infinitesimales, esfuerzos de Cauchy y von Mises via autograd.

    Parameters
    ----------
    u, v : torch.Tensor
        Desplazamientos adimensionales de forma ``(N, 1)`` dependientes de ``x`` e ``y``.
    x, y : torch.Tensor
        Coordenadas adimensionales de forma ``(N, 1)`` con ``requires_grad=True``.
    E, nu : float
        Modulo de Young adimensional y coeficiente de Poisson.

    Returns
    -------
    dict[str, torch.Tensor]
        Campos ``eps_xx, eps_yy, eps_xy, sigma_xx, sigma_yy, sigma_xy, sigma_vm``.
    """
    if E <= 0.0:
        raise ValueError(f"El modulo de Young E={E} debe ser estrictamente positivo.")
    if not (-1.0 < nu < 0.5):
        raise ValueError(f"El coeficiente de Poisson nu={nu} debe estar en (-1, 0.5).")

    u_x = _grad(u, x)
    u_y = _grad(u, y)
    v_x = _grad(v, x)
    v_y = _grad(v, y)

    eps_xx = u_x
    eps_yy = v_y
    eps_xy = 0.5 * (u_y + v_x)

    coef = E / (1.0 - nu * nu)
    sigma_xx = coef * (eps_xx + nu * eps_yy)
    sigma_yy = coef * (eps_yy + nu * eps_xx)
    sigma_xy = (E / (1.0 + nu)) * eps_xy

    # Clamp inferior (1e-18) evita singularidad del gradiente d(sqrt(z))/dz -> inf cuando z -> 0+
    vm_sq = sigma_xx * sigma_xx - sigma_xx * sigma_yy + sigma_yy * sigma_yy + 3.0 * sigma_xy * sigma_xy
    sigma_vm = torch.sqrt(torch.clamp(vm_sq, min=1e-18))

    return {
        "eps_xx": eps_xx,
        "eps_yy": eps_yy,
        "eps_xy": eps_xy,
        "sigma_xx": sigma_xx,
        "sigma_yy": sigma_yy,
        "sigma_xy": sigma_xy,
        "sigma_vm": sigma_vm,
    }


def compute_equilibrium_residuals_from_uv(
    u: torch.Tensor,
    v: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    E: float = 1.0,
    nu: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """Evalua esfuerzos y residuos de equilibrio div(sigma) = 0 a partir de (u, v).

    Parameters
    ----------
    u, v : torch.Tensor
        Componentes de desplazamiento ``(N, 1)`` dependientes de ``(x, y)``.
    x, y : torch.Tensor
        Coordenadas espaciales ``(N, 1)`` con ``requires_grad=True``.
    E, nu : float
        Modulo de Young adimensional y coeficiente de Poisson.

    Returns
    -------
    dict[str, torch.Tensor]
        Campos cinematicos, esfuerzos, desplazamientos ``u, v`` y residuos
        ``res_x = d(sigma_xx)/dx + d(sigma_xy)/dy`` y
        ``res_y = d(sigma_xy)/dx + d(sigma_yy)/dy``.
    """
    fields = compute_strain_and_stress(u, v, x, y, E=E, nu=nu)
    dsxx_dx = _grad(fields["sigma_xx"], x)
    dsxy_dy = _grad(fields["sigma_xy"], y)
    dsxy_dx = _grad(fields["sigma_xy"], x)
    dsyy_dy = _grad(fields["sigma_yy"], y)

    fields["u"] = u
    fields["v"] = v
    fields["res_x"] = dsxx_dx + dsxy_dy
    fields["res_y"] = dsxy_dx + dsyy_dy
    return fields


def compute_pde_residuals(
    model: nn.Module,
    xy: torch.Tensor,
    E: float = 1.0,
    nu: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """Evalua la red neuronal y calcula los residuos elastostaticos en puntos ``xy``.

    Parameters
    ----------
    model : nn.Module
        Instancia de ``KirschPINN`` que mapea ``(N, 2) -> (N, 2)``.
    xy : torch.Tensor
        Coordenadas de colocacion ``(N, 2)``.
    E, nu : float
        Constantes elasticas adimensionales.

    Returns
    -------
    dict[str, torch.Tensor]
        Diccionario con ``u, v, eps_*, sigma_*, res_x, res_y``.
    """
    x = xy[:, 0:1].detach().clone().requires_grad_(True)
    y = xy[:, 1:2].detach().clone().requires_grad_(True)
    uv = model(torch.cat([x, y], dim=1))
    u, v = uv[:, 0:1], uv[:, 1:2]
    return compute_equilibrium_residuals_from_uv(u, v, x, y, E=E, nu=nu)


def compute_boundary_traction(
    model: nn.Module,
    xy: torch.Tensor,
    normals: torch.Tensor,
    E: float = 1.0,
    nu: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """Calcula desplazamientos, esfuerzos y traccion t = sigma @ n sobre una frontera.

    Parameters
    ----------
    model : nn.Module
        Instancia de ``KirschPINN`` que mapea ``(N, 2) -> (N, 2)``.
    xy : torch.Tensor
        Coordenadas de colocacion sobre la frontera ``(N, 2)``.
    normals : torch.Tensor
        Vectores normales unitarios salientes ``(N, 2)``.
    E, nu : float
        Constantes elasticas adimensionales.

    Returns
    -------
    dict[str, torch.Tensor]
        Diccionario con deformaciones, esfuerzos, desplazamientos ``u, v`` y
        componentes del vector de traccion ``tx, ty``.
    """
    x = xy[:, 0:1].detach().clone().requires_grad_(True)
    y = xy[:, 1:2].detach().clone().requires_grad_(True)
    uv = model(torch.cat([x, y], dim=1))
    u, v = uv[:, 0:1], uv[:, 1:2]

    fields = compute_strain_and_stress(u, v, x, y, E=E, nu=nu)
    nx, ny = normals[:, 0:1], normals[:, 1:2]
    tx = fields["sigma_xx"] * nx + fields["sigma_xy"] * ny
    ty = fields["sigma_xy"] * nx + fields["sigma_yy"] * ny

    fields["u"] = u
    fields["v"] = v
    fields["tx"] = tx
    fields["ty"] = ty
    return fields


def kirsch_exact_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    a: float = 1.0,
    E: float = 1.0,
    T: float = 1.0,
    nu: float = 0.3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evalua la solucion analitica de Kirsch en PyTorch para la prueba de oro de autograd.

    Parameters
    ----------
    x, y : torch.Tensor
        Coordenadas cartesianas ``(N, 1)`` fuera del agujero (r >= a > 0).
    a, E, T, nu : float
        Parametros fisicos adimensionales del problema de Kirsch.

    Returns
    -------
    tuple[torch.Tensor, ...]
        Tupla ``(u, v, sigma_xx, sigma_yy, sigma_xy)`` diferenciable en PyTorch.
    """
    r = torch.sqrt(x * x + y * y)
    theta = torch.atan2(y, x)
    rho2 = (a / r) ** 2
    rho4 = rho2 * rho2
    cos2t = torch.cos(2.0 * theta)
    sin2t = torch.sin(2.0 * theta)
    c, s = torch.cos(theta), torch.sin(theta)

    # Desplazamientos polares en tension plana
    G = E / (2.0 * (1.0 + nu))
    kappa = (3.0 - nu) / (1.0 + nu)
    pref = (T * r) / (4.0 * G)
    u_r = pref * (0.5 * (kappa - 1.0) + rho2 + (1.0 + (kappa + 1.0) * rho2 - rho4) * cos2t)
    u_t = -pref * (1.0 + (kappa - 1.0) * rho2 + rho4) * sin2t
    u = u_r * c - u_t * s
    v = u_r * s + u_t * c

    # Esfuerzos exactos rotados
    half_T = 0.5 * T
    srr = half_T * (1.0 - rho2) + half_T * (1.0 - 4.0 * rho2 + 3.0 * rho4) * cos2t
    stt = half_T * (1.0 + rho2) - half_T * (1.0 + 3.0 * rho4) * cos2t
    srt = -half_T * (1.0 + 2.0 * rho2 - 3.0 * rho4) * sin2t
    sxx = srr * c * c + stt * s * s - 2.0 * srt * s * c
    syy = srr * s * s + stt * c * c + 2.0 * srt * s * c
    sxy = (srr - stt) * s * c + srt * (c * c - s * s)
    return u, v, sxx, syy, sxy


def verify_autograd_physics(
    model: nn.Module,
    xy_test: torch.Tensor,
    a: float = 1.0,
    E: float = 1.0,
    T: float = 1.0,
    nu: float = 0.3,
) -> Dict[str, float]:
    """Prueba de oro de los operadores diferenciales autograd y flujo de gradientes.

    1. Inyecta el desplazamiento exacto de Kirsch en ``compute_equilibrium_residuals_from_uv``
       en float64 y comprueba que Hooke(autograd(u,v)) == sigma_exact y div(sigma) == 0.
    2. Ejecuta forward + backward en ``model`` y verifica gradientes finitos y no nulos
       sobre el 100% de los parametros entrenables.

    Parameters
    ----------
    model : nn.Module
        Instancia de ``KirschPINN`` a verificar.
    xy_test : torch.Tensor
        Subconjunto de puntos interiores de prueba ``(M, 2)``.
    a, E, T, nu : float
        Parametros fisicos adimensionales de referencia.

    Returns
    -------
    dict[str, float]
        Metricas maximas de error en float64 y rango de normas de gradiente en ``model``.
    """
    # 1. Prueba exacta en float64 sobre solucion analitica
    xy64 = xy_test.detach().to(dtype=torch.float64)
    x64 = xy64[:, 0:1].clone().requires_grad_(True)
    y64 = xy64[:, 1:2].clone().requires_grad_(True)
    u_ex, v_ex, sxx_ex, syy_ex, sxy_ex = kirsch_exact_torch(x64, y64, a=a, E=E, T=T, nu=nu)
    out_ex = compute_equilibrium_residuals_from_uv(u_ex, v_ex, x64, y64, E=E, nu=nu)

    err_hooke = float(
        max(
            torch.max(torch.abs(out_ex["sigma_xx"] - sxx_ex)).item(),
            torch.max(torch.abs(out_ex["sigma_yy"] - syy_ex)).item(),
            torch.max(torch.abs(out_ex["sigma_xy"] - sxy_ex)).item(),
        )
    )
    err_div_x = float(torch.max(torch.abs(out_ex["res_x"])).item())
    err_div_y = float(torch.max(torch.abs(out_ex["res_y"])).item())

    assert err_hooke < 1e-12, f"Error de Hooke en autograd demasiado alto: {err_hooke}"
    assert err_div_x < 1e-11, f"Error en div(sigma)_x demasiado alto: {err_div_x}"
    assert err_div_y < 1e-11, f"Error en div(sigma)_y demasiado alto: {err_div_y}"

    # 2. Prueba de retropropagacion completa (segundas derivadas + anclaje de desplazamiento)
    # Nota fisica: el sesgo de la capa de salida es una traslacion rigida en ker(epsilon),
    # cuya derivada espacial es nula; incluir el termino de desplazamiento verifica el flujo
    # de gradientes en el 100% de los parametros (equivalente al anclaje Dirichlet en simetria).
    model.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    xy_m = xy_test.detach().to(device=device, dtype=dtype)
    out_m = compute_pde_residuals(model, xy_m, E=E, nu=nu)
    pde_loss = torch.mean(out_m["res_x"] ** 2 + out_m["res_y"] ** 2)
    dummy_loss = pde_loss + torch.mean(out_m["u"] ** 2 + out_m["v"] ** 2)
    dummy_loss.backward()

    grad_norms = []
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Gradiente nulo en {name}"
        assert torch.isfinite(p.grad).all(), f"Gradiente no finito (NaN/Inf) en {name}"
        grad_norms.append(float(p.grad.norm().item()))
    model.zero_grad(set_to_none=True)

    return {
        "autograd_hooke_max_err_f64": err_hooke,
        "autograd_div_x_max_err_f64": err_div_x,
        "autograd_div_y_max_err_f64": err_div_y,
        "initial_pde_loss": float(pde_loss.item()),
        "min_param_grad_norm": min(grad_norms),
        "max_param_grad_norm": max(grad_norms),
    }
