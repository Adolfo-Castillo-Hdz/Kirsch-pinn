"""Generacion estratificada de puntos de colocacion para el problema de Kirsch (Fase 3).

Implementa el muestreo sin malla (mesh-free) sobre el cuarto de placa adimensional:
    Omega_tilde = {(x, y) in [0, L_tilde]^2 : x^2 + y^2 >= a_tilde^2}
y sus cinco fronteras formales:
    Gamma_hole, Gamma_{sym,x}, Gamma_{sym,y}, Gamma_right, Gamma_top.

Caracteristicas clave:
- Muestreo interior hibrido: 70% Latin Hypercube Sampling (LHS) global de baja
  discrepancia + 30% concentracion radial no lineal cerca del borde del agujero
  (r = a_tilde), donde ocurren los gradientes maximos de esfuerzo (O(r^-3), O(r^-5))
  y el pico de concentracion Kt = 3.
- Vectores normales unitarios salientes consistentes con el Teorema de la Divergencia.
- Calculo opcional de tracciones objetivo en fronteras exteriores segun
  ``outer_bc_mode`` ('kirsch_exact' vs. 'finite_plate').
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.stats import qmc

from src.analytical import kirsch_traction


def sample_interior_points(
    n_interior: int,
    a: float = 1.0,
    L: float = 4.0,
    radial_fraction: float = 0.30,
    r_focus_max: float = 2.2,
    radial_power: float = 2.0,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Genera puntos interiores de colocacion en Omega_tilde (LHS + concentracion radial).

    Parameters
    ----------
    n_interior : int
        Numero total de puntos interiores deseados.
    a : float, default=1.0
        Radio adimensional del agujero.
    L : float, default=4.0
        Semilado adimensional del cuarto de placa.
    radial_fraction : float, default=0.30
        Fraccion de puntos dedicada al refinamiento radial alrededor de r = a.
    r_focus_max : float, default=2.2
        Radio exterior de la corona de refinamiento radial (en unidades de a).
    radial_power : float, default=2.0
        Exponente p > 1 en r = a + (r_max - a) * u^p que concentra densidad hacia r = a.
    seed : int, default=42
        Semilla reproducible para los generadores LHS.

    Returns
    -------
    NDArray[np.float64]
        Arreglo de forma ``(n_interior, 2)`` con coordenadas ``(x_tilde, y_tilde)``
        estrictamente interiores al dominio fisico.
    """
    if n_interior <= 0:
        raise ValueError("n_interior debe ser estrictamente positivo.")
    if a <= 0.0 or L <= a:
        raise ValueError(f"Se requiere 0 < a < L; recibido a={a}, L={L}.")
    if not (0.0 <= radial_fraction < 1.0):
        raise ValueError("radial_fraction debe estar en [0, 1).")
    if radial_power <= 0.0:
        raise ValueError(f"radial_power debe ser estrictamente positivo; recibido {radial_power}.")

    n_radial = int(round(n_interior * radial_fraction))
    n_global = n_interior - n_radial
    eps = 1e-4 * a

    # 1. Muestreo LHS global sobre [eps, L - eps]^2 filtrando r > a + eps
    global_pts = np.empty((0, 2), dtype=np.float64)
    attempt = 0
    while global_pts.shape[0] < n_global:
        need = n_global - global_pts.shape[0]
        # El area del cuarto de circulo ocupa pi*a^2/(4*L^2) ~ 4.9% para L=4
        batch = max(int(np.ceil(need * 1.25)), 64)
        sampler = qmc.LatinHypercube(d=2, seed=seed + attempt)
        u = sampler.random(n=batch)
        xy = eps + (L - 2.0 * eps) * u
        valid = np.hypot(xy[:, 0], xy[:, 1]) > (a + eps)
        global_pts = np.vstack([global_pts, xy[valid]])
        attempt += 1
    global_pts = global_pts[:n_global]

    # 2. Concentracion radial en la corona [a + eps, min(r_focus_max, L - eps)]
    if n_radial > 0:
        r_max = min(r_focus_max * a, L - eps)
        sampler_r = qmc.LatinHypercube(d=2, seed=seed + 1000)
        u_r = sampler_r.random(n=n_radial)
        r_vals = (a + eps) + (r_max - (a + eps)) * (u_r[:, 0] ** radial_power)
        theta_vals = eps + (0.5 * np.pi - 2.0 * eps) * u_r[:, 1]
        radial_pts = np.column_stack([r_vals * np.cos(theta_vals), r_vals * np.sin(theta_vals)])
        pts = np.vstack([global_pts, radial_pts])
    else:
        pts = global_pts

    # Permutacion reproducible para mezclar ambos estratos
    rng = np.random.default_rng(seed + 2000)
    rng.shuffle(pts, axis=0)
    return pts.astype(np.float64)


def sample_boundary_hole(
    n_hole: int, a: float = 1.0
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Muestrea Gamma_hole (r = a, theta in [0, pi/2]) con normal saliente (-cos t, -sin t).

    Incluye explicitamente los extremos (a, 0) y (0, a) donde ocurren sigma_yy=-1 y Kt=3.

    Parameters
    ----------
    n_hole : int
        Numero de puntos equiespaciados en angulo polar (debe ser >= 2).
    a : float, default=1.0
        Radio adimensional del agujero circular.

    Returns
    -------
    xy, normals : tuple of NDArray[np.float64]
        Coordenadas ``(n_hole, 2)`` sobre el cuarto de circunferencia y normales
        unitarias salientes hacia el interior del agujero ``(n_hole, 2)``.
    """
    if n_hole < 2:
        raise ValueError("n_hole debe ser >= 2 para incluir ambos extremos del arco.")
    theta = np.linspace(0.0, 0.5 * np.pi, n_hole, dtype=np.float64)
    c, s = np.cos(theta), np.sin(theta)
    xy = np.column_stack([a * c, a * s])
    normals = np.column_stack([-c, -s])
    return xy, normals


def sample_boundary_sym_x(
    n_sym_x: int, a: float = 1.0, L: float = 4.0, cluster_power: float = 1.4
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Muestrea Gamma_{sym,x} (x = 0, y in [a, L]) con ligero agrupamiento hacia y = a.

    Aplica mapeo de potencia ``y = a + (L - a) * s^cluster_power`` con ``s in [0, 1]``
    para densificar la colocacion cerca del apice (0, a) donde ocurre Kt = 3.

    Parameters
    ----------
    n_sym_x : int
        Numero de puntos de colocacion sobre el eje de simetria x = 0 (debe ser >= 2).
    a, L : float
        Radio del agujero y semilado adimensionales (0 < a < L).
    cluster_power : float, default=1.4
        Exponente > 1 que concentra puntos hacia y = a.

    Returns
    -------
    xy, normals : tuple of NDArray[np.float64]
        Coordenadas ``(n_sym_x, 2)`` y normales salientes ``(-1, 0)`` de forma ``(n_sym_x, 2)``.
    """
    if n_sym_x < 2:
        raise ValueError("n_sym_x debe ser >= 2.")
    s = np.linspace(0.0, 1.0, n_sym_x, dtype=np.float64)
    y = a + (L - a) * (s ** cluster_power)
    xy = np.column_stack([np.zeros_like(y), y])
    normals = np.column_stack([-np.ones_like(y), np.zeros_like(y)])
    return xy, normals


def sample_boundary_sym_y(
    n_sym_y: int, a: float = 1.0, L: float = 4.0, cluster_power: float = 1.4
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Muestrea Gamma_{sym,y} (y = 0, x in [a, L]) con ligero agrupamiento hacia x = a.

    Aplica mapeo de potencia ``x = a + (L - a) * s^cluster_power`` para densificar
    la colocacion cerca de (a, 0) donde ocurre el maximo de compresion sigma_yy = -1.

    Parameters
    ----------
    n_sym_y : int
        Numero de puntos de colocacion sobre el eje de simetria y = 0 (debe ser >= 2).
    a, L : float
        Radio del agujero y semilado adimensionales (0 < a < L).
    cluster_power : float, default=1.4
        Exponente > 1 que concentra puntos hacia x = a.

    Returns
    -------
    xy, normals : tuple of NDArray[np.float64]
        Coordenadas ``(n_sym_y, 2)`` y normales salientes ``(0, -1)`` de forma ``(n_sym_y, 2)``.
    """
    if n_sym_y < 2:
        raise ValueError("n_sym_y debe ser >= 2.")
    s = np.linspace(0.0, 1.0, n_sym_y, dtype=np.float64)
    x = a + (L - a) * (s ** cluster_power)
    xy = np.column_stack([x, np.zeros_like(x)])
    normals = np.column_stack([np.zeros_like(x), -np.ones_like(x)])
    return xy, normals


def sample_boundary_right(
    n_right: int, L: float = 4.0
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Muestrea Gamma_right (x = L, y in [0, L]) con normal saliente (+1, 0).

    Parameters
    ----------
    n_right : int
        Numero de puntos equiespaciados sobre el borde derecho (debe ser >= 2).
    L : float, default=4.0
        Semilado adimensional del cuarto de placa.

    Returns
    -------
    xy, normals : tuple of NDArray[np.float64]
        Coordenadas ``(n_right, 2)`` y normales salientes ``(+1, 0)``.
    """
    if n_right < 2:
        raise ValueError("n_right debe ser >= 2.")
    y = np.linspace(0.0, L, n_right, dtype=np.float64)
    xy = np.column_stack([np.full_like(y, L), y])
    normals = np.column_stack([np.ones_like(y), np.zeros_like(y)])
    return xy, normals


def sample_boundary_top(
    n_top: int, L: float = 4.0
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Muestrea Gamma_top (y = L, x in [0, L]) con normal saliente (0, +1).

    Parameters
    ----------
    n_top : int
        Numero de puntos equiespaciados sobre el borde superior (debe ser >= 2).
    L : float, default=4.0
        Semilado adimensional del cuarto de placa.

    Returns
    -------
    xy, normals : tuple of NDArray[np.float64]
        Coordenadas ``(n_top, 2)`` y normales salientes ``(0, +1)``.
    """
    if n_top < 2:
        raise ValueError("n_top debe ser >= 2.")
    x = np.linspace(0.0, L, n_top, dtype=np.float64)
    xy = np.column_stack([x, np.full_like(x, L)])
    normals = np.column_stack([np.zeros_like(x), np.ones_like(x)])
    return xy, normals


def generate_collocation_sets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Construye todos los conjuntos de colocacion (interior + 5 fronteras + tracciones).

    Parameters
    ----------
    cfg : dict
        Diccionario de configuracion cargado de ``configs/default.yaml``.

    Returns
    -------
    dict[str, Any]
        Estructura jerarquica con ``interior`` (N, 2) y subdiccionarios para
        ``hole``, ``sym_x``, ``sym_y``, ``right`` y ``top`` (cada uno con
        ``xy``, ``n`` y, para fronteras de Neumann, ``t_target``).
    """
    phys = cfg["physics"]
    samp = cfg["sampling"]
    seed = int(cfg["seed"])

    a = float(phys["a_tilde"])
    L = float(phys["L_tilde"])
    T = float(phys["T_tilde"])
    bc_mode = str(phys["outer_bc_mode"])

    interior = sample_interior_points(int(samp["n_interior"]), a=a, L=L, seed=seed)
    xy_hole, n_hole = sample_boundary_hole(int(samp["n_hole"]), a=a)
    xy_sx, n_sx = sample_boundary_sym_x(int(samp["n_sym_x"]), a=a, L=L)
    xy_sy, n_sy = sample_boundary_sym_y(int(samp["n_sym_y"]), a=a, L=L)
    xy_r, n_r = sample_boundary_right(int(samp["n_right"]), L=L)
    xy_t, n_t = sample_boundary_top(int(samp["n_top"]), L=L)

    if bc_mode == "kirsch_exact":
        tx_r, ty_r = kirsch_traction(xy_r[:, 0], xy_r[:, 1], n_r[:, 0], n_r[:, 1], a=a, T=T)
        tx_t, ty_t = kirsch_traction(xy_t[:, 0], xy_t[:, 1], n_t[:, 0], n_t[:, 1], a=a, T=T)
        t_right = np.column_stack([tx_r, ty_r])
        t_top = np.column_stack([tx_t, ty_t])
    elif bc_mode == "finite_plate":
        t_right = np.column_stack([np.full(xy_r.shape[0], T, dtype=np.float64), np.zeros(xy_r.shape[0], dtype=np.float64)])
        t_top = np.zeros_like(xy_t)
    else:
        raise ValueError(f"outer_bc_mode desconocido: {bc_mode!r}")

    return {
        "interior": interior,
        "hole": {"xy": xy_hole, "n": n_hole, "t_target": np.zeros_like(xy_hole)},
        "sym_x": {"xy": xy_sx, "n": n_sx},
        "sym_y": {"xy": xy_sy, "n": n_sy},
        "right": {"xy": xy_r, "n": n_r, "t_target": t_right},
        "top": {"xy": xy_t, "n": n_t, "t_target": t_top},
    }


def verify_collocation_sets(sets: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, float]:
    """Verifica invariantes geometricos y estadisticos del muestreo de Fase 3.

    Comprueba mediante ``assert`` que todos los puntos interiores satisfacen
    ``r > a`` y ``(x, y) in (0, L)^2``, que la fraccion empirica en ``r <= 2a``
    supera la razon de area uniforme (confirmando refinamiento radial), que los
    vectores normales tienen norma unitaria (< 1e-14) y que cada frontera yace
    exactamente sobre su variedad geometrica.

    Parameters
    ----------
    sets : dict[str, Any]
        Diccionario producido por ``generate_collocation_sets``.
    cfg : dict[str, Any]
        Configuracion fisica y de muestreo cargada de ``configs/default.yaml``.

    Returns
    -------
    dict[str, float]
        Resumen cuantitativo de diagnostico del muestreo generado.
    """
    a = float(cfg["physics"]["a_tilde"])
    L = float(cfg["physics"]["L_tilde"])
    samp = cfg["sampling"]

    pts = sets["interior"]
    assert pts.shape == (int(samp["n_interior"]), 2)
    r_int = np.hypot(pts[:, 0], pts[:, 1])
    assert np.all(r_int > a)
    assert np.all((pts[:, 0] > 0.0) & (pts[:, 0] < L))
    assert np.all((pts[:, 1] > 0.0) & (pts[:, 1] < L))

    # Verificar que la densidad cerca del agujero (r <= 2a) es superior al area geometrica
    frac_near_hole = float(np.mean(r_int <= 2.0 * a))
    geom_area_ratio = float((0.25 * np.pi * (4.0 - 1.0) * a * a) / (L * L - 0.25 * np.pi * a * a))
    assert frac_near_hole > geom_area_ratio, (
        f"Se esperaba concentracion radial (> {geom_area_ratio:.3f}), obtenido {frac_near_hole:.3f}"
    )

    # Verificar las 5 fronteras y unitariedad de normales salientes
    for name, expected_n in [
        ("hole", int(samp["n_hole"])),
        ("sym_x", int(samp["n_sym_x"])),
        ("sym_y", int(samp["n_sym_y"])),
        ("right", int(samp["n_right"])),
        ("top", int(samp["n_top"])),
    ]:
        xy = sets[name]["xy"]
        nrm = sets[name]["n"]
        assert xy.shape == (expected_n, 2)
        assert nrm.shape == (expected_n, 2)
        norm_err = float(np.max(np.abs(np.hypot(nrm[:, 0], nrm[:, 1]) - 1.0)))
        assert norm_err < 1e-14

    r_hole_err = float(np.max(np.abs(np.hypot(sets["hole"]["xy"][:, 0], sets["hole"]["xy"][:, 1]) - a)))
    assert r_hole_err < 1e-14
    assert float(np.max(np.abs(sets["sym_x"]["xy"][:, 0]))) == 0.0
    assert float(np.max(np.abs(sets["sym_y"]["xy"][:, 1]))) == 0.0
    assert float(np.max(np.abs(sets["right"]["xy"][:, 0] - L))) == 0.0
    assert float(np.max(np.abs(sets["top"]["xy"][:, 1] - L))) == 0.0

    return {
        "n_interior": float(pts.shape[0]),
        "min_r_interior": float(np.min(r_int)),
        "frac_near_hole_r_le_2a": frac_near_hole,
        "uniform_area_ratio_r_le_2a": geom_area_ratio,
        "hole_radius_max_err": r_hole_err,
    }
