"""Solucion analitica exacta de Kirsch en estado de tension plana (adimensional).

Este modulo implementa la solucion exacta de la elastostatica lineal 2D para una
placa elastica infinita con un agujero circular de radio adimensional ``a`` bajo
traccion uniaxial remota ``T`` alineada con el eje ``x``, derivada a partir de la
funcion biarmonica de Airy en coordenadas polares y rotada ortogonalmente a
coordenadas cartesianas.

Convenciones (Fase 1):
- Estado de tension plana (sigma_zz = sigma_xz = sigma_yz = 0).
- Adimensionalizacion estandar: a_tilde = 1, E_tilde = 1, T_tilde = 1.
- Constante de Kolosov para tension plana: kappa = (3 - nu) / (1 + nu).
- Campo de desplazamientos sin modos rigidos (ker(epsilon) = {0}), compatible
  con la simetria D2 en el primer cuadrante (u(0, y) = 0, v(x, 0) = 0).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _to_float64_array(values: ArrayLike) -> NDArray[np.float64]:
    """Convierte la entrada a un arreglo NumPy en precision doble (float64).

    Parameters
    ----------
    values : ArrayLike
        Escalar, lista o arreglo numerico convertible a ``np.float64``.

    Returns
    -------
    NDArray[np.float64]
        Arreglo NumPy en precision doble de 64 bits.
    """
    return np.asarray(values, dtype=np.float64)


def cartesian_to_polar(
    x: ArrayLike, y: ArrayLike
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convierte coordenadas cartesianas (x, y) a coordenadas polares (r, theta).

    Parameters
    ----------
    x, y : ArrayLike
        Coordenadas cartesianas adimensionales (escalares o arreglos compatibles
        por broadcasting).

    Returns
    -------
    r : NDArray[np.float64]
        Distancia radial sqrt(x^2 + y^2).
    theta : NDArray[np.float64]
        Angulo polar atan2(y, x) en radianes dentro de (-pi, pi].

    Raises
    ------
    ValueError
        Si algun punto coincide con el origen (r <= 1e-12), donde la solucion
        de Kirsch presenta singularidad de coordenadas.
    """
    x_arr, y_arr = np.broadcast_arrays(_to_float64_array(x), _to_float64_array(y))
    r = np.hypot(x_arr, y_arr)
    if np.any(r <= 1e-12):
        raise ValueError(
            "Se detectaron puntos con r <= 1e-12; la solucion de Kirsch solo "
            "esta definida en el exterior del agujero (r >= a > 0)."
        )
    theta = np.arctan2(y_arr, x_arr)
    return r, theta


def kirsch_polar_stresses(
    r: ArrayLike,
    theta: ArrayLike,
    a: float = 1.0,
    T: float = 1.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Calcula las componentes polares exactas del tensor de esfuerzos de Kirsch.

    Las expresiones provienen de la funcion biarmonica de Airy:
        Phi(r, theta) = (T/4)*(r^2 - 2*a^2*ln(r))
                        - (T/4)*(r^2 - 2*a^2 + a^4/r^2)*cos(2*theta)

    Notese que el campo de esfuerzos es exactamente independiente de E y nu.

    Parameters
    ----------
    r, theta : ArrayLike
        Coordenadas polares (r >= a, theta en radianes).
    a : float, default=1.0
        Radio adimensional del agujero circular.
    T : float, default=1.0
        Tension uniaxial remota adimensional en la direccion x.

    Returns
    -------
    sigma_rr, sigma_tt, sigma_rt : tuple of NDArray[np.float64]
        Esfuerzo radial, circunferencial (hoop) y cortante polar.
    """
    if a <= 0.0:
        raise ValueError(f"El radio del agujero a={a} debe ser estrictamente positivo.")
    r_arr, th_arr = np.broadcast_arrays(_to_float64_array(r), _to_float64_array(theta))
    if np.any(r_arr <= 1e-12):
        raise ValueError("El radio r debe ser estrictamente positivo.")

    rho2 = (a / r_arr) ** 2
    rho4 = rho2 * rho2
    cos2t = np.cos(2.0 * th_arr)
    sin2t = np.sin(2.0 * th_arr)

    half_T = 0.5 * T
    sigma_rr = half_T * (1.0 - rho2) + half_T * (1.0 - 4.0 * rho2 + 3.0 * rho4) * cos2t
    sigma_tt = half_T * (1.0 + rho2) - half_T * (1.0 + 3.0 * rho4) * cos2t
    sigma_rt = -half_T * (1.0 + 2.0 * rho2 - 3.0 * rho4) * sin2t
    return sigma_rr, sigma_tt, sigma_rt


def kirsch_polar_displacements(
    r: ArrayLike,
    theta: ArrayLike,
    a: float = 1.0,
    E: float = 1.0,
    T: float = 1.0,
    nu: float = 0.3,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calcula los desplazamientos polares exactos de Kirsch en tension plana.

    Utiliza la constante de Kolosov para tension plana ``kappa = (3 - nu)/(1 + nu)``
    y el modulo de corte ``G = E / (2 * (1 + nu))``, fijando en cero las tres
    constantes de movimiento de cuerpo rigido para preservar la simetria D2:
        u(0, y) = 0,  v(x, 0) = 0.

    Parameters
    ----------
    r, theta : ArrayLike
        Coordenadas polares (r >= a, theta en radianes).
    a : float, default=1.0
        Radio adimensional del agujero.
    E : float, default=1.0
        Modulo de Young adimensional.
    T : float, default=1.0
        Tension uniaxial remota adimensional.
    nu : float, default=0.3
        Coeficiente de Poisson en (-1, 0.5).

    Returns
    -------
    u_r, u_t : tuple of NDArray[np.float64]
        Desplazamientos radial y circunferencial adimensionales.
    """
    if a <= 0.0:
        raise ValueError(f"El radio del agujero a={a} debe ser estrictamente positivo.")
    if not (-1.0 < nu < 0.5):
        raise ValueError(f"El coeficiente de Poisson nu={nu} debe estar en (-1, 0.5).")
    if E <= 0.0:
        raise ValueError(f"El modulo de Young E={E} debe ser estrictamente positivo.")

    r_arr, th_arr = np.broadcast_arrays(_to_float64_array(r), _to_float64_array(theta))
    if np.any(r_arr <= 1e-12):
        raise ValueError("El radio r debe ser estrictamente positivo.")

    G = E / (2.0 * (1.0 + nu))
    kappa = (3.0 - nu) / (1.0 + nu)

    rho2 = (a / r_arr) ** 2
    rho4 = rho2 * rho2
    cos2t = np.cos(2.0 * th_arr)
    sin2t = np.sin(2.0 * th_arr)

    prefactor = (T * r_arr) / (4.0 * G)
    u_r = prefactor * (
        0.5 * (kappa - 1.0)
        + rho2
        + (1.0 + (kappa + 1.0) * rho2 - rho4) * cos2t
    )
    u_t = -prefactor * (1.0 + (kappa - 1.0) * rho2 + rho4) * sin2t
    return u_r, u_t


def rotate_vector_polar_to_cartesian(
    u_r: ArrayLike, u_t: ArrayLike, theta: ArrayLike
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Rota un campo vectorial de base polar (e_r, e_theta) a cartesiana (e_x, e_y).

    Aplica la transformacion ortogonal u_cart = Q(theta) @ u_polar con:
        Q(theta) = [[cos(theta), -sin(theta)],
                    [sin(theta),  cos(theta)]]

    Parameters
    ----------
    u_r, u_t : ArrayLike
        Componentes radial y circunferencial del desplazamiento.
    theta : ArrayLike
        Angulo polar en radianes (compatible por broadcasting).

    Returns
    -------
    u, v : tuple of NDArray[np.float64]
        Componentes cartesianas horizontales y verticales del desplazamiento.
    """
    ur_arr, ut_arr, th_arr = np.broadcast_arrays(
        _to_float64_array(u_r), _to_float64_array(u_t), _to_float64_array(theta)
    )
    c = np.cos(th_arr)
    s = np.sin(th_arr)
    u = ur_arr * c - ut_arr * s
    v = ur_arr * s + ut_arr * c
    return u, v


def rotate_stress_polar_to_cartesian(
    sigma_rr: ArrayLike,
    sigma_tt: ArrayLike,
    sigma_rt: ArrayLike,
    theta: ArrayLike,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Rota un tensor simetrico 2x2 de coordenadas polares a cartesianas.

    Aplica la transformacion tensorial ortogonal de congruencia:
        sigma_cart = Q(theta) @ sigma_polar @ Q(theta)^T

    Parameters
    ----------
    sigma_rr, sigma_tt, sigma_rt : ArrayLike
        Componentes radial, circunferencial y cortante en base polar.
    theta : ArrayLike
        Angulo polar en radianes.

    Returns
    -------
    sigma_xx, sigma_yy, sigma_xy : tuple of NDArray[np.float64]
        Componentes cartesianas del tensor simetrico de esfuerzos de Cauchy.
    """
    srr, stt, srt, th = np.broadcast_arrays(
        _to_float64_array(sigma_rr),
        _to_float64_array(sigma_tt),
        _to_float64_array(sigma_rt),
        _to_float64_array(theta),
    )
    c = np.cos(th)
    s = np.sin(th)
    c2 = c * c
    s2 = s * s
    cs = c * s

    sigma_xx = srr * c2 + stt * s2 - 2.0 * srt * cs
    sigma_yy = srr * s2 + stt * c2 + 2.0 * srt * cs
    sigma_xy = (srr - stt) * cs + srt * (c2 - s2)
    return sigma_xx, sigma_yy, sigma_xy


def von_mises_plane_stress(
    sigma_xx: ArrayLike, sigma_yy: ArrayLike, sigma_xy: ArrayLike
) -> NDArray[np.float64]:
    """Calcula el esfuerzo equivalente de von Mises en estado de tension plana.

    Evalua el invariante energetico de distorsion:
        sigma_vM = sqrt(sigma_xx^2 - sigma_xx*sigma_yy + sigma_yy^2 + 3*sigma_xy^2)
    recortando errores de redondeo negativos mediante ``np.maximum(..., 0.0)``.

    Parameters
    ----------
    sigma_xx, sigma_yy, sigma_xy : ArrayLike
        Componentes cartesianas del tensor de esfuerzos en tension plana.

    Returns
    -------
    NDArray[np.float64]
        Esfuerzo escalar no negativo de von Mises.
    """
    sxx, syy, sxy = np.broadcast_arrays(
        _to_float64_array(sigma_xx),
        _to_float64_array(sigma_yy),
        _to_float64_array(sigma_xy),
    )
    expr = sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy
    return np.sqrt(np.maximum(expr, 0.0))


def kirsch_solution(
    x: ArrayLike,
    y: ArrayLike,
    a: float = 1.0,
    E: float = 1.0,
    T: float = 1.0,
    nu: float = 0.3,
) -> Dict[str, NDArray[np.float64]]:
    """Evalua todos los campos exactos de Kirsch (cartesianos y polares) en (x, y).

    Parameters
    ----------
    x, y : ArrayLike
        Coordenadas cartesianas adimensionales en el exterior del agujero.
    a, E, T, nu : float
        Parametros fisicos adimensionales del problema.

    Returns
    -------
    dict[str, NDArray[np.float64]]
        Diccionario con claves: ``r``, ``theta``, ``u_r``, ``u_t``, ``u``, ``v``,
        ``sigma_rr``, ``sigma_tt``, ``sigma_rt``, ``sigma_xx``, ``sigma_yy``,
        ``sigma_xy`` y ``sigma_vm``.
    """
    r, theta = cartesian_to_polar(x, y)
    sigma_rr, sigma_tt, sigma_rt = kirsch_polar_stresses(r, theta, a=a, T=T)
    u_r, u_t = kirsch_polar_displacements(r, theta, a=a, E=E, T=T, nu=nu)

    u, v = rotate_vector_polar_to_cartesian(u_r, u_t, theta)
    sigma_xx, sigma_yy, sigma_xy = rotate_stress_polar_to_cartesian(
        sigma_rr, sigma_tt, sigma_rt, theta
    )
    sigma_vm = von_mises_plane_stress(sigma_xx, sigma_yy, sigma_xy)

    return {
        "r": r,
        "theta": theta,
        "u_r": u_r,
        "u_t": u_t,
        "u": u,
        "v": v,
        "sigma_rr": sigma_rr,
        "sigma_tt": sigma_tt,
        "sigma_rt": sigma_rt,
        "sigma_xx": sigma_xx,
        "sigma_yy": sigma_yy,
        "sigma_xy": sigma_xy,
        "sigma_vm": sigma_vm,
    }


def kirsch_traction(
    x: ArrayLike,
    y: ArrayLike,
    nx: ArrayLike,
    ny: ArrayLike,
    a: float = 1.0,
    T: float = 1.0,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calcula el vector de traccion de Cauchy t = sigma @ n en (x, y).

    Esta funcion se emplea directamente para imponer las condiciones de Neumann
    exactas en Gamma_right y Gamma_top bajo el modo ``outer_bc_mode='kirsch_exact'``
    y para verificar el equilibrio global de fuerzas.

    Parameters
    ----------
    x, y : ArrayLike
        Coordenadas cartesianas del contorno.
    nx, ny : ArrayLike
        Componentes del vector normal unitario saliente n = (nx, ny).
    a, T : float
        Radio del agujero y tension remota adimensionales.

    Returns
    -------
    tx, ty : tuple of NDArray[np.float64]
        Componentes cartesianas del vector de traccion adimensional.
    """
    r, theta = cartesian_to_polar(x, y)
    srr, stt, srt = kirsch_polar_stresses(r, theta, a=a, T=T)
    sxx, syy, sxy = rotate_stress_polar_to_cartesian(srr, stt, srt, theta)

    nx_arr = _to_float64_array(nx)
    ny_arr = _to_float64_array(ny)
    tx = sxx * nx_arr + sxy * ny_arr
    ty = sxy * nx_arr + syy * ny_arr
    return tx, ty


def _fd4_partial_x(func, x: NDArray[np.float64], y: NDArray[np.float64], h: float) -> NDArray[np.float64]:
    """Derivada parcial respecto a x mediante diferencias finitas centradas de orden 4.

    Aproxima df/dx con error de truncamiento O(h^4) usando estencil de 4 puntos:
        (-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / (12h).

    Parameters
    ----------
    func : Callable
        Funcion escalar vectorizada ``func(x, y)``.
    x, y : NDArray[np.float64]
        Coordenadas de evaluacion de forma ``(N,)``.
    h : float
        Paso espacial de diferenciacion.

    Returns
    -------
    NDArray[np.float64]
        Aproximacion de orden 4 de la derivada parcial respecto a ``x``.
    """
    return (
        -func(x + 2.0 * h, y)
        + 8.0 * func(x + h, y)
        - 8.0 * func(x - h, y)
        + func(x - 2.0 * h, y)
    ) / (12.0 * h)


def _fd4_partial_y(func, x: NDArray[np.float64], y: NDArray[np.float64], h: float) -> NDArray[np.float64]:
    """Derivada parcial respecto a y mediante diferencias finitas centradas de orden 4.

    Aproxima df/dy con error de truncamiento O(h^4) usando estencil de 4 puntos.

    Parameters
    ----------
    func : Callable
        Funcion escalar vectorizada ``func(x, y)``.
    x, y : NDArray[np.float64]
        Coordenadas de evaluacion de forma ``(N,)``.
    h : float
        Paso espacial de diferenciacion.

    Returns
    -------
    NDArray[np.float64]
        Aproximacion de orden 4 de la derivada parcial respecto a ``y``.
    """
    return (
        -func(x, y + 2.0 * h)
        + 8.0 * func(x, y + h)
        - 8.0 * func(x, y - h)
        + func(x, y - 2.0 * h)
    ) / (12.0 * h)


def verify_kirsch_solution(
    a: float = 1.0,
    L: float = 4.0,
    E: float = 1.0,
    T: float = 1.0,
    nu: float = 0.3,
) -> Dict[str, float]:
    """Ejecuta la suite integral de 6 bloques de verificacion fisico-matematica.

    Verifica con ``assert``:
    1. Invariantes puntuales exactos (Kt = 3 en (0, a), compresion -1 en (a, 0)
       y compatibilidad en los vertices del agujero).
    2. Traccion nula sobre Gamma_hole (||sigma @ n||_inf < 1e-14).
    3. Simetria D2 sobre Gamma_{sym,x} y Gamma_{sym,y} (< 1e-15).
    4. Equilibrio elastostatico local div(sigma) = 0 y consistencia cinematica-
       constitutiva Hooke(epsilon(u)) == sigma por diferencias finitas de orden 4
       (< 1e-10).
    5. Equilibrio global de fuerzas por Teorema de la Divergencia sobre las 5
       fronteras mediante cuadratura de Gauss-Legendre de 64 nodos (< 1e-13).
    6. Independencia del tensor de esfuerzos respecto a nu y limite asintotico
       en campo lejano (r = 1e4).

    Returns
    -------
    dict[str, float]
        Metricas de error maximo medidas en cada prueba.
    """
    metrics: Dict[str, float] = {}

    # 1. Invariantes puntuales exactos en (0, a) y (a, 0)
    top_hole = kirsch_solution(0.0, a, a=a, E=E, T=T, nu=nu)
    right_hole = kirsch_solution(a, 0.0, a=a, E=E, T=T, nu=nu)

    kt_exact = float(top_hole["sigma_xx"] / T)
    comp_exact = float(right_hole["sigma_yy"] / T)
    metrics["kt_at_0_a"] = kt_exact
    metrics["err_kt"] = abs(kt_exact - 3.0)
    metrics["comp_at_a_0"] = comp_exact
    metrics["err_comp"] = abs(comp_exact - (-1.0))

    assert metrics["err_kt"] < 1e-14, f"Kt != 3: obtenido {kt_exact}"
    assert metrics["err_comp"] < 1e-14, f"sigma_yy(a,0)/T != -1: obtenido {comp_exact}"
    assert abs(float(top_hole["sigma_yy"])) < 1e-14
    assert abs(float(top_hole["sigma_xy"])) < 1e-14
    assert abs(float(right_hole["sigma_xx"])) < 1e-14
    assert abs(float(right_hole["sigma_xy"])) < 1e-14

    # 2. Traccion nula en Gamma_hole (vector normal saliente n = (-cos t, -sin t))
    th_hole = np.linspace(0.0, 0.5 * np.pi, 1001)
    xh, yh = a * np.cos(th_hole), a * np.sin(th_hole)
    tx_h, ty_h = kirsch_traction(xh, yh, -np.cos(th_hole), -np.sin(th_hole), a=a, T=T)
    metrics["max_hole_traction_err"] = float(max(np.max(np.abs(tx_h)), np.max(np.abs(ty_h))))
    assert metrics["max_hole_traction_err"] < 1e-14, (
        f"Traccion no nula en Gamma_hole: {metrics['max_hole_traction_err']}"
    )

    # 3. Simetria D2 en Gamma_{sym,x} (x=0) y Gamma_{sym,y} (y=0)
    ys = np.linspace(a, L, 1001)
    sol_sym_x = kirsch_solution(np.zeros_like(ys), ys, a=a, E=E, T=T, nu=nu)
    xs = np.linspace(a, L, 1001)
    sol_sym_y = kirsch_solution(xs, np.zeros_like(xs), a=a, E=E, T=T, nu=nu)

    metrics["max_sym_x_u_err"] = float(np.max(np.abs(sol_sym_x["u"])))
    metrics["max_sym_x_sxy_err"] = float(np.max(np.abs(sol_sym_x["sigma_xy"])))
    metrics["max_sym_y_v_err"] = float(np.max(np.abs(sol_sym_y["v"])))
    metrics["max_sym_y_sxy_err"] = float(np.max(np.abs(sol_sym_y["sigma_xy"])))

    assert metrics["max_sym_x_u_err"] < 1e-14
    assert metrics["max_sym_x_sxy_err"] < 1e-14
    assert metrics["max_sym_y_v_err"] < 1e-14
    assert metrics["max_sym_y_sxy_err"] < 1e-14

    # 4. Equilibrio local div(sigma) = 0 y consistencia Hooke(epsilon(u)) == sigma
    rng = np.random.default_rng(42)
    pts_x = rng.uniform(0.05 * a, L - 0.05 * a, size=600)
    pts_y = rng.uniform(0.05 * a, L - 0.05 * a, size=600)
    valid = np.hypot(pts_x, pts_y) >= 1.05 * a
    xi, yi = pts_x[valid], pts_y[valid]
    h = 1e-4 * a

    dsxx_dx = _fd4_partial_x(lambda px, py: kirsch_solution(px, py, a, E, T, nu)["sigma_xx"], xi, yi, h)
    dsxy_dy = _fd4_partial_y(lambda px, py: kirsch_solution(px, py, a, E, T, nu)["sigma_xy"], xi, yi, h)
    dsxy_dx = _fd4_partial_x(lambda px, py: kirsch_solution(px, py, a, E, T, nu)["sigma_xy"], xi, yi, h)
    dsyy_dy = _fd4_partial_y(lambda px, py: kirsch_solution(px, py, a, E, T, nu)["sigma_yy"], xi, yi, h)

    metrics["max_pde_eq_x_err"] = float(np.max(np.abs(dsxx_dx + dsxy_dy)))
    metrics["max_pde_eq_y_err"] = float(np.max(np.abs(dsxy_dx + dsyy_dy)))
    assert metrics["max_pde_eq_x_err"] < 1e-10
    assert metrics["max_pde_eq_y_err"] < 1e-10

    du_dx = _fd4_partial_x(lambda px, py: kirsch_solution(px, py, a, E, T, nu)["u"], xi, yi, h)
    du_dy = _fd4_partial_y(lambda px, py: kirsch_solution(px, py, a, E, T, nu)["u"], xi, yi, h)
    dv_dx = _fd4_partial_x(lambda px, py: kirsch_solution(px, py, a, E, T, nu)["v"], xi, yi, h)
    dv_dy = _fd4_partial_y(lambda px, py: kirsch_solution(px, py, a, E, T, nu)["v"], xi, yi, h)

    eps_xx = du_dx
    eps_yy = dv_dy
    eps_xy = 0.5 * (du_dy + dv_dx)

    coef = E / (1.0 - nu * nu)
    sxx_hooke = coef * (eps_xx + nu * eps_yy)
    syy_hooke = coef * (eps_yy + nu * eps_xx)
    sxy_hooke = (E / (1.0 + nu)) * eps_xy

    sol_i = kirsch_solution(xi, yi, a=a, E=E, T=T, nu=nu)
    metrics["max_hooke_consistency_err"] = float(
        max(
            np.max(np.abs(sxx_hooke - sol_i["sigma_xx"])),
            np.max(np.abs(syy_hooke - sol_i["sigma_yy"])),
            np.max(np.abs(sxy_hooke - sol_i["sigma_xy"])),
        )
    )
    assert metrics["max_hooke_consistency_err"] < 1e-10

    # 5. Equilibrio global de fuerzas: int_{dOmega} (sigma @ n) ds = 0 (Gauss-Legendre 64)
    gl_xi, gl_w = np.polynomial.legendre.leggauss(64)

    def _integrate_segment(t0: float, t1: float, x_fn, y_fn, nx_fn, ny_fn, ds_dt: float):
        """Integra la traccion de Cauchy (tx, ty) sobre un segmento de contorno con Gauss-Legendre 64.

        Parameters
        ----------
        t0, t1 : float
            Limites del parametro de curva ``t``.
        x_fn, y_fn, nx_fn, ny_fn : Callable
            Parametrizaciones de coordenadas y vector normal unitario saliente.
        ds_dt : float
            Factor jacobiano constante de longitud de arco ds/dt.

        Returns
        -------
        tuple[float, float]
            Componentes integradas de fuerza resultante (Fx, Fy) sobre el segmento.
        """
        mid = 0.5 * (t0 + t1)
        half = 0.5 * (t1 - t0)
        t = mid + half * gl_xi
        w = half * gl_w * ds_dt
        tx, ty = kirsch_traction(x_fn(t), y_fn(t), nx_fn(t), ny_fn(t), a=a, T=T)
        return float(np.sum(w * tx)), float(np.sum(w * ty))

    # 5 fronteras: Gamma_hole, Gamma_{sym,x}, Gamma_{sym,y}, Gamma_right, Gamma_top
    f_hole = _integrate_segment(
        0.0,
        0.5 * np.pi,
        lambda t: a * np.cos(t),
        lambda t: a * np.sin(t),
        lambda t: -np.cos(t),
        lambda t: -np.sin(t),
        ds_dt=a,
    )
    f_sym_x = _integrate_segment(
        a, L, lambda t: np.zeros_like(t), lambda t: t, lambda t: -np.ones_like(t), lambda t: np.zeros_like(t), ds_dt=1.0
    )
    f_sym_y = _integrate_segment(
        a, L, lambda t: t, lambda t: np.zeros_like(t), lambda t: np.zeros_like(t), lambda t: -np.ones_like(t), ds_dt=1.0
    )
    f_right = _integrate_segment(
        0.0, L, lambda t: np.full_like(t, L), lambda t: t, lambda t: np.ones_like(t), lambda t: np.zeros_like(t), ds_dt=1.0
    )
    f_top = _integrate_segment(
        0.0, L, lambda t: t, lambda t: np.full_like(t, L), lambda t: np.zeros_like(t), lambda t: np.ones_like(t), ds_dt=1.0
    )

    net_fx = sum(f[0] for f in (f_hole, f_sym_x, f_sym_y, f_right, f_top))
    net_fy = sum(f[1] for f in (f_hole, f_sym_x, f_sym_y, f_right, f_top))
    metrics["global_force_balance_fx"] = abs(net_fx)
    metrics["global_force_balance_fy"] = abs(net_fy)
    assert metrics["global_force_balance_fx"] < 1e-13
    assert metrics["global_force_balance_fy"] < 1e-13

    # 6. Independencia de sigma respecto a nu y limite asintotico (r -> inf)
    sol_nu_low = kirsch_solution(xi, yi, a=a, E=E, T=T, nu=0.1)
    sol_nu_high = kirsch_solution(xi, yi, a=a, E=E, T=T, nu=0.45)
    metrics["max_sigma_nu_diff"] = float(
        max(
            np.max(np.abs(sol_nu_low["sigma_xx"] - sol_nu_high["sigma_xx"])),
            np.max(np.abs(sol_nu_low["sigma_yy"] - sol_nu_high["sigma_yy"])),
            np.max(np.abs(sol_nu_low["sigma_xy"] - sol_nu_high["sigma_xy"])),
        )
    )
    metrics["max_u_nu_diff"] = float(np.max(np.abs(sol_nu_low["u"] - sol_nu_high["u"])))
    assert metrics["max_sigma_nu_diff"] == 0.0
    assert metrics["max_u_nu_diff"] > 1e-2

    r_far = 1e4 * a
    th_far = np.linspace(0.0, 0.5 * np.pi, 17)
    sol_far = kirsch_solution(r_far * np.cos(th_far), r_far * np.sin(th_far), a=a, E=E, T=T, nu=nu)
    metrics["far_field_err"] = float(
        max(
            np.max(np.abs(sol_far["sigma_xx"] - T)),
            np.max(np.abs(sol_far["sigma_yy"])),
            np.max(np.abs(sol_far["sigma_xy"])),
        )
    )
    assert metrics["far_field_err"] < 1e-7

    return metrics
