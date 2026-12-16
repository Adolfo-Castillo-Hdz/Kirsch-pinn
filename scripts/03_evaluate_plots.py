"""Evaluacion cuantitativa completa de la PINN de Kirsch y figuras a 300 DPI (Fase 5).

Carga el checkpoint entrenado ``outputs/checkpoints/pinn_kirsch_best.pt`` y el
ground truth ``data/kirsch_ground_truth.npz`` (o lo calcula analiticamente si
no existe), evalua en lotes (chunked) para eficiencia de memoria:
1. Errores relativos L2, RMSE, MAE y L_inf en u, v, sigma_xx, sigma_yy, sigma_xy, sigma_vm.
2. Convergencia exacta de Kt = sigma_xx(0, a) / T -> 3 y compresion sigma_yy(a, 0) / T -> -1.
3. Perfil circunferencial sigma_tt(theta) y traccion residual ||sigma @ n|| en Gamma_hole.
4. Mapa espacial y estadisticas del residuo de equilibrio ||div(sigma)||_2.
5. Equilibrio global de fuerzas int_{dOmega} (sigma @ n) ds (Gauss-Legendre 64).

Exporta:
- ``outputs/checkpoints/evaluation_metrics.json`` y ``evaluation_summary.csv``
- 4 figuras en ``outputs/figures/`` (PNG 300 DPI + PDF vectorial):
  ``eval_stress_comparison``, ``eval_displacement_vonmises``,
  ``eval_hole_and_radial_profiles``, ``eval_pde_residual_map``.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytical import kirsch_solution
from src.model import KirschPINN
from src.physics import compute_pde_residuals, compute_strain_and_stress


def load_checkpoint(ckpt_path: pathlib.Path, device: torch.device) -> Dict[str, Any]:
    """Carga un checkpoint PyTorch manejando compatibilidad de ``weights_only``.

    Parameters
    ----------
    ckpt_path : pathlib.Path
        Ruta al archivo ``pinn_kirsch_best.pt``.
    device : torch.device
        Dispositivo donde mapear los tensores serializados.

    Returns
    -------
    dict[str, Any]
        Diccionario del checkpoint (``model_state_dict``, ``config``, ``dtype``, etc.).
    """
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


def predict_fields_chunked(
    model: torch.nn.Module,
    x_np: np.ndarray,
    y_np: np.ndarray,
    E: float = 1.0,
    nu: float = 0.3,
    compute_residuals: bool = False,
    batch_size: int = 4096,
) -> Dict[str, np.ndarray]:
    """Evalua desplazamientos, esfuerzos y (opcionalmente) residuos PDE en lotes.

    Divide la malla de evaluacion en bloques de tamano ``batch_size`` para controlar
    el pico de memoria del grafo autograd y convierte las salidas a ``np.float64``.

    Parameters
    ----------
    model : torch.nn.Module
        Instancia entrenada de ``KirschPINN``.
    x_np, y_np : np.ndarray
        Vectores 1D de coordenadas fisicas adimensionales de longitud ``N``.
    E, nu : float
        Constantes elasticas adimensionales.
    compute_residuals : bool, default=False
        Si es ``True``, calcula tambien las derivadas segundas ``res_x`` y ``res_y``.
    batch_size : int, default=4096
        Tamano de lote para inferencia por bloques.

    Returns
    -------
    dict[str, np.ndarray]
        Campos predichos 1D en ``float64`` (``u, v, sigma_xx, sigma_yy, sigma_xy,
        sigma_vm`` y opcionalmente ``res_x, res_y``).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.eval()

    n = x_np.size
    keys = ["u", "v", "sigma_xx", "sigma_yy", "sigma_xy", "sigma_vm"]
    if compute_residuals:
        keys.extend(["res_x", "res_y"])
    out_lists: Dict[str, list[np.ndarray]] = {k: [] for k in keys}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xy = torch.tensor(
            np.column_stack([x_np[start:end], y_np[start:end]]),
            dtype=dtype,
            device=device,
        )
        if compute_residuals:
            res = compute_pde_residuals(model, xy, E=E, nu=nu)
        else:
            x_t = xy[:, 0:1].detach().clone().requires_grad_(True)
            y_t = xy[:, 1:2].detach().clone().requires_grad_(True)
            uv = model(torch.cat([x_t, y_t], dim=1))
            res = compute_strain_and_stress(uv[:, 0:1], uv[:, 1:2], x_t, y_t, E=E, nu=nu)
            res["u"], res["v"] = uv[:, 0:1], uv[:, 1:2]

        for k in keys:
            out_lists[k].append(res[k].detach().cpu().numpy().reshape(-1).astype(np.float64))

    return {k: np.concatenate(v, axis=0) for k, v in out_lists.items()}


def compute_error_metrics(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    """Calcula error relativo L2, RMSE, MAE y L_inf entre prediccion y referencia.

    Parameters
    ----------
    pred, true : np.ndarray
        Arreglos 1D comparables con la prediccion PINN y la solucion analitica exacta.

    Returns
    -------
    dict[str, float]
        Metricas ``rel_l2``, ``rel_l2_pct``, ``rmse``, ``mae`` y ``max_abs``.
    """
    diff = pred - true
    l2_true = float(np.linalg.norm(true))
    l2_err = float(np.linalg.norm(diff))
    return {
        "rel_l2": l2_err / l2_true if l2_true > 0.0 else float("nan"),
        "rel_l2_pct": (100.0 * l2_err / l2_true) if l2_true > 0.0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "mae": float(np.mean(np.abs(diff))),
        "max_abs": float(np.max(np.abs(diff))),
    }


def compute_global_force_balance_pinn(
    model: torch.nn.Module, a: float, L: float, E: float, nu: float
) -> Tuple[float, float]:
    """Integra int_{dOmega} (sigma_PINN @ n) ds en las 5 fronteras (Gauss-Legendre 64).

    Por el Teorema de la Divergencia, un campo en equilibrio elastostatico exacto
    anula la resultante neta de fuerzas (|Fx|, |Fy|) sobre la frontera cerrada.

    Parameters
    ----------
    model : torch.nn.Module
        Instancia entrenada de ``KirschPINN``.
    a, L, E, nu : float
        Parametros geometricos y elasticos adimensionales.

    Returns
    -------
    tuple[float, float]
        Magnitudes absolutas de desequilibrio global ``(|Fx|, |Fy|)``.
    """
    gl_xi, gl_w = np.polynomial.legendre.leggauss(64)

    def _int_seg(t0, t1, x_fn, y_fn, nx_fn, ny_fn, ds_dt):
        """Integra la traccion predicha por la PINN sobre un segmento parametrizado."""
        mid, half = 0.5 * (t0 + t1), 0.5 * (t1 - t0)
        t = mid + half * gl_xi
        w = half * gl_w * ds_dt
        x, y = x_fn(t), y_fn(t)
        nx, ny = nx_fn(t), ny_fn(t)
        f = predict_fields_chunked(model, x, y, E=E, nu=nu, compute_residuals=False)
        tx = f["sigma_xx"] * nx + f["sigma_xy"] * ny
        ty = f["sigma_xy"] * nx + f["sigma_yy"] * ny
        return float(np.sum(w * tx)), float(np.sum(w * ty))

    segs = [
        _int_seg(0.0, 0.5 * np.pi, lambda t: a * np.cos(t), lambda t: a * np.sin(t), lambda t: -np.cos(t), lambda t: -np.sin(t), a),
        _int_seg(a, L, lambda t: np.zeros_like(t), lambda t: t, lambda t: -np.ones_like(t), lambda t: np.zeros_like(t), 1.0),
        _int_seg(a, L, lambda t: t, lambda t: np.zeros_like(t), lambda t: np.zeros_like(t), lambda t: -np.ones_like(t), 1.0),
        _int_seg(0.0, L, lambda t: np.full_like(t, L), lambda t: t, lambda t: np.ones_like(t), lambda t: np.zeros_like(t), 1.0),
        _int_seg(0.0, L, lambda t: t, lambda t: np.full_like(t, L), lambda t: np.zeros_like(t), lambda t: np.ones_like(t), 1.0),
    ]
    return abs(sum(s[0] for s in segs)), abs(sum(s[1] for s in segs))


def _draw_hole_patch(ax: plt.Axes, a: float) -> None:
    """Superpone el cuarto de agujero circular y su contorno en un eje Matplotlib.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Eje destino.
    a : float
        Radio adimensional del agujero.
    """
    th = np.linspace(0.0, 0.5 * np.pi, 200)
    ax.fill(np.concatenate(([0.0], a * np.cos(th), [0.0])), np.concatenate(([0.0], a * np.sin(th), [0.0])), color="#f2f4f8", zorder=3)
    ax.plot(a * np.cos(th), a * np.sin(th), color="#111827", lw=1.4, zorder=4)


def _plot_comparison_grid(
    X: np.ndarray,
    Y: np.ndarray,
    gt_2d: Dict[str, np.ndarray],
    pred_2d: Dict[str, np.ndarray],
    field_specs,
    a: float,
    L: float,
    suptitle: str,
    out_stem: pathlib.Path,
) -> None:
    """Genera matriz 3x3: Exacta (Kirsch) | PINN | Error absoluto (PNG 300 DPI + PDF).

    Parameters
    ----------
    X, Y : np.ndarray
        Mallas 2D de coordenadas cartesianas ``(eval_grid_n, eval_grid_n)``.
    gt_2d, pred_2d : dict[str, np.ndarray]
        Diccionarios con campos 2D exactos y predichos (con NaN dentro del agujero).
    field_specs : Sequence[tuple[str, str, str]]
        Tripletas ``(clave, etiqueta_latex, colormap)`` para las 3 filas del panel.
    a, L : float
        Radio del agujero y semilado adimensionales.
    suptitle : str
        Titulo global de la figura.
    out_stem : pathlib.Path
        Ruta base sin extension para exportar ``.png`` y ``.pdf``.
    """
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 11.8), constrained_layout=True)
    for row_idx, (key, label, cmap) in enumerate(field_specs):
        Z_gt = gt_2d[key]
        Z_pr = pred_2d[key]
        Z_err = np.abs(Z_pr - Z_gt)

        vmin = float(min(np.nanmin(Z_gt), np.nanmin(Z_pr)))
        vmax = float(max(np.nanmax(Z_gt), np.nanmax(Z_pr)))
        levels = np.linspace(vmin, vmax, 32)

        for col_idx, (Z, col_title, cm, lv) in enumerate([
            (Z_gt, f"Exacta — {label}", cmap, levels),
            (Z_pr, f"PINN — {label}", cmap, levels),
            (Z_err, f"Error abs. — {label}", "inferno", 32),
        ]):
            ax = axes[row_idx, col_idx]
            cf = ax.contourf(X, Y, Z, levels=lv, cmap=cm)
            _draw_hole_patch(ax, a)
            fig.colorbar(cf, ax=ax, shrink=0.88)
            ax.set_title(col_title, fontsize=10.5)
            ax.set_xlabel(r"$\tilde{x}$")
            ax.set_ylabel(r"$\tilde{y}$")
            ax.set_aspect("equal")
            ax.set_xlim(0.0, L)
            ax.set_ylim(0.0, L)

    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def evaluate_and_plot(
    ckpt_path: pathlib.Path,
    gt_path: pathlib.Path,
    fig_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    """Ejecuta toda la validacion cuantitativa de Fase 5 y exporta metricas y figuras.

    Parameters
    ----------
    ckpt_path : pathlib.Path
        Ruta al checkpoint entrenado ``pinn_kirsch_best.pt``.
    gt_path : pathlib.Path
        Ruta al archivo de referencia ``kirsch_ground_truth.npz`` (opcional; si no
        existe se recalcula analiticamente sobre la malla de configuracion).
    fig_dir : pathlib.Path
        Directorio donde exportar las 4 figuras de validacion (PNG 300 DPI + PDF).
    out_dir : pathlib.Path
        Directorio donde exportar ``evaluation_metrics.json`` y ``evaluation_summary.csv``.

    Returns
    -------
    dict[str, Any]
        Resumen completo de metricas puntuales, globales, residuales y de equilibrio.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(ckpt_path, device=device)
    cfg = ckpt["config"]
    phys = cfg["physics"]
    mod_cfg = cfg["model"]

    a = float(phys["a_tilde"])
    L = float(phys["L_tilde"])
    E = float(phys["E_tilde"])
    T = float(phys["T_tilde"])
    nu = float(phys["nu"])
    dtype = torch.float64 if "64" in str(ckpt.get("dtype", "float32")) else torch.float32

    model = KirschPINN(
        hidden_layers=int(mod_cfg["hidden_layers"]),
        hidden_units=int(mod_cfg["hidden_units"]),
        activation=str(mod_cfg["activation"]),
        x_min=(0.0, 0.0),
        x_max=(L, L),
    ).to(device=device, dtype=dtype)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Cargar ground truth o construirlo analiticamente
    if gt_path.exists():
        gt = dict(np.load(gt_path))
        X, Y, mask = gt["X"], gt["Y"], gt["mask"]
        x_valid, y_valid = gt["x_valid"], gt["y_valid"]
        gt_valid = {k: gt[f"{k}_valid"] for k in ["u", "v", "sigma_xx", "sigma_yy", "sigma_xy", "sigma_vm"]}
        gt_2d = {k: gt[k] for k in ["u", "v", "sigma_xx", "sigma_yy", "sigma_xy", "sigma_vm"]}
    else:
        n_grid = int(cfg["sampling"]["eval_grid_n"])
        x1 = np.linspace(0.0, L, n_grid, dtype=np.float64)
        X, Y = np.meshgrid(x1, x1, indexing="xy")
        mask = np.hypot(X, Y) >= (a - 1e-12)
        x_valid, y_valid = X[mask], Y[mask]
        sol = kirsch_solution(x_valid, y_valid, a=a, E=E, T=T, nu=nu)
        gt_valid = {k: sol[k] for k in ["u", "v", "sigma_xx", "sigma_yy", "sigma_xy", "sigma_vm"]}
        gt_2d = {}
        for k in gt_valid:
            arr = np.full(X.shape, np.nan, dtype=np.float64)
            arr[mask] = gt_valid[k]
            gt_2d[k] = arr

    # Prediccion PINN sobre toda la malla valida (con residuos PDE)
    pred_valid = predict_fields_chunked(model, x_valid, y_valid, E=E, nu=nu, compute_residuals=True)
    pred_2d: Dict[str, np.ndarray] = {}
    for k in ["u", "v", "sigma_xx", "sigma_yy", "sigma_xy", "sigma_vm"]:
        arr = np.full(X.shape, np.nan, dtype=np.float64)
        arr[mask] = pred_valid[k]
        pred_2d[k] = arr

    res_norm_valid = np.hypot(pred_valid["res_x"], pred_valid["res_y"])
    res_norm_2d = np.full(X.shape, np.nan, dtype=np.float64)
    res_norm_2d[mask] = res_norm_valid

    # Metricas de campo
    field_metrics = {
        k: compute_error_metrics(pred_valid[k], gt_valid[k])
        for k in ["u", "v", "sigma_xx", "sigma_yy", "sigma_xy", "sigma_vm"]
    }

    # Evaluacion exacta sobre Gamma_hole (incluyendo (1,0) y (0,1))
    th_hole = np.linspace(0.0, 0.5 * np.pi, 501, dtype=np.float64)
    xh, yh = a * np.cos(th_hole), a * np.sin(th_hole)
    gt_hole = kirsch_solution(xh, yh, a=a, E=E, T=T, nu=nu)
    pr_hole = predict_fields_chunked(model, xh, yh, E=E, nu=nu, compute_residuals=False)

    c, s = np.cos(th_hole), np.sin(th_hole)
    # Esfuerzo circunferencial sigma_tt = sigma_xx*sin^2 + sigma_yy*cos^2 - 2*sigma_xy*sin*cos
    pr_stt_hole = pr_hole["sigma_xx"] * s * s + pr_hole["sigma_yy"] * c * c - 2.0 * pr_hole["sigma_xy"] * s * c
    # Traccion residual en agujero libre: t = sigma @ (-cos, -sin)
    tx_hole = pr_hole["sigma_xx"] * (-c) + pr_hole["sigma_xy"] * (-s)
    ty_hole = pr_hole["sigma_xy"] * (-c) + pr_hole["sigma_yy"] * (-s)
    t_hole_norm = np.hypot(tx_hole, ty_hole)

    kt_pred = float(pr_hole["sigma_xx"][-1] / T)
    comp_pred = float(pr_hole["sigma_yy"][0] / T)
    hole_stt_metrics = compute_error_metrics(pr_stt_hole, gt_hole["sigma_tt"])

    # Perfiles radiales en Gamma_{sym,x} y Gamma_{sym,y}
    r_axis = np.linspace(a, L, 401, dtype=np.float64)
    gt_sx = kirsch_solution(np.zeros_like(r_axis), r_axis, a=a, E=E, T=T, nu=nu)
    gt_sy = kirsch_solution(r_axis, np.zeros_like(r_axis), a=a, E=E, T=T, nu=nu)
    pr_sx = predict_fields_chunked(model, np.zeros_like(r_axis), r_axis, E=E, nu=nu, compute_residuals=False)
    pr_sy = predict_fields_chunked(model, r_axis, np.zeros_like(r_axis), E=E, nu=nu, compute_residuals=False)

    # Balance global de fuerzas
    fx_bal, fy_bal = compute_global_force_balance_pinn(model, a=a, L=L, E=E, nu=nu)

    summary = {
        "kt_exact": 3.0,
        "kt_pred": kt_pred,
        "kt_abs_err": abs(kt_pred - 3.0),
        "kt_rel_err_pct": 100.0 * abs(kt_pred - 3.0) / 3.0,
        "comp_exact": -1.0,
        "comp_pred": comp_pred,
        "comp_abs_err": abs(comp_pred - (-1.0)),
        "hole_sigma_tt": hole_stt_metrics,
        "hole_traction_rms": float(np.sqrt(np.mean(t_hole_norm ** 2))),
        "hole_traction_max": float(np.max(t_hole_norm)),
        "pde_residual_rms": float(np.sqrt(np.mean(res_norm_valid ** 2))),
        "pde_residual_median": float(np.median(res_norm_valid)),
        "pde_residual_p95": float(np.percentile(res_norm_valid, 95)),
        "pde_residual_max": float(np.max(res_norm_valid)),
        "global_force_balance_fx": fx_bal,
        "global_force_balance_fy": fy_bal,
        "fields": field_metrics,
    }

    # Guardar metricas JSON y CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with (out_dir / "evaluation_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "rel_l2", "rel_l2_pct", "rmse", "mae", "max_abs"])
        for fld, m in field_metrics.items():
            w.writerow([fld, f"{m['rel_l2']:.6e}", f"{m['rel_l2_pct']:.4f}", f"{m['rmse']:.6e}", f"{m['mae']:.6e}", f"{m['max_abs']:.6e}"])

    # --- Figuras a 300 DPI ---
    plt.rcParams.update({"font.size": 10, "savefig.dpi": 300})

    _plot_comparison_grid(
        X, Y, gt_2d, pred_2d,
        [
            ("sigma_xx", r"$\tilde{\sigma}_{xx}$", "RdBu_r"),
            ("sigma_yy", r"$\tilde{\sigma}_{yy}$", "RdBu_r"),
            ("sigma_xy", r"$\tilde{\sigma}_{xy}$", "coolwarm"),
        ],
        a=a, L=L,
        suptitle="Fase 5 — Validación de campos tensoriales de esfuerzo: Exacta (Kirsch) vs. PINN",
        out_stem=fig_dir / "eval_stress_comparison",
    )

    _plot_comparison_grid(
        X, Y, gt_2d, pred_2d,
        [
            ("u", r"$\tilde{u}$", "plasma"),
            ("v", r"$\tilde{v}$", "coolwarm"),
            ("sigma_vm", r"$\tilde{\sigma}_{\mathrm{vM}}$", "viridis"),
        ],
        a=a, L=L,
        suptitle="Fase 5 — Validación de desplazamientos y esfuerzo equivalente de von Mises",
        out_stem=fig_dir / "eval_displacement_vonmises",
    )

    # Figura 3: Perfiles en Gamma_hole y decaimiento radial
    fig3, (ax_h, ax_r) = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
    th_deg = np.rad2deg(th_hole)
    ax_h.plot(th_deg, gt_hole["sigma_tt"], color="#111827", lw=2.3, label="Exacta (Kirsch)")
    ax_h.plot(th_deg, pr_stt_hole, "--", color="#dc2626", lw=2.0, label=f"PINN ($K_t={kt_pred:.4f}$)")
    ax_h.axhline(0.0, color="#6b7280", ls=":", lw=1.0)
    ax_h.scatter([0.0, 90.0], [comp_pred, kt_pred], color="#dc2626", s=45, zorder=5)
    ax_h.set_title(r"Esfuerzo circunferencial $\tilde{\sigma}_{\theta\theta}$ en $\Gamma_{\mathrm{hole}}$")
    ax_h.set_xlabel(r"Ángulo polar $\theta$ [grados]")
    ax_h.set_ylabel(r"$\tilde{\sigma}_{\theta\theta} / T$")
    ax_h.grid(True, alpha=0.3)
    ax_h.legend(loc="upper left")

    ax_r.plot(r_axis, gt_sx["sigma_xx"], color="#111827", lw=2.2, label=r"Exacta $\tilde{\sigma}_{xx}(0,\tilde{y})$")
    ax_r.plot(r_axis, pr_sx["sigma_xx"], "--", color="#dc2626", lw=2.0, label=r"PINN $\tilde{\sigma}_{xx}(0,\tilde{y})$")
    ax_r.plot(r_axis, gt_sy["sigma_xx"], color="#1e3a8a", lw=2.2, label=r"Exacta $\tilde{\sigma}_{xx}(\tilde{x},0)$")
    ax_r.plot(r_axis, pr_sy["sigma_xx"], "--", color="#38bdf8", lw=2.0, label=r"PINN $\tilde{\sigma}_{xx}(\tilde{x},0)$")
    ax_r.axhline(1.0, color="#6b7280", ls=":", lw=1.0)
    ax_r.set_title("Decaimiento radial en ejes de simetría")
    ax_r.set_xlabel(r"Distancia radial $\tilde{r} = r/a$")
    ax_r.set_ylabel(r"$\tilde{\sigma}_{xx} / T$")
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(loc="upper right", fontsize=8.5)

    fig3.suptitle(rf"Fase 5 — Perfiles críticos ($K_t^{{\mathrm{{PINN}}}} = {kt_pred:.4f}$, error rel. ${summary['kt_rel_err_pct']:.2f}\%$)", fontsize=12.5, fontweight="bold")
    fig3.savefig(fig_dir / "eval_hole_and_radial_profiles.png", dpi=300, bbox_inches="tight")
    fig3.savefig(fig_dir / "eval_hole_and_radial_profiles.pdf", bbox_inches="tight")
    plt.close(fig3)

    # Figura 4: Mapa espacial e histograma del residuo de equilibrio
    fig4, (ax_m, ax_hist) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)
    log_res_2d = np.log10(np.maximum(res_norm_2d, 1e-12))
    cf = ax_m.contourf(X, Y, log_res_2d, levels=32, cmap="magma")
    _draw_hole_patch(ax_m, a)
    cb = fig4.colorbar(cf, ax=ax_m, shrink=0.9)
    cb.ax.set_ylabel(r"$\log_{10}\|\tilde{\nabla}\cdot\tilde{\boldsymbol{\sigma}}^{\mathrm{PINN}}\|_2$")
    ax_m.set_title("Mapa espacial del residuo elastostático")
    ax_m.set_xlabel(r"$\tilde{x}$")
    ax_m.set_ylabel(r"$\tilde{y}$")
    ax_m.set_aspect("equal")
    ax_m.set_xlim(0.0, L)
    ax_m.set_ylim(0.0, L)

    log_res_v = np.log10(np.maximum(res_norm_valid, 1e-12))
    ax_hist.hist(log_res_v, bins=45, color="#7c3aed", alpha=0.8, edgecolor="white")
    ax_hist.axvline(np.log10(max(summary["pde_residual_median"], 1e-12)), color="#111827", ls="--", lw=1.5, label=f"Mediana: {summary['pde_residual_median']:.2e}")
    ax_hist.axvline(np.log10(max(summary["pde_residual_rms"], 1e-12)), color="#dc2626", ls="-.", lw=1.5, label=f"RMS: {summary['pde_residual_rms']:.2e}")
    ax_hist.axvline(np.log10(max(summary["pde_residual_p95"], 1e-12)), color="#f59e0b", ls=":", lw=1.6, label=f"P95: {summary['pde_residual_p95']:.2e}")
    ax_hist.set_title("Distribución del residuo de equilibrio en $\\tilde{\\Omega}$")
    ax_hist.set_xlabel(r"$\log_{10}\|\tilde{\nabla}\cdot\tilde{\boldsymbol{\sigma}}^{\mathrm{PINN}}\|_2$")
    ax_hist.set_ylabel("Frecuencia (puntos de malla)")
    ax_hist.grid(True, alpha=0.25)
    ax_hist.legend(loc="upper left")

    fig4.suptitle("Fase 5 — Análisis del error residual de equilibrio elastostático", fontsize=12.5, fontweight="bold")
    fig4.savefig(fig_dir / "eval_pde_residual_map.png", dpi=300, bbox_inches="tight")
    fig4.savefig(fig_dir / "eval_pde_residual_map.pdf", bbox_inches="tight")
    plt.close(fig4)

    return summary


def main() -> None:
    """Punto de entrada CLI para ejecutar la validacion cuantitativa y figuras de Fase 5."""
    parser = argparse.ArgumentParser(description="Evaluacion cuantitativa y figuras a 300 DPI (Fase 5).")
    parser.add_argument("--checkpoint", type=pathlib.Path, default=PROJECT_ROOT / "outputs" / "checkpoints" / "pinn_kirsch_best.pt")
    parser.add_argument("--gt", type=pathlib.Path, default=PROJECT_ROOT / "data" / "kirsch_ground_truth.npz")
    parser.add_argument("--figures-dir", type=pathlib.Path, default=PROJECT_ROOT / "outputs" / "figures")
    parser.add_argument("--out-dir", type=pathlib.Path, default=PROJECT_ROOT / "outputs" / "checkpoints")
    args = parser.parse_args()

    summary = evaluate_and_plot(args.checkpoint, args.gt, args.figures_dir, args.out_dir)
    print("=== Fase 5: Resumen de Validacion Cuantitativa ===")
    print(f"  Kt predicho      : {summary['kt_pred']:.6f} (exacto: 3.000000, error rel: {summary['kt_rel_err_pct']:.3f}%)")
    print(f"  sigma_yy(1,0)    : {summary['comp_pred']:.6f} (exacto: -1.000000)")
    print(f"  Residuo PDE RMS  : {summary['pde_residual_rms']:.3e} | Max: {summary['pde_residual_max']:.3e}")
    print(f"  Balance global F : Fx={summary['global_force_balance_fx']:.3e}, Fy={summary['global_force_balance_fy']:.3e}")
    for fld, m in summary["fields"].items():
        print(f"  L2 rel ({fld:<8s}): {m['rel_l2_pct']:6.3f}% | RMSE={m['rmse']:.3e} | Max={m['max_abs']:.3e}")


if __name__ == "__main__":
    main()
