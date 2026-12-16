"""Generador del ground truth analitico de Kirsch y figuras de diagnostico (Fase 2).

Lee los parametros adimensionales congelados en ``configs/default.yaml``,
ejecuta la suite completa de verificacion fisico-matematica de ``src/analytical.py``,
construye la malla 2D (200x200) + arreglos 1D de puntos validos + perfiles de
frontera en precision ``float64``, exporta ``data/kirsch_ground_truth.npz`` y
genera las 3 figuras de diagnostico en ``outputs/figures/`` (PNG 300 DPI + PDF).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Permitir ejecucion directa desde cualquier directorio de trabajo
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytical import kirsch_solution, kirsch_traction, verify_kirsch_solution


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Lector de respaldo en biblioteca estandar para ``configs/default.yaml``.

    Se usa unicamente cuando PyYAML no esta instalado en el entorno local. Soporta
    diccionarios anidados por indentacion, cadenas entre comillas dobles, enteros
    y flotantes (incluyendo notacion cientifica).

    Parameters
    ----------
    text : str
        Contenido crudo del archivo YAML.

    Returns
    -------
    dict[str, Any]
        Diccionario jerarquico con la configuracion parseada.
    """
    root_dict: Dict[str, Any] = {}
    stack = [(-1, root_dict)]
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        in_quote = False
        cleaned = []
        for ch in raw_line:
            if ch == '"':
                in_quote = not in_quote
            if ch == "#" and not in_quote:
                break
            cleaned.append(ch)
        line = "".join(cleaned).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, val = line.strip().partition(":")
        if sep != ":":
            raise ValueError(f"Sintaxis YAML invalida en linea {lineno}: {raw_line}")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        val = val.strip()
        if val == "":
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            if val.startswith('"') and val.endswith('"'):
                parsed: Any = val[1:-1]
            elif re.fullmatch(r"[+-]?\d+", val):
                parsed = int(val)
            else:
                parsed = float(val)
            parent[key] = parsed
    return root_dict


def load_config(config_path: pathlib.Path) -> Dict[str, Any]:
    """Carga ``configs/default.yaml`` usando PyYAML si existe o lector estandar.

    Parameters
    ----------
    config_path : pathlib.Path
        Ruta al archivo de configuracion YAML del proyecto.

    Returns
    -------
    dict[str, Any]
        Diccionario con secciones ``seed``, ``physics``, ``sampling``, ``model`` y ``training``.
    """
    raw_text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(raw_text)
    except ImportError:
        return _parse_simple_yaml(raw_text)


def build_ground_truth_dataset(cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Construye la malla 2D enmascarada, arreglos 1D validos y perfiles exactos.

    Evalua ``src.analytical.kirsch_solution`` en precision ``float64`` sobre los
    puntos validos (r >= a) de la malla uniforme ``eval_grid_n x eval_grid_n`` y
    genera perfiles analiticos sobre ``Gamma_hole``, ``Gamma_{sym,x}``,
    ``Gamma_{sym,y}``, ``Gamma_right`` y ``Gamma_top``.

    Parameters
    ----------
    cfg : dict[str, Any]
        Configuracion fisica y de muestreo cargada desde YAML.

    Returns
    -------
    dict[str, np.ndarray]
        Diccionario listo para serializarse en ``data/kirsch_ground_truth.npz``.
    """
    phys = cfg["physics"]
    samp = cfg["sampling"]

    a = float(phys["a_tilde"])
    L = float(phys["L_tilde"])
    E = float(phys["E_tilde"])
    T = float(phys["T_tilde"])
    nu = float(phys["nu"])
    n_grid = int(samp["eval_grid_n"])

    # Malla cartesiana uniforme en [0, L]^2
    x_1d = np.linspace(0.0, L, n_grid, dtype=np.float64)
    y_1d = np.linspace(0.0, L, n_grid, dtype=np.float64)
    X, Y = np.meshgrid(x_1d, y_1d, indexing="xy")
    R = np.hypot(X, Y)
    mask = R >= (a - 1e-12)

    x_valid = X[mask]
    y_valid = Y[mask]
    sol_valid = kirsch_solution(x_valid, y_valid, a=a, E=E, T=T, nu=nu)

    field_names = [
        "u",
        "v",
        "u_r",
        "u_t",
        "sigma_xx",
        "sigma_yy",
        "sigma_xy",
        "sigma_vm",
        "sigma_rr",
        "sigma_tt",
        "sigma_rt",
    ]
    dataset: Dict[str, np.ndarray] = {
        # Metadatos fisicos
        "a_tilde": np.array(a, dtype=np.float64),
        "L_tilde": np.array(L, dtype=np.float64),
        "E_tilde": np.array(E, dtype=np.float64),
        "T_tilde": np.array(T, dtype=np.float64),
        "nu": np.array(nu, dtype=np.float64),
        "eval_grid_n": np.array(n_grid, dtype=np.int64),
        # Malla 2D y mascara del dominio fisico r >= a
        "X": X,
        "Y": Y,
        "mask": mask,
        # Puntos validos vectorizados 1D para evaluacion L2
        "x_valid": x_valid,
        "y_valid": y_valid,
    }

    for name in field_names:
        grid_2d = np.full(X.shape, np.nan, dtype=np.float64)
        grid_2d[mask] = sol_valid[name]
        dataset[name] = grid_2d
        dataset[f"{name}_valid"] = sol_valid[name]

    # Perfiles exactos de referencia sobre Gamma_hole, Gamma_{sym,x}, Gamma_{sym,y}
    theta_hole = np.linspace(0.0, 0.5 * np.pi, 501, dtype=np.float64)
    x_hole = a * np.cos(theta_hole)
    y_hole = a * np.sin(theta_hole)
    sol_hole = kirsch_solution(x_hole, y_hole, a=a, E=E, T=T, nu=nu)
    dataset["hole_theta"] = theta_hole
    dataset["hole_x"] = x_hole
    dataset["hole_y"] = y_hole
    dataset["hole_sigma_tt"] = sol_hole["sigma_tt"]
    dataset["hole_sigma_xx"] = sol_hole["sigma_xx"]
    dataset["hole_sigma_yy"] = sol_hole["sigma_yy"]
    dataset["hole_sigma_vm"] = sol_hole["sigma_vm"]

    r_axis = np.linspace(a, L, 401, dtype=np.float64)
    sol_sym_x = kirsch_solution(np.zeros_like(r_axis), r_axis, a=a, E=E, T=T, nu=nu)
    sol_sym_y = kirsch_solution(r_axis, np.zeros_like(r_axis), a=a, E=E, T=T, nu=nu)
    dataset["axis_r"] = r_axis
    dataset["sym_x_sigma_xx"] = sol_sym_x["sigma_xx"]
    dataset["sym_x_sigma_yy"] = sol_sym_x["sigma_yy"]
    dataset["sym_y_sigma_xx"] = sol_sym_y["sigma_xx"]
    dataset["sym_y_sigma_yy"] = sol_sym_y["sigma_yy"]

    # Tracciones exactas en fronteras exteriores Gamma_right y Gamma_top
    coord_outer = np.linspace(0.0, L, 401, dtype=np.float64)
    tx_r, ty_r = kirsch_traction(
        np.full_like(coord_outer, L), coord_outer, np.ones_like(coord_outer), np.zeros_like(coord_outer), a=a, T=T
    )
    tx_t, ty_t = kirsch_traction(
        coord_outer, np.full_like(coord_outer, L), np.zeros_like(coord_outer), np.ones_like(coord_outer), a=a, T=T
    )
    dataset["outer_coord"] = coord_outer
    dataset["right_tx"] = tx_r
    dataset["right_ty"] = ty_r
    dataset["top_tx"] = tx_t
    dataset["top_ty"] = ty_t

    return dataset


def _draw_hole_patch(ax: plt.Axes, a: float) -> None:
    """Dibuja el cuarto de agujero circular y su borde sobre un eje Matplotlib.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Eje destino donde se superpone la mascara geometrica del agujero.
    a : float
        Radio adimensional del agujero circular.
    """
    th = np.linspace(0.0, 0.5 * np.pi, 200)
    ax.fill(
        np.concatenate(([0.0], a * np.cos(th), [0.0])),
        np.concatenate(([0.0], a * np.sin(th), [0.0])),
        color="#f2f4f8",
        zorder=3,
    )
    ax.plot(a * np.cos(th), a * np.sin(th), color="#111827", linewidth=1.6, zorder=4)


def save_diagnostic_figures(dataset: Dict[str, np.ndarray], fig_dir: pathlib.Path) -> None:
    """Genera y guarda las 3 figuras de diagnostico de Fase 2 (PNG 300 DPI + PDF).

    Exporta: ``gt_stress_fields``, ``gt_displacement_fields`` y
    ``gt_analytical_profiles`` en ``fig_dir``.

    Parameters
    ----------
    dataset : dict[str, np.ndarray]
        Conjunto de campos exactos devuelto por ``build_ground_truth_dataset``.
    fig_dir : pathlib.Path
        Directorio de salida para las figuras.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )

    X = dataset["X"]
    Y = dataset["Y"]
    a = float(dataset["a_tilde"])
    L = float(dataset["L_tilde"])
    nu = float(dataset["nu"])

    # --- Figura 1: Panel 2x2 de esfuerzos cartesianos y von Mises ---
    fig1, axes1 = plt.subplots(2, 2, figsize=(11.5, 9.8), constrained_layout=True)
    stress_specs = [
        ("sigma_xx", r"$\tilde{\sigma}_{xx}$ (tracción longitudinal)", "RdBu_r"),
        ("sigma_yy", r"$\tilde{\sigma}_{yy}$ (esfuerzo transversal)", "RdBu_r"),
        ("sigma_xy", r"$\tilde{\sigma}_{xy}$ (esfuerzo cortante)", "coolwarm"),
        ("sigma_vm", r"$\tilde{\sigma}_{\mathrm{vM}}$ (von Mises)", "viridis"),
    ]
    for ax, (key, title, cmap) in zip(axes1.flat, stress_specs):
        Z = dataset[key]
        vmin, vmax = float(np.nanmin(Z)), float(np.nanmax(Z))
        levels = np.linspace(vmin, vmax, 36)
        cf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap)
        ax.contour(X, Y, Z, levels=12, colors="k", linewidths=0.35, alpha=0.35)
        _draw_hole_patch(ax, a)
        ax.scatter([0.0, a], [a, 0.0], color=["#dc2626", "#2563eb"], s=36, zorder=5, edgecolor="white", linewidth=0.7)
        if key == "sigma_xx":
            ax.annotate(
                r"$K_t = 3.000$",
                xy=(0.0, a),
                xytext=(0.55, 1.45),
                arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
                fontsize=9.5,
                fontweight="bold",
                color="#991b1b",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#dc2626", "alpha": 0.9},
            )
        if key == "sigma_yy":
            ax.annotate(
                r"$\tilde{\sigma}_{yy}(1,0) = -1.000$",
                xy=(a, 0.0),
                xytext=(1.55, 0.55),
                arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.2},
                fontsize=9.5,
                fontweight="bold",
                color="#1e3a8a",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#2563eb", "alpha": 0.9},
            )
        cb = fig1.colorbar(cf, ax=ax, shrink=0.92)
        cb.ax.set_ylabel("Esfuerzo adimensional")
        ax.set_title(title)
        ax.set_xlabel(r"$\tilde{x} = x/a$")
        ax.set_ylabel(r"$\tilde{y} = y/a$")
        ax.set_aspect("equal")
        ax.set_xlim(0.0, L)
        ax.set_ylim(0.0, L)

    fig1.suptitle(
        rf"Solución analítica exacta de Kirsch — Campos de esfuerzo ($\tilde{{L}}={L:.0f},\ \nu={nu:.1f}$)",
        fontsize=13,
        fontweight="bold",
    )
    fig1.savefig(fig_dir / "gt_stress_fields.png", dpi=300, bbox_inches="tight")
    fig1.savefig(fig_dir / "gt_stress_fields.pdf", bbox_inches="tight")
    plt.close(fig1)

    # --- Figura 2: Panel 1x3 de desplazamientos u, v y malla deformada ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.0, 4.7), constrained_layout=True)
    for ax, key, title, cmap in [
        (axes2[0], "u", r"Desplazamiento horizontal $\tilde{u}(\tilde{x},\tilde{y})$", "plasma"),
        (axes2[1], "v", r"Desplazamiento vertical $\tilde{v}(\tilde{x},\tilde{y})$", "coolwarm"),
    ]:
        Z = dataset[key]
        cf = ax.contourf(X, Y, Z, levels=32, cmap=cmap)
        _draw_hole_patch(ax, a)
        fig2.colorbar(cf, ax=ax, shrink=0.88)
        ax.set_title(title)
        ax.set_xlabel(r"$\tilde{x}$")
        ax.set_ylabel(r"$\tilde{y}$")
        ax.set_aspect("equal")
        ax.set_xlim(0.0, L)
        ax.set_ylim(0.0, L)

    # Subpanel 3: Configuracion deformada amplificada sobre la malla de referencia
    ax_def = axes2[2]
    scale = 0.08
    th_p = np.linspace(0.0, 0.5 * np.pi, 120)
    # Contorno original
    ax_def.plot(a * np.cos(th_p), a * np.sin(th_p), "--", color="#6b7280", lw=1.2, label="Original")
    ax_def.plot([a, L, L, 0.0, 0.0], [0.0, 0.0, L, L, a], "--", color="#6b7280", lw=1.2)
    # Lineas polares deformadas
    for r_line in np.linspace(a, L, 7):
        th_c = np.linspace(0.0, 0.5 * np.pi, 160)
        xc, yc = r_line * np.cos(th_c), r_line * np.sin(th_c)
        in_box = (xc <= L + 1e-12) & (yc <= L + 1e-12)
        if np.any(in_box):
            sol_c = kirsch_solution(xc[in_box], yc[in_box], a=a, E=float(dataset["E_tilde"]), T=float(dataset["T_tilde"]), nu=nu)
            ax_def.plot(xc[in_box] + scale * sol_c["u"], yc[in_box] + scale * sol_c["v"], color="#0f766e", lw=0.85, alpha=0.85)
    # Contorno exterior y agujero deformado resaltado
    sol_hb = kirsch_solution(a * np.cos(th_p), a * np.sin(th_p), a=a, E=float(dataset["E_tilde"]), T=float(dataset["T_tilde"]), nu=nu)
    ax_def.plot(
        a * np.cos(th_p) + scale * sol_hb["u"],
        a * np.sin(th_p) + scale * sol_hb["v"],
        color="#dc2626",
        lw=2.0,
        label=rf"Deformada ($\times {scale:.2f}$)",
    )
    for seg_x, seg_y in [
        (np.linspace(a, L, 80), np.zeros(80)),
        (np.full(80, L), np.linspace(0.0, L, 80)),
        (np.linspace(0.0, L, 80), np.full(80, L)),
        (np.zeros(80), np.linspace(a, L, 80)),
    ]:
        sol_s = kirsch_solution(seg_x, seg_y, a=a, E=float(dataset["E_tilde"]), T=float(dataset["T_tilde"]), nu=nu)
        ax_def.plot(seg_x + scale * sol_s["u"], seg_y + scale * sol_s["v"], color="#0f766e", lw=1.6)

    ax_def.set_title(r"Configuración deformada ($\tilde{\mathbf{x}} + \alpha \tilde{\mathbf{u}}$)")
    ax_def.set_xlabel(r"$\tilde{x}$")
    ax_def.set_ylabel(r"$\tilde{y}$")
    ax_def.set_aspect("equal")
    ax_def.set_xlim(-0.15, L + 0.55)
    ax_def.set_ylim(-0.25, L + 0.25)
    ax_def.legend(loc="upper right", frameon=True)
    ax_def.grid(True, alpha=0.25)

    fig2.suptitle(
        rf"Campos exactos de desplazamiento en tensión plana ($\nu={nu:.1f},\ \ker(\boldsymbol{{\varepsilon}})=\{{\mathbf{{0}}\}}$)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig2.savefig(fig_dir / "gt_displacement_fields.png", dpi=300, bbox_inches="tight")
    fig2.savefig(fig_dir / "gt_displacement_fields.pdf", bbox_inches="tight")
    plt.close(fig2)

    # --- Figura 3: Perfiles analiticos en Gamma_hole y decaimiento radial ---
    fig3, (ax_h, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)

    theta_deg = np.rad2deg(dataset["hole_theta"])
    stt_hole = dataset["hole_sigma_tt"]
    ax_h.plot(theta_deg, stt_hole, color="#1d4ed8", lw=2.2, label=r"$\tilde{\sigma}_{\theta\theta}(1,\theta) = 1 - 2\cos(2\theta)$")
    ax_h.axhline(0.0, color="#6b7280", ls="--", lw=1.0)
    ax_h.axhline(3.0, color="#dc2626", ls=":", lw=1.1)
    ax_h.scatter([0.0, 30.0, 90.0], [-1.0, 0.0, 3.0], color=["#2563eb", "#059669", "#dc2626"], s=50, zorder=5)
    ax_h.annotate(
        r"$(1,0):\ -1.0$",
        xy=(0.0, -1.0),
        xytext=(12.0, -1.15),
        arrowprops={"arrowstyle": "->", "color": "#2563eb"},
        fontsize=9,
        color="#1e3a8a",
    )
    ax_h.annotate(r"Cruce $\theta=30^\circ$", xy=(30.0, 0.0), xytext=(36.0, -0.35), arrowprops={"arrowstyle": "->", "color": "#059669"}, fontsize=9, color="#065f46")
    ax_h.annotate(r"$(0,1):\ K_t = 3.0$", xy=(90.0, 3.0), xytext=(56.0, 2.75), arrowprops={"arrowstyle": "->", "color": "#dc2626"}, fontsize=9.5, fontweight="bold", color="#991b1b")
    ax_h.set_title(r"Esfuerzo circunferencial en el borde del agujero ($\Gamma_{\mathrm{hole}}$)")
    ax_h.set_xlabel(r"Ángulo polar $\theta$ [grados]")
    ax_h.set_ylabel(r"$\tilde{\sigma}_{\theta\theta} / T$")
    ax_h.set_xlim(-2.0, 93.0)
    ax_h.set_ylim(-1.3, 3.35)
    ax_h.grid(True, alpha=0.3)
    ax_h.legend(loc="upper left")

    r_axis = dataset["axis_r"]
    sxx_sym_x = dataset["sym_x_sigma_xx"]
    sxx_sym_y = dataset["sym_y_sigma_xx"]
    ax_r.plot(r_axis, sxx_sym_x, color="#dc2626", lw=2.2, label=r"$\tilde{\sigma}_{xx}(0, \tilde{y})$ en $\Gamma_{\mathrm{sym},x}$ ($\theta=90^\circ$)")
    ax_r.plot(r_axis, sxx_sym_y, color="#2563eb", lw=2.2, label=r"$\tilde{\sigma}_{xx}(\tilde{x}, 0)$ en $\Gamma_{\mathrm{sym},y}$ ($\theta=0^\circ$)")
    ax_r.axhline(1.0, color="#111827", ls="--", lw=1.1, label=r"Tensión remota $\tilde{T} = 1$")

    val_top_end = float(sxx_sym_x[-1])
    val_right_end = float(sxx_sym_y[-1])
    ax_r.scatter([L, L], [val_top_end, val_right_end], color=["#dc2626", "#2563eb"], s=45, zorder=5)
    ax_r.annotate(
        rf"$\tilde{{y}}={L:.0f}:\ {val_top_end:.4f}$ (+{(val_top_end - 1.0) * 100:.2f}%)",
        xy=(L, val_top_end),
        xytext=(2.35, 1.48),
        arrowprops={"arrowstyle": "->", "color": "#dc2626"},
        fontsize=8.8,
        color="#991b1b",
    )
    ax_r.annotate(
        rf"$\tilde{{x}}={L:.0f}:\ {val_right_end:.4f}$ ({(val_right_end - 1.0) * 100:.2f}%)",
        xy=(L, val_right_end),
        xytext=(2.30, 0.38),
        arrowprops={"arrowstyle": "->", "color": "#2563eb"},
        fontsize=8.8,
        color="#1e3a8a",
    )
    ax_r.set_title(r"Decaimiento radial y efecto de truncamiento en $\tilde{L}=4$")
    ax_r.set_xlabel(r"Distancia radial adimensional $\tilde{r} = r/a$")
    ax_r.set_ylabel(r"$\tilde{\sigma}_{xx} / T$")
    ax_r.set_xlim(a, L + 0.08)
    ax_r.set_ylim(-0.1, 3.2)
    ax_r.grid(True, alpha=0.3)
    ax_r.legend(loc="upper right")

    fig3.suptitle(
        r"Perfiles analíticos exactos de Kirsch — Verificación de $K_t = 3$ y justificación de $\mathtt{kirsch\_exact}$",
        fontsize=12.5,
        fontweight="bold",
    )
    fig3.savefig(fig_dir / "gt_analytical_profiles.png", dpi=300, bbox_inches="tight")
    fig3.savefig(fig_dir / "gt_analytical_profiles.pdf", bbox_inches="tight")
    plt.close(fig3)


def main() -> None:
    """Punto de entrada CLI para verificar y generar el ground truth de la Fase 2."""
    parser = argparse.ArgumentParser(
        description="Genera y verifica la solucion analitica exacta de Kirsch (Fase 2)."
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=PROJECT_ROOT / "configs" / "default.yaml",
        help="Ruta al archivo YAML de configuracion.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=PROJECT_ROOT / "data" / "kirsch_ground_truth.npz",
        help="Ruta de salida para el archivo .npz.",
    )
    parser.add_argument(
        "--figures-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "figures",
        help="Directorio donde exportar las figuras de diagnostico.",
    )
    parser.add_argument(
        "--save-figures",
        action="store_true",
        default=True,
        help="Exporta las 3 figuras de diagnostico en PNG (300 DPI) y PDF.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_false",
        dest="save_figures",
        help="Omite la generacion de figuras de diagnostico.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    phys = cfg["physics"]

    print("=== Fase 2: Verificacion fisico-matematica de la solucion de Kirsch ===")
    metrics = verify_kirsch_solution(
        a=float(phys["a_tilde"]),
        L=float(phys["L_tilde"]),
        E=float(phys["E_tilde"]),
        T=float(phys["T_tilde"]),
        nu=float(phys["nu"]),
    )
    for k, v in metrics.items():
        print(f"  {k:<28s}: {v:.6e}")

    dataset = build_ground_truth_dataset(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **dataset)

    n_valid = int(dataset["x_valid"].size)
    n_total = int(dataset["X"].size)
    print(f"\n[OK] Ground truth guardado en: {args.output}")
    print(f"     Malla 2D: {dataset['X'].shape} ({n_valid}/{n_total} puntos validos en r >= a)")
    print(f"     Kt exacto en (0, a): {float(dataset['hole_sigma_xx'][-1]):.12f}")

    if args.save_figures:
        save_diagnostic_figures(dataset, args.figures_dir)
        print(f"[OK] Figuras exportadas (PNG 300 DPI + PDF) en: {args.figures_dir}")


if __name__ == "__main__":
    main()
