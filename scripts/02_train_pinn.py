"""Entrenamiento hibrido Adam -> L-BFGS de la PINN para el problema de Kirsch (Fase 4).

Ejecuta el protocolo de optimizacion en dos etapas:
1. Adam (primer orden, con decaimiento coseno suave de tasa de aprendizaje) para
   escapar de minimos locales iniciales y alinear el campo global.
2. L-BFGS (cuasi-Newton de segundo orden con busqueda de linea Strong Wolfe) para
   refinar los residuos elastostaticos hasta precision de equilibrio y converger
   el factor de concentracion Kt -> 3.000.

Guarda en ``outputs/checkpoints/``:
- ``pinn_kirsch_best.pt``  : mejores pesos y metadatos de entrenamiento.
- ``training_history.csv`` : historial completo de perdidas y evolucion de Kt.
Y en ``outputs/figures/``:
- ``training_convergence.png`` / ``.pdf``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import pathlib
import sys
import time
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.geometry import generate_collocation_sets
from src.losses import compute_total_loss, prepare_collocation_tensors, probe_kt_at_hole_apex
from src.model import KirschPINN


def _load_config(config_path: pathlib.Path) -> Dict[str, Any]:
    """Reutiliza el cargador YAML (PyYAML o respaldo estandar) de ``01_generate_gt.py``.

    Parameters
    ----------
    config_path : pathlib.Path
        Ruta al archivo ``configs/default.yaml``.

    Returns
    -------
    dict[str, Any]
        Configuracion completa del experimento.
    """
    spec = importlib.util.spec_from_file_location(
        "gen_gt", PROJECT_ROOT / "scripts" / "01_generate_gt.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_config(config_path)


def save_convergence_figure(history: List[Dict[str, Any]], fig_dir: pathlib.Path) -> None:
    """Exporta la grafica de convergencia de perdidas (log) y evolucion de Kt -> 3.

    Parameters
    ----------
    history : list[dict[str, Any]]
        Historial de metricas registrado durante las etapas Adam y L-BFGS.
    fig_dir : pathlib.Path
        Directorio donde se exportan ``training_convergence.png`` y ``.pdf``.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    steps = np.array([row["step"] for row in history], dtype=np.int64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)

    for key, label, col, lw in [
        ("loss_total", r"$\mathcal{L}_{\mathrm{total}}$", "#111827", 2.0),
        ("loss_pde", r"$\mathcal{L}_{\mathrm{PDE}}$", "#dc2626", 1.3),
        ("loss_hole", r"$\mathcal{L}_{\mathrm{hole}}$", "#2563eb", 1.3),
        ("loss_sym", r"$\mathcal{L}_{\mathrm{sym}}$", "#059669", 1.3),
        ("loss_outer", r"$\mathcal{L}_{\mathrm{outer}}$", "#9333ea", 1.3),
    ]:
        vals = np.array([row[key] for row in history], dtype=np.float64)
        ax1.semilogy(steps, np.maximum(vals, 1e-16), label=label, color=col, lw=lw)

    # Marcar transicion Adam -> L-BFGS si existe
    lbfgs_steps = [row["step"] for row in history if row["phase"] == "lbfgs"]
    if lbfgs_steps:
        trans_step = lbfgs_steps[0]
        ax1.axvline(trans_step, color="#f59e0b", ls="--", lw=1.4, label="Inicio L-BFGS")
        ax2.axvline(trans_step, color="#f59e0b", ls="--", lw=1.4, label="Inicio L-BFGS")

    ax1.set_title("Convergencia de la función de pérdida compuesta")
    ax1.set_xlabel("Iteración acumulada (Adam + L-BFGS)")
    ax1.set_ylabel("Pérdida (escala logarítmica)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5)

    kt_mask = [row["kt_pred"] is not None for row in history]
    kt_steps = [row["step"] for row, m in zip(history, kt_mask) if m]
    kt_vals = [float(row["kt_pred"]) for row, m in zip(history, kt_mask) if m]
    ax2.plot(kt_steps, kt_vals, color="#1d4ed8", lw=2.0, label=r"$K_t$ predicho por PINN")
    ax2.axhline(3.0, color="#dc2626", ls="--", lw=1.4, label=r"Valor exacto de Kirsch ($K_t = 3.0$)")
    if kt_vals:
        ax2.scatter([kt_steps[-1]], [kt_vals[-1]], color="#1d4ed8", s=45, zorder=5)
        ax2.annotate(
            rf"Final: $K_t = {kt_vals[-1]:.4f}$",
            xy=(kt_steps[-1], kt_vals[-1]),
            xytext=(max(kt_steps) * 0.55, 2.35 if kt_vals[-1] > 2.6 else 3.35),
            arrowprops={"arrowstyle": "->", "color": "#1d4ed8"},
            fontsize=9.5,
            fontweight="bold",
            color="#1e3a8a",
        )
    ax2.set_title(r"Emergencia del factor de concentración $K_t = \tilde{\sigma}_{xx}(0,1)/\tilde{T}$")
    ax2.set_xlabel("Iteración acumulada")
    ax2.set_ylabel(r"$K_t$")
    ax2.set_ylim(0.0, 3.6)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Fase 4 — Protocolo híbrido Adam → L-BFGS (PINN Elastostática de Kirsch)", fontsize=12.5, fontweight="bold")
    fig.savefig(fig_dir / "training_convergence.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "training_convergence.pdf", bbox_inches="tight")
    plt.close(fig)


def train_kirsch_pinn(
    cfg: Dict[str, Any],
    ckpt_dir: pathlib.Path,
    fig_dir: pathlib.Path,
    use_float64: bool = False,
) -> Dict[str, Any]:
    """Ejecuta el entrenamiento completo Adam -> L-BFGS y guarda checkpoints e historial.

    Parameters
    ----------
    cfg : dict[str, Any]
        Configuracion fisica, de muestreo, arquitectura y entrenamiento.
    ckpt_dir : pathlib.Path
        Directorio de salida para ``pinn_kirsch_best.pt`` y ``training_history.csv``.
    fig_dir : pathlib.Path
        Directorio de salida para ``training_convergence.{png,pdf}``.
    use_float64 : bool, default=False
        Si es ``True``, entrena en doble precision (``torch.float64``) con tolerancias
        mas estrictas en L-BFGS; por defecto utiliza ``torch.float32``.

    Returns
    -------
    dict[str, Any]
        Resumen con ``best_loss``, ``final_kt`` y ``elapsed_sec``.
    """
    seed = int(cfg["seed"])
    phys = cfg["physics"]
    mod_cfg = cfg["model"]
    trn = cfg["training"]
    weights = trn["weights"]

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if use_float64 else torch.float32

    a = float(phys["a_tilde"])
    L = float(phys["L_tilde"])
    E = float(phys["E_tilde"])
    T = float(phys["T_tilde"])
    nu = float(phys["nu"])

    colloc_np = generate_collocation_sets(cfg)
    tensors = prepare_collocation_tensors(colloc_np, device=device, dtype=dtype)

    model = KirschPINN(
        hidden_layers=int(mod_cfg["hidden_layers"]),
        hidden_units=int(mod_cfg["hidden_units"]),
        activation=str(mod_cfg["activation"]),
        x_min=(0.0, 0.0),
        x_max=(L, L),
    ).to(device=device, dtype=dtype)

    adam_epochs = int(trn["adam_epochs"])
    adam_lr = float(trn["adam_lr"])
    lbfgs_max_iter = int(trn["lbfgs_max_iter"])

    optimizer_adam = torch.optim.Adam(model.parameters(), lr=adam_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_adam, T_max=max(adam_epochs, 1), eta_min=adam_lr * 0.1
    )

    history: List[Dict[str, Any]] = []
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    print(f"=== Inicio Entrenamiento PINN | device={device} | dtype={dtype} | params={model.count_parameters():,} ===")

    # --- Etapa 1: Adam ---
    for epoch in range(1, adam_epochs + 1):
        optimizer_adam.zero_grad(set_to_none=True)
        loss, comp = compute_total_loss(model, tensors, weights=weights, E=E, nu=nu)
        loss.backward()
        optimizer_adam.step()
        scheduler.step()

        if np.isfinite(comp["total"]) and comp["total"] < best_loss:
            best_loss = comp["total"]
            best_state = copy.deepcopy(model.state_dict())

        log_this = (epoch == 1) or (epoch % 50 == 0) or (epoch == adam_epochs)
        if log_this:
            kt_val = probe_kt_at_hole_apex(model, a=a, E=E, T=T, nu=nu) if (epoch == 1 or epoch % 200 == 0 or epoch == adam_epochs) else None
            elapsed = time.perf_counter() - t0
            history.append(
                {
                    "step": epoch,
                    "phase": "adam",
                    "loss_total": comp["total"],
                    "loss_pde": comp["pde"],
                    "loss_hole": comp["hole"],
                    "loss_sym": comp["sym"],
                    "loss_outer": comp["outer"],
                    "kt_pred": kt_val,
                    "elapsed_sec": elapsed,
                }
            )
            if kt_val is not None:
                print(
                    f"[Adam {epoch:4d}/{adam_epochs}] total={comp['total']:.3e} | "
                    f"pde={comp['pde']:.2e} hole={comp['hole']:.2e} sym={comp['sym']:.2e} "
                    f"outer={comp['outer']:.2e} | Kt={kt_val:.4f} | {elapsed:.1f}s"
                )

    # --- Etapa 2: L-BFGS (cuasi-Newton con Strong Wolfe) ---
    tol_grad = 1e-10 if use_float64 else 1e-7
    tol_change = 1e-12 if use_float64 else 1e-9
    optimizer_lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=lbfgs_max_iter,
        max_eval=int(lbfgs_max_iter * 1.25),
        history_size=100,
        tolerance_grad=tol_grad,
        tolerance_change=tol_change,
        line_search_fn="strong_wolfe",
    )

    lbfgs_eval_counter = [0]

    def closure() -> torch.Tensor:
        """Evalua la perdida compuesta y sus gradientes para cada paso de L-BFGS.

        Actualiza el mejor estado observado (``best_state``) y registra el progreso
        en ``history`` cada 50 evaluaciones de closure (sonda Kt cada 100).

        Returns
        -------
        torch.Tensor
            Escalar diferenciable de perdida total requerido por ``torch.optim.LBFGS``.
        """
        optimizer_lbfgs.zero_grad(set_to_none=True)
        loss, comp = compute_total_loss(model, tensors, weights=weights, E=E, nu=nu)
        loss.backward()
        lbfgs_eval_counter[0] += 1
        step_idx = adam_epochs + lbfgs_eval_counter[0]

        nonlocal best_loss, best_state
        if np.isfinite(comp["total"]) and comp["total"] < best_loss:
            best_loss = comp["total"]
            best_state = copy.deepcopy(model.state_dict())

        if lbfgs_eval_counter[0] % 50 == 0:
            kt_val = probe_kt_at_hole_apex(model, a=a, E=E, T=T, nu=nu) if (lbfgs_eval_counter[0] % 100 == 0) else None
            elapsed = time.perf_counter() - t0
            history.append(
                {
                    "step": step_idx,
                    "phase": "lbfgs",
                    "loss_total": comp["total"],
                    "loss_pde": comp["pde"],
                    "loss_hole": comp["hole"],
                    "loss_sym": comp["sym"],
                    "loss_outer": comp["outer"],
                    "kt_pred": kt_val,
                    "elapsed_sec": elapsed,
                }
            )
            if kt_val is not None:
                print(
                    f"[L-BFGS eval {lbfgs_eval_counter[0]:4d}] total={comp['total']:.3e} | "
                    f"pde={comp['pde']:.2e} hole={comp['hole']:.2e} sym={comp['sym']:.2e} "
                    f"outer={comp['outer']:.2e} | Kt={kt_val:.4f} | {elapsed:.1f}s"
                )
        return loss

    print("\n--- Iniciando refinamiento L-BFGS (Strong Wolfe) ---")
    optimizer_lbfgs.step(closure)

    # Restaurar mejores pesos encontrados
    model.load_state_dict(best_state)
    final_kt = probe_kt_at_hole_apex(model, a=a, E=E, T=T, nu=nu)
    total_time = time.perf_counter() - t0
    _, final_comp = compute_total_loss(model, tensors, weights=weights, E=E, nu=nu)
    history.append(
        {
            "step": adam_epochs + lbfgs_eval_counter[0],
            "phase": "lbfgs",
            "loss_total": final_comp["total"],
            "loss_pde": final_comp["pde"],
            "loss_hole": final_comp["hole"],
            "loss_sym": final_comp["sym"],
            "loss_outer": final_comp["outer"],
            "kt_pred": final_kt,
            "elapsed_sec": total_time,
        }
    )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "pinn_kirsch_best.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "config": cfg,
            "best_loss": best_loss,
            "final_components": final_comp,
            "final_kt": final_kt,
            "elapsed_sec": total_time,
            "dtype": str(dtype),
        },
        ckpt_path,
    )

    csv_path = ckpt_dir / "training_history.csv"
    fieldnames = ["step", "phase", "loss_total", "loss_pde", "loss_hole", "loss_sym", "loss_outer", "kt_pred", "elapsed_sec"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    save_convergence_figure(history, fig_dir)

    print("\n====================================================================")
    print("  ENTRENAMIENTO FASE 4 COMPLETADO")
    print("====================================================================")
    print(f"  Mejor perdida total : {best_loss:.6e}")
    print(f"  Kt predicho en (0,1): {final_kt:.6f} (error abs: {abs(final_kt - 3.0):.6f})")
    print(f"  Tiempo total        : {total_time:.1f} s")
    print(f"  Checkpoint          : {ckpt_path}")
    print(f"  Historial CSV       : {csv_path}")

    return {"best_loss": best_loss, "final_kt": final_kt, "elapsed_sec": total_time}


def main() -> None:
    """Punto de entrada CLI para ejecutar el entrenamiento hibrido Adam -> L-BFGS."""
    parser = argparse.ArgumentParser(description="Entrena la PINN de Kirsch con Adam -> L-BFGS (Fase 4).")
    parser.add_argument("--config", type=pathlib.Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    parser.add_argument("--checkpoints-dir", type=pathlib.Path, default=PROJECT_ROOT / "outputs" / "checkpoints")
    parser.add_argument("--figures-dir", type=pathlib.Path, default=PROJECT_ROOT / "outputs" / "figures")
    parser.add_argument("--float64", action="store_true", help="Usa precision doble float64 (mas lenta pero menor piso en L-BFGS).")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    train_kirsch_pinn(cfg, ckpt_dir=args.checkpoints_dir, fig_dir=args.figures_dir, use_float64=args.float64)


if __name__ == "__main__":
    main()
