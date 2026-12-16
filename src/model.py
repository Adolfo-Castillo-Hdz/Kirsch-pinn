"""Arquitectura MLP continua para la PINN elastostatica de Kirsch (Fase 3).

Implementa un Perceptron Multicapa (MLP) de clase C^infinity con:
- Normalizacion afin interna de entradas [0, L_tilde]^2 -> [-1, 1]^2 para evitar
  saturacion temprana de la activacion tanh y preservar la diferenciabilidad
  exacta respecto a las coordenadas fisicas adimensionales (x_tilde, y_tilde).
- Activacion tanh (infinitamente diferenciable, requerida para segundas derivadas
  no nulas en el operador elastostatico de Navier-Cauchy).
- Inicializacion Xavier/Glorot (uniforme) con ganancia exacta para tanh.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class KirschPINN(nn.Module):
    """Red neuronal continua u_theta(x_tilde, y_tilde) -> (u_tilde, v_tilde).

    Parameters
    ----------
    hidden_layers : int, default=4
        Numero de capas ocultas totalmente conectadas.
    hidden_units : int, default=50
        Numero de neuronas por capa oculta.
    activation : str, default='tanh'
        Funcion de activacion C^infinity ('tanh' o 'silu'/'gelu').
    x_min : tuple[float, float], default=(0.0, 0.0)
        Limite inferior del dominio para normalizacion de entrada.
    x_max : tuple[float, float], default=(4.0, 4.0)
        Limite superior del dominio para normalizacion de entrada.
    """

    def __init__(
        self,
        hidden_layers: int = 4,
        hidden_units: int = 50,
        activation: str = "tanh",
        x_min: Tuple[float, float] = (0.0, 0.0),
        x_max: Tuple[float, float] = (4.0, 4.0),
    ) -> None:
        """Inicializa capas lineales con inicializacion Xavier/Glorot y buffers de normalizacion.

        Para la configuracion por defecto (4 capas ocultas x 50 neuronas, 2 entradas, 2 salidas),
        el numero exacto de parametros entrenables es:
            (2*50 + 50) + 3*(50*50 + 50) + (50*2 + 2) = 150 + 7650 + 102 = 7,902.
        """
        super().__init__()
        if hidden_layers < 1 or hidden_units < 1:
            raise ValueError("hidden_layers y hidden_units deben ser >= 1.")
        if x_max[0] <= x_min[0] or x_max[1] <= x_min[1]:
            raise ValueError(
                f"Se requiere x_max > x_min componente a componente; recibido x_min={x_min}, x_max={x_max}."
            )

        act_name = activation.lower()
        if act_name == "tanh":
            self._act_factory = nn.Tanh
            gain = nn.init.calculate_gain("tanh")
        elif act_name == "silu":
            self._act_factory = nn.SiLU
            gain = 1.0
        elif act_name == "gelu":
            self._act_factory = nn.GELU
            gain = 1.0
        else:
            raise ValueError(f"Activacion no soportada para PINN elastostatica: {activation!r}")

        # Buffers no entrenables para normalizacion afin [x_min, x_max] -> [-1, 1]
        self.register_buffer("x_min", torch.tensor(x_min, dtype=torch.float32))
        self.register_buffer("x_max", torch.tensor(x_max, dtype=torch.float32))

        layers: list[nn.Module] = []
        in_dim = 2
        for _ in range(hidden_layers):
            linear = nn.Linear(in_dim, hidden_units)
            nn.init.xavier_uniform_(linear.weight, gain=gain)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(self._act_factory())
            in_dim = hidden_units

        # Capa de salida lineal (sin activacion): predice desplazamientos (u_tilde, v_tilde)
        out_layer = nn.Linear(in_dim, 2)
        nn.init.xavier_uniform_(out_layer.weight, gain=1.0)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

    def normalize_inputs(self, xy: torch.Tensor) -> torch.Tensor:
        """Escala linealmente (x_tilde, y_tilde) en [x_min, x_max] a [-1, 1]^2.

        La transformacion afin ``2*(xy - x_min)/(x_max - x_min) - 1`` pertenece
        al grafo diferenciable para que autograd aplique automaticamente la regla
        de la cadena respecto a las coordenadas fisicas adimensionales.

        Parameters
        ----------
        xy : torch.Tensor
            Coordenadas fisicas de forma ``(N, 2)``.

        Returns
        -------
        torch.Tensor
            Coordenadas normalizadas en ``[-1, 1]^2`` de forma ``(N, 2)``.
        """
        x_min = self.x_min.to(dtype=xy.dtype, device=xy.device)
        x_max = self.x_max.to(dtype=xy.dtype, device=xy.device)
        return 2.0 * (xy - x_min) / (x_max - x_min) - 1.0

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """Evalua el campo vectorial continuo de desplazamientos (u_tilde, v_tilde).

        Parameters
        ----------
        xy : torch.Tensor
            Tensor de forma ``(N, 2)`` con columnas ``[x_tilde, y_tilde]``.

        Returns
        -------
        torch.Tensor
            Tensor de forma ``(N, 2)`` con columnas ``[u_tilde, v_tilde]``.
        """
        xy_norm = self.normalize_inputs(xy)
        return self.net(xy_norm)

    def count_parameters(self) -> int:
        """Retorna el numero total de parametros escalares entrenables de la red.

        Returns
        -------
        int
            Suma de ``p.numel()`` sobre todos los tensores con ``requires_grad=True``.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
