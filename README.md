# kirsch-pinn

Red neuronal informada por la física (PINN) para el **problema de Kirsch**: placa elástica con agujero circular bajo tracción uniaxial remota, en elastostática lineal 2D sin mallado. El modelo aprende el campo de desplazamientos desde las ecuaciones de equilibrio, no desde datos etiquetados, y reconstruye el factor de concentración de esfuerzos teórico $K_t = 3.0$ con **1.02 % de error relativo**.

**Autor:** Adolfo Ángel Castillo Hernández — Licenciatura en Física, UNAM.

## Resultados

Validación contra la solución analítica exacta de Kirsch (función de Airy en coordenadas polares):

| Métrica | Valor |
| --- | --- |
| $K_t$ predicho (teórico 3.0) | 2.969 — error relativo **1.02 %** |
| Factor compresivo predicho (teórico −1.0) | −0.991 — error 0.95 % |
| Error relativo $\mathcal{L}_2$ en $u$ / $v$ | 0.50 % / 1.49 % |
| Error relativo $\mathcal{L}_2$ en $\sigma_{xx}$ / $\sigma_{yy}$ / $\sigma_{xy}$ | 0.38 % / 3.09 % / 1.16 % |
| Error relativo $\mathcal{L}_2$ en $\sigma_{vm}$ | 0.47 % |
| Residuo PDE (RMS) | 0.0113 |
| Tracción en el agujero (RMS) | 0.00128 |

Entrenamiento híbrido Adam → L-BFGS, 5,519 pasos en 328.7 s; la pérdida total bajó de 30.14 a 0.00022. El campo más débil es $\sigma_{yy}$ (3.09 %), concentrado cerca del agujero. Métricas completas en [`results/evaluation_metrics.json`](results/evaluation_metrics.json).

## Enfoque

1. **Formulación fuerte en tensión plana**, adimensionalizada con escalas $a$ (radio), $T$ (tracción remota) y $Ta/E$ (desplazamiento); el sistema queda parametrizado solo por $\nu$.
2. **Reducción por simetría $D_2$** al primer cuadrante truncado ($L/a = 4$), lo que elimina los modos de cuerpo rígido y garantiza unicidad.
3. **Puntos de colocación estratificados** en interior y en las cinco fronteras (agujero libre de tracciones, dos ejes de simetría, dos bordes exteriores con tracción exacta de Kirsch).
4. **Pérdida multiobjetivo**: residuo del operador de Navier-Cauchy vía `autograd`, condiciones de frontera y balance global de fuerzas.
5. **Validación cuantitativa** contra la solución analítica: errores $\mathcal{L}_2$ por campo, perfiles radiales y tangenciales, mapa de residuos.

## Estructura

```text
kirsch-pinn/
├── configs/default.yaml        # Parámetros adimensionales, muestreo, red y optimización
├── notebooks/
│   ├── 02_fase2_kirsch_analitica.ipynb                # Solución analítica (ground truth)
│   ├── 03_fase3_geometria_modelo_autograd.ipynb       # Geometría, modelo y operadores diferenciales
│   ├── 04_fase4_perdidas_entrenamiento_pinn.ipynb     # Pérdidas y entrenamiento
│   └── 05_fase5_validacion_cuantitativa_figuras.ipynb # Validación y figuras
├── results/                    # Métricas de evaluación e historial de entrenamiento
├── scripts/
│   ├── 01_generate_gt.py       # Genera el ground truth analítico
│   ├── 02_train_pinn.py        # Entrena la PINN (Adam → L-BFGS)
│   └── 03_evaluate_plots.py    # Evalúa y genera figuras
├── src/
│   ├── analytical.py           # Solución exacta de Kirsch
│   ├── geometry.py             # Dominio y puntos de colocación
│   ├── losses.py               # Pérdida multiobjetivo
│   ├── model.py                # Arquitectura de la red
│   └── physics.py              # Operadores de elasticidad con autograd
└── requirements.txt
```

## Cómo correrlo

```bash
pip install -r requirements.txt
python scripts/01_generate_gt.py --save-figures
python scripts/02_train_pinn.py
python scripts/03_evaluate_plots.py
```

Los notebooks están pensados para correr también en Kaggle o Google Colab de forma autocontenida.

## Referencia

Kirsch, E. G. (1898). *Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre*. Zeitschrift des Vereines Deutscher Ingenieure, 42, 797–807. Véase también Timoshenko & Goodier, *Theory of Elasticity*.

## Licencia

MIT — véase [`LICENSE`](LICENSE).
