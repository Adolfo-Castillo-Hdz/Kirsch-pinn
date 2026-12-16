"""Paquete principal ``src`` para la resolucion del problema de Kirsch mediante PINNs.

Modulos incluidos:
- ``analytical``: Solucion analitica exacta de Kirsch en estado de tension plana (float64).
- ``geometry``  : Muestreo estratificado sin malla (LHS + refinamiento radial) y 5 fronteras.
- ``model``     : Arquitectura MLP continua ``KirschPINN`` (C^infinity) con normalizacion interna.
- ``physics``   : Operadores diferenciales elastostaticos en PyTorch autograd.
- ``losses``    : Funcional de perdida compuesta multiobjetivo y sonda observacional Kt.
"""
