# Guía N.º 03 — Control robusto H∞ y LPV / aprendizaje de un servomotor D.C.

Repositorio: https://github.com/Pdistroyer/guia03-control-robusto

Laboratorio de Sistemas de Control Avanzado (UNSA, 2026-B). Grupo de 5 integrantes:
PID + H∞ + LPV + aprendizaje por refuerzo (alcance obligatorio para 5 o 6 integrantes).

## Instalación
```
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt                        # torch: usar la rueda CPU si no hay GPU
```

## Reproducción (todas las figuras y tablas de la tesis)
```
python ctrl_rl.py entrenar 0      # ~25 min c/u en CPU; semillas 0, 1 y 2
python ctrl_rl.py entrenar 1
python ctrl_rl.py entrenar 2
python main.py                    # ~25 min; escribe todo en resultados/
python main.py --rehacer          # además rehace la sintonía PID, la síntesis H∞ y las LMI del LPV
```
Semillas fijas: Monte Carlo 2026, ruido de E5 = 1, validación RL 1000–1039, entrenamiento 0–2.

## Archivos
| archivo | contenido |
|---|---|
| `servo_base.py` | planta común obligatoria (sin cambios) |
| `modelo.py` | familia lineal, ℓm(ω), W_T, márgenes, controlador discreto en EE con anti-windup, compensación de fricción |
| `ctrl_pid.py` | PID discreto (ec. 17) y sintonía por optimización ITAE con M_s ≤ 1,8 sobre la familia |
| `ctrl_hinf.py` | sensibilidad mixta (augw + hinfsyn), reducción, Tustin con predistorsión, prefiltro 2 GDL |
| `ctrl_lpv.py` | LPV cuasi-exacto planificado con sen(q)/q, robusto en Mo, síntesis por LMI (8 vértices) |
| `ctrl_rl.py` | entorno gymnasium, SAC residual acotado sobre el H∞, inferencia en numpy |
| `evaluacion.py` | escenarios E1–E8 y Monte Carlo |
| `indices.py` | índices de desempeño |
| `robustez.py` | |S|, |T|, |KS|, márgenes, LMI de estabilidad cuadrática (S5) |
| `preguntas_guia.py` | cálculos de las preguntas guía 1–5 |
| `figuras.py`, `main.py` | estilo de figuras y orquestación |

## Decisiones comunes a los cuatro controladores
* T = 0,01 s y `sub = 50` (paso RK4 de 2·10⁻⁴ s). Con `sub = 20` y T = 0,01 s el paso
  (5·10⁻⁴ s) excede el límite de estabilidad de RK4 en la zona lineal de la fricción
  suavizada (|λ| = C_c/(ε M) ≈ 1,1·10⁴ s⁻¹). `sub` es un argumento de `simular`: la planta no se modificó.
* Compensación de fricción por software (0,8·C_c/k_t·tanh(e/0,3°)), como la ec. 3.92 del
  libro, igual para todos; se desactiva en E1 y E2 (modelo lineal sin fricción).
* Modelo nominal Mo = 0,0115 kg (minimiza max_ω ℓm).

## Diseño de referencia del libro
`preguntas_guia.py` reproduce `ejem7_5.m` (Rojas-Moreno, 2001, pp. 365-367) con T = 0,05 s; con alfa = 0,955
la curva de M coincide con la figura 7.5(b) del libro. La versión corregida evalúa z = exp(j w T).
