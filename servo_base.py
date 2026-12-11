#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
servo_base.py — Planta común de la Guía N.º 03 (UNSA, Lab. de Sistemas de Control Avanzado).

Servomotor D.C. con carga no lineal variable (Rojas-Moreno, 2001, secc. 3.3), con L = 0.
Proporciona: parámetros, modelo no lineal, simulación muestreada con retenedor de orden
cero y una interfaz única de controlador. NO contiene ningún controlador: cada grupo
implementa PID, H-infinito y LPV/aprendizaje respetando la interfaz `paso(r, y, t)`.
"""
import numpy as np

PAR = dict(JL=3.5e-7, bL=1e-5, Jm=1.9062e-6, bm=1.8338e-6, g=9.81,
           E=31.0352e-3, R=7.38, m=0.06377, Lo=0.776, Ro=0.01,
           Kact=14.9, K=31.071e-3, n=19.741,
           Cc=0.15,          # fricción de Coulomb en el eje de la carga [N·m] (libro: 0,15)
           u_max=1.4)        # saturación del amplificador [V]
Q_ENC = 2*np.pi/2048         # resolución supuesta del codificador (512 ppr x 4) [rad]


def coeficientes(Mo, p=PAR):
    """Inercia M, coeficiente gravitacional N, amortiguamiento total y ganancia de entrada."""
    B = p["n"]**2*p["bm"] + p["bL"]
    Jeff = p["n"]**2*p["Jm"] + p["JL"]
    M = Jeff + p["m"]*p["Lo"]**2/3 + Mo*p["Lo"]**2 + 0.4*Mo*p["Ro"]**2
    N = p["g"]*p["Lo"]*(Mo + p["m"]/2)
    Bt = B + p["n"]**2*p["K"]*p["E"]/p["R"]
    kt = p["n"]*p["K"]*p["Kact"]/p["R"]          # torque por voltio [N·m/V]
    return M, N, Bt, kt


def f_servo(x, u, Mo, tau_d=0.0, p=PAR, eps=1e-3):
    """dx/dt del modelo no lineal, x = [q, w]. Coulomb suavizada con tanh(w/eps)."""
    M, N, Bt, kt = coeficientes(Mo, p)
    q, w = x
    Tn = p["Cc"]*np.tanh(w/eps)
    return np.array([w, (kt*u - N*np.sin(q) - Bt*w - Tn - tau_d)/M])


class ControladorNulo:
    """Plantilla de la interfaz. Sustitúyala por su PID, H-inf, LPV o política aprendida."""
    def reiniciar(self):
        pass

    def paso(self, r, y, t):          # r, y en rad; devuelve la señal de control deseada [V]
        return 0.0

    def aplicado(self, u_sat):        # opcional: recibe u saturado (útil para anti-windup)
        pass


def simular(ctrl, T, tf, r_fun, Mo_fun=lambda t: 0.0, td_fun=lambda t: 0.0,
            sigma_ruido=0.0, cuantizar=True, x0=(0.0, 0.0), sub=20, semilla=0, p=PAR):
    """Lazo muestreado: medición -> controlador -> saturación -> ZOH -> RK4 con `sub` pasos."""
    rng = np.random.default_rng(semilla)
    n = int(round(tf/T)); h = T/sub
    t = np.arange(n + 1)*T
    x = np.array(x0, dtype=float)
    reg = {k: np.zeros(n + 1) for k in ("r", "q", "w", "y", "u", "acc")}
    ctrl.reiniciar()
    for k, tk in enumerate(t):
        y = x[0] + sigma_ruido*rng.standard_normal()
        if cuantizar:
            y = Q_ENC*np.round(y/Q_ENC)
        r = r_fun(tk)
        u = float(np.clip(ctrl.paso(r, y, tk), -p["u_max"], p["u_max"]))
        if hasattr(ctrl, "aplicado"):
            ctrl.aplicado(u)
        reg["r"][k], reg["q"][k], reg["w"][k], reg["y"][k], reg["u"][k] = r, x[0], x[1], y, u
        reg["acc"][k] = f_servo(x, u, Mo_fun(tk), td_fun(tk), p)[1]
        for j in range(sub):                       # integración RK4 entre muestras
            tj = tk + j*h
            Mo, td = Mo_fun(tj), td_fun(tj)
            k1 = f_servo(x, u, Mo, td, p)
            k2 = f_servo(x + h/2*k1, u, Mo, td, p)
            k3 = f_servo(x + h/2*k2, u, Mo, td, p)
            k4 = f_servo(x + h*k3, u, Mo, td, p)
            x = x + h/6*(k1 + 2*k2 + 2*k3 + k4)
    reg["t"] = t
    return reg


if __name__ == "__main__":
    # Prueba de humo (sin fricción): con u = 0,1 V y Mo = 0 el equilibrio es
    # q = asin(kt*u/N) = 30,68 grados. Verifica el integrador antes de diseñar.
    class Constante(ControladorNulo):
        def paso(self, r, y, t):
            return 0.1
    sin_friccion = dict(PAR, Cc=0.0)
    res = simular(Constante(), T=0.01, tf=15.0, r_fun=lambda t: 0.0,
                  cuantizar=False, p=sin_friccion)
    print(f"q(15 s) = {np.degrees(res['q'][-1]):.2f} grados (esperado: 30,68)")
