# -*- coding: utf-8 -*-
"""
ctrl_pid.py — PID discreto de la ecuación (17) de la guía y su sintonía.

Ley de control (ponderación de referencia b, c = 0, filtro derivativo Tf,
anti-windup por cálculo hacia atrás con constante Tt):
    u = Kp (b r - y) + I - Kd * d/dt[ y/(Tf s + 1) ]
    dI/dt = Ki (r - y) + (u_sat - u)/Tt
Discretización: integral con Euler hacia adelante, derivada con Euler hacia
atrás (Åström y Hägglund, 2006, cap. 13).

Sintonía: optimización numérica del ITAE sobre la familia lineal (malla de Mo)
con restricciones M_s <= MS_MAX, sobreimpulso <= 4 % y t_s <= 3,5 s (márgenes
respecto a S1, S2 y S6). Método de Nelder-Mead desde un punto inicial SIMC.
"""
import numpy as np
import control as ct
from scipy.optimize import minimize
from modelo import T, planta, MALLA_MO, MO_NOM, frec

MS_MAX = 1.8
TF = 0.03                     # constante del filtro derivativo [s] (~3T)


class PIDDiscreto:
    def __init__(self, Kp, Ki, Kd, b=1.0, Tf=TF, Tt=None, Ts=T, nombre="PID"):
        self.Kp, self.Ki, self.Kd, self.b, self.Tf, self.Ts = Kp, Ki, Kd, b, Tf, Ts
        self.Tt = Tt if Tt is not None else (np.sqrt(Kd / Ki) if Kd > 0 else 0.5 * Kp / Ki)
        self.nombre = nombre
        self.ad = Tf / (Tf + Ts)
        self.bd = Kd / (Tf + Ts)
        self.reiniciar()

    def reiniciar(self):
        self.I = 0.0
        self.D = 0.0
        self.y_ant = None
        self.u = 0.0

    def paso(self, r, y, t):
        if self.y_ant is None:
            self.y_ant = y
        self.D = self.ad * self.D - self.bd * (y - self.y_ant)
        self.y_ant = y
        self.e = r - y
        self.u = self.Kp * (self.b * r - y) + self.I + self.D
        return self.u

    def aplicado(self, u_sat):
        self.I += self.Ts * (self.Ki * self.e + (u_sat - self.u) / self.Tt)

    def tf_lazo(self):
        """C(z) de la realimentación (de -y a u) para el análisis de lazo."""
        z = ct.tf([1, 0], [1], self.Ts)
        return self.Kp + self.Ki * self.Ts / (z - 1) + self.Kd * (z - 1) / ((self.Tf + self.Ts) * z - self.Tf)


# ----------------------------------------------------------------- sintonía
def _respuesta(par, Mo, t):
    """Respuestas discretas (ZOH + PID discreto) de r a y y de r a u."""
    Kp, Ki, Kd, b = par
    c = PIDDiscreto(Kp, Ki, Kd, b)
    z = ct.tf([1, 0], [1], T)
    C = c.tf_lazo()
    Fr = Kp * b + Ki * T / (z - 1)                     # ruta de la referencia
    G = ct.sample_system(planta(Mo), T, "zoh")
    Gyr = ct.minreal(Fr * G / (1 + C * G), verbose=False)
    Gur = ct.minreal(Fr / (1 + C * G), verbose=False)
    y = np.asarray(ct.step_response(Gyr, t).outputs).ravel()
    u = np.asarray(ct.step_response(Gur, t).outputs).ravel() * np.radians(45)
    return y, u, C, G


def costo(par, t=np.arange(0, 8 + T / 2, T), malla=MALLA_MO, detalle=False):
    """ITAE sumado sobre la malla + penalidades (M_s, Mp, ts, |u|max para 45 grados)."""
    Kp, Ki, Kd, b = par
    if min(Kp, Ki, Kd) <= 0 or not (0.0 < b <= 1.0):
        return 1e6
    wv = np.logspace(-2, np.log10(np.pi / T) - 1e-3, 1500)
    J, pen, info = 0.0, 0.0, []
    for Mo in malla:
        y, u, C, G = _respuesta(par, Mo, t)
        L = C * G
        Ms = np.max(np.abs(1 / (1 + frec(L, wv))))
        if np.any(np.abs(ct.poles(ct.feedback(L, 1))) >= 1):
            return 1e6
        e = 1 - y
        J += np.sum(t * np.abs(e)) * T
        Mp = max(0.0, y.max() - 1) * 100
        fuera = np.where(np.abs(e) > 0.02)[0]
        ts = t[fuera[-1]] if len(fuera) else 0.0
        pen += (50 * max(0, Mp - 4) ** 2 + 50 * max(0, ts - 3.5) ** 2
                + 1e3 * max(0, Ms - MS_MAX) ** 2 + 1e2 * max(0, np.abs(u).max() - 1.2) ** 2)
        info.append((Mo, Mp, ts, Ms, np.abs(u).max()))
    return (J + pen, info) if detalle else J + pen


def sintonizar(x0=None, verbose=True, arranques=((2.0, 2.0, 0.3, 0.5), (1.0, 3.0, 0.15, 0.7),
                                                   (3.0, 8.0, 0.3, 0.3))):
    """Nelder-Mead multiarranque; devuelve el mejor punto y el historial de cada arranque."""
    mejor, historial = None, []
    for x0 in ([x0] if x0 is not None else arranques):
        x, h = _nm(list(x0), verbose)
        historial.append(h)
        if mejor is None or costo(x) < costo(mejor):
            mejor = x
    if verbose:
        print("PID elegido:", np.round(mejor, 4), "costo", costo(mejor))
    return mejor, historial


def _nm(x0, verbose=True):
    hist = []
    res = minimize(lambda x: costo(x, malla=MALLA_MO[::3]), x0, method="Nelder-Mead",
                   callback=lambda xk: hist.append(xk.copy()),
                   options=dict(maxiter=300, xatol=1e-3, fatol=1e-3))
    if verbose:
        print("  arranque", np.round(x0, 3), "->", np.round(res.x, 4), "costo %.4f" % res.fun, "iter", res.nit)
    return res.x, hist


if __name__ == "__main__":
    x, h = sintonizar()
    J, info = costo(x, detalle=True)
    for fila in info:
        print("Mo=%.4f  Mp=%.2f%%  ts=%.2f s  Ms=%.2f  umax=%.2f V" % fila)
