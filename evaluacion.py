# -*- coding: utf-8 -*-
"""
evaluacion.py — Protocolo de evaluación E1 a E8 (sección 5 de la guía).

Todos los escenarios usan el mismo período T y la planta común servo_base.py.
E1 y E2 usan el modelo lineal (20) con el mismo lazo muestreado (ZOH, saturación).
"""
import time
import numpy as np
from servo_base import PAR, Q_ENC, coeficientes, simular
from modelo import T, SUB, MO_NOM
from indices import indices_escalon, desviacion_disturbio, cumple_S123

R45, R90 = np.radians(45), np.radians(90)
MALLA_E2 = np.round(np.arange(0, 0.0451, 0.005), 4)
EXTREMOS = (0.0, 0.045)


# ----------------------------------------------------------- envolturas
class Cronometrado:
    """Mide el tiempo de cómputo por muestra (paso + aplicado) del controlador."""
    def __init__(self, c):
        self.c, self.tiempos = c, []
        self.nombre = getattr(c, "nombre", "ctrl")

    def reiniciar(self):
        self.c.reiniciar()
        self.tiempos = []

    def paso(self, r, y, t):
        t0 = time.perf_counter()
        u = self.c.paso(r, y, t)
        self._t = time.perf_counter() - t0
        return u

    def aplicado(self, u):
        t0 = time.perf_counter()
        if hasattr(self.c, "aplicado"):
            self.c.aplicado(u)
        self.tiempos.append(self._t + time.perf_counter() - t0)


class RetardoUnaMuestra:
    """E8: la planta recibe la señal calculada en la muestra anterior."""
    def __init__(self, c):
        self.c = c
        self.nombre = getattr(c, "nombre", "ctrl")

    def reiniciar(self):
        self.c.reiniciar()
        self.u_ant = 0.0

    def paso(self, r, y, t):
        self.u_nuevo = self.c.paso(r, y, t)
        u, self.u_ant = self.u_ant, self.u_nuevo
        return u

    def aplicado(self, u_sat):
        if hasattr(self.c, "aplicado"):
            self.c.aplicado(float(np.clip(self.u_nuevo, -PAR["u_max"], PAR["u_max"])))


# ------------------------------------------------- simulación modelo lineal
def simular_lineal(ctrl, Ts, tf, r_fun, Mo=MO_NOM, sub=SUB, p=PAR):
    """Mismo lazo que servo_base.simular, con el modelo lineal (20) (sin fricción ni ruido)."""
    M, N, Bt, kt = coeficientes(Mo, p)
    f = lambda x, u: np.array([x[1], (kt * u - N * x[0] - Bt * x[1]) / M])
    n = int(round(tf / Ts)); h = Ts / sub
    t = np.arange(n + 1) * Ts
    x = np.zeros(2)
    reg = {k: np.zeros(n + 1) for k in ("r", "q", "w", "y", "u", "acc")}
    ctrl.reiniciar()
    for k, tk in enumerate(t):
        r = r_fun(tk)
        u = float(np.clip(ctrl.paso(r, x[0], tk), -p["u_max"], p["u_max"]))
        if hasattr(ctrl, "aplicado"):
            ctrl.aplicado(u)
        reg["r"][k], reg["q"][k], reg["w"][k], reg["y"][k], reg["u"][k] = r, x[0], x[1], x[0], u
        reg["acc"][k] = f(x, u)[1]
        for _ in range(sub):
            k1 = f(x, u); k2 = f(x + h / 2 * k1, u); k3 = f(x + h / 2 * k2, u); k4 = f(x + h * k3, u)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    reg["t"] = t
    return reg


# ---------------------------------------------------- perfil de E5 (fig. 9)
def r_E5(t):
    return np.radians(0 if t < 1 else 45 if t < 11 else 90 if t < 21 else 30 if t < 31 else 0)


def Mo_E5(t):
    return 0.0 if t < 15 else 0.045


def td_E5(t):
    return 0.05 if 25 <= t < 28 else 0.0


# (t0, r0, r1, t1): cada cambio se evalúa hasta la siguiente perturbación o cambio,
# para que el ts de S8 no incluya la respuesta a la carga (t = 15 s) ni al torque (25 s)
CAMBIOS_E5 = [(1, 0, 45, 11), (11, 45, 90, 15), (21, 90, 30, 25), (31, 30, 0, 40)]


# ---------------------------------------------------------------- escenarios
def _fila(esc, nombre, caso, ind, extra=None):
    d = dict(escenario=esc, controlador=nombre, caso=caso, **ind)
    d.update(extra or {})
    return d


def E1(fab):
    # modelo lineal sin fricción: la compensación de fricción no se activa (friccion=False)
    c = Cronometrado(fab(friccion=False))
    reg = simular_lineal(c, T, 10, lambda t: R45, Mo=MO_NOM)
    ind = indices_escalon(reg, r0=0, r1=45)
    return [_fila("E1", c.nombre, "Mo=%.4f" % MO_NOM, ind, dict(t_comp_us=1e6 * np.mean(c.tiempos)))], {"E1": reg}


def E2(fab):
    filas, regs = [], {}
    for Mo in MALLA_E2:
        c = fab(friccion=False)
        reg = simular_lineal(c, T, 10, lambda t: R45, Mo=Mo)
        filas.append(_fila("E2", c.nombre, "Mo=%.3f" % Mo, indices_escalon(reg, r0=0, r1=45)))
        regs["E2_%.3f" % Mo] = reg
    return filas, regs


def _no_lineal(esc, fab, r, tf=10.0, envoltura=None, **kw):
    filas, regs = [], {}
    for Mo in EXTREMOS:
        c = fab()
        c = envoltura(c) if envoltura else c
        reg = simular(c, T, tf, lambda t: r, Mo_fun=lambda t: Mo, sub=SUB, **kw)
        filas.append(_fila(esc, getattr(c, "nombre", ""), "Mo=%.3f" % Mo,
                           indices_escalon(reg, r0=0, r1=np.degrees(r))))
        regs["%s_%.3f" % (esc, Mo)] = reg
    return filas, regs


def E3(fab):
    return _no_lineal("E3", fab, R45)


def E4(fab):
    return _no_lineal("E4", fab, R90)


def E6(fab):
    filas, regs = [], {}
    for Mo in EXTREMOS:
        c = fab()
        reg = simular(c, T, 20, lambda t: R45, Mo_fun=lambda t: Mo,
                      td_fun=lambda t: 0.05 if t >= 10 else 0.0, sub=SUB)
        ind = indices_escalon(reg, t0=10, r0=45, r1=45)
        ind.update(desviacion_disturbio(reg, 10, 20, 45))
        filas.append(_fila("E6", c.nombre, "Mo=%.3f" % Mo, ind))
        regs["E6_%.3f" % Mo] = reg
    return filas, regs


def E5(fab, semilla=1):
    c = fab()
    reg = simular(c, T, 40, r_E5, Mo_fun=Mo_E5, td_fun=td_E5, sigma_ruido=np.radians(0.05),
                  cuantizar=True, sub=SUB, semilla=semilla)
    filas = []
    for t0, a, b, t1 in CAMBIOS_E5:
        ind = indices_escalon(reg, t0=t0, t1=t1, r0=a, r1=b, ventana_ess=2.0)
        filas.append(_fila("E5", c.nombre, "%d->%d" % (a, b), ind))
    # perturbaciones dentro del perfil: carga (t = 15 s) y torque (25 a 28 s)
    d1 = desviacion_disturbio(reg, 15, 21, 90)
    d2 = desviacion_disturbio(reg, 25, 31, 30)
    filas.append(_fila("E5", c.nombre, "carga t=15", dict(dev_max=d1["dev_max"], t_retorno=d1["t_retorno"])))
    filas.append(_fila("E5", c.nombre, "torque 25-28", dict(dev_max=d2["dev_max"], t_retorno=d2["t_retorno"])))
    ind = indices_escalon(reg, t0=0, r0=0, r1=0)
    filas.append(_fila("E5", c.nombre, "global", {k: ind[k] for k in ("IAE", "ISE", "ITAE", "umax", "energia", "TV", "sat")}))
    return filas, {"E5": reg}


def E8(fab):
    return _no_lineal("E8", fab, R45, envoltura=RetardoUnaMuestra)


# ----------------------------------------------------------------- Monte Carlo
def muestras_MC(n=200, semilla=2026):
    rng = np.random.default_rng(semilla)
    out = []
    for _ in range(n):
        p = dict(PAR)
        for k in ("R", "K", "E", "bm", "Cc"):
            p[k] = PAR[k] * rng.uniform(0.9, 1.1)
        out.append((rng.uniform(0, 0.045), p))
    return out


def _corrida_MC(args):
    fab, Mo, p = args
    c = fab()
    reg = simular(c, T, 10, lambda t: R45, Mo_fun=lambda t: Mo, sub=SUB, p=p)
    ind = indices_escalon(reg, r0=0, r1=45)
    ind["Mo"] = Mo
    ind["cumple"] = cumple_S123(ind)
    return ind


def E7(fab, n=200, procesos=2):
    import multiprocessing as mp
    args = [(fab, Mo, p) for Mo, p in muestras_MC(n)]
    with mp.get_context("fork").Pool(procesos) as pool:
        res = pool.map(_corrida_MC, args)
    return res


ESCENARIOS = dict(E1=E1, E2=E2, E3=E3, E4=E4, E5=E5, E6=E6, E8=E8)
