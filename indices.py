# -*- coding: utf-8 -*-
"""indices.py — Índices de desempeño calculados por código (sección 5 de la guía)."""
import numpy as np
from servo_base import PAR

UMAX = PAR["u_max"]


def indices_escalon(reg, t0=0.0, t1=None, r0=None, r1=None, banda=0.02, ventana_ess=2.0):
    """
    Índices de un cambio de referencia de r0 a r1 que ocurre en t0, evaluado hasta t1.
    Ángulos en grados en la salida. Si la respuesta no entra a la banda, ts = inf.
    """
    t = reg["t"]
    t1 = t[-1] if t1 is None else t1
    m = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
    tt, q, r, u = t[m] - t0, np.degrees(reg["q"][m]), np.degrees(reg["r"][m]), reg["u"][m]
    r0 = q[0] if r0 is None else r0
    r1 = r[-1] if r1 is None else r1
    paso = r1 - r0
    e = r - q
    if abs(paso) > 1e-9:
        Mp = max(0.0, ((q - r1) * np.sign(paso)).max() / abs(paso) * 100)
        fuera = np.where(np.abs(q - r1) > banda * abs(paso))[0]
        ts = 0.0 if len(fuera) == 0 else (tt[fuera[-1] + 1] if fuera[-1] + 1 < len(tt) else np.inf)
    else:
        Mp, ts = 0.0, 0.0
    ess = np.mean(np.abs(e[tt >= tt[-1] - ventana_ess]))
    dt = np.diff(reg["t"][:2])[0]
    erad = np.radians(e)
    return dict(Mp=Mp, ts=ts, ess=ess,
                IAE=np.sum(np.abs(erad)) * dt, ISE=np.sum(erad**2) * dt,
                ITAE=np.sum(tt * np.abs(erad)) * dt,
                umax=np.abs(u).max(), energia=np.sum(u**2) * dt,
                TV=np.sum(np.abs(np.diff(u))), sat=100 * np.mean(np.abs(u) >= UMAX - 1e-9))


def desviacion_disturbio(reg, t_ini, t_fin, ref_grados, tol=0.5):
    """Desviación máxima tras el disturbio y tiempo de retorno a +-tol grados."""
    t = reg["t"]
    m = (t >= t_ini) & (t <= t_fin)
    q = np.degrees(reg["q"][m])
    dev = np.abs(q - ref_grados)
    fuera = np.where(dev > tol)[0]
    tr = 0.0 if len(fuera) == 0 else (t[m][fuera[-1] + 1] - t_ini if fuera[-1] + 1 < m.sum() else np.inf)
    return dict(dev_max=dev.max(), t_retorno=tr)


def cumple_S123(ind):
    return ind["Mp"] <= 5.0 and ind["ts"] <= 4.0 and ind["ess"] <= 0.5
