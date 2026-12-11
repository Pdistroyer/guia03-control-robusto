# -*- coding: utf-8 -*-
"""
controladores.py — Fábricas de controladores (diseños calculados una vez y en caché).
Todos usan el mismo T y la misma compensación de fricción (ec. 3.92 del libro).
"""
import os
import pickle
import warnings
import numpy as np

warnings.filterwarnings("ignore")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados", "disenos.pkl")
_D = {}


def _a_datos(o):
    """Convierte objetos LTI de python-control a tuplas serializables (y viceversa)."""
    import control as ct
    if isinstance(o, ct.TransferFunction):
        return ("__tf__", [list(map(np.asarray, o.num[0])), list(map(np.asarray, o.den[0]))], o.dt)
    if isinstance(o, ct.StateSpace):
        return ("__ss__", [np.asarray(m) for m in ct.ssdata(o)], o.dt)
    if isinstance(o, dict):
        return {k: _a_datos(v) for k, v in o.items()}
    return o


def _de_datos(o):
    import control as ct
    if isinstance(o, tuple) and len(o) == 3 and o[0] in ("__tf__", "__ss__"):
        return ct.tf(o[1][0][0], o[1][1][0], o[2]) if o[0] == "__tf__" else ct.ss(*o[1], o[2])
    if isinstance(o, dict):
        return {k: _de_datos(v) for k, v in o.items()}
    return o


def _cargar():
    if not _D and os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            _D.update(_de_datos(pickle.load(f)))
    return _D


def _guardar():
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(_a_datos(_D), f)


def diseno(nombre, rehacer=False):
    d = _cargar()
    if rehacer or nombre not in d:
        if nombre == "PID":
            from ctrl_pid import sintonizar
            x, hist = sintonizar()
            d["PID"] = dict(par=np.asarray(x), hist=[np.asarray(h) for h in hist])
        elif nombre == "Hinf":
            from ctrl_hinf import disenar
            d["Hinf"] = disenar()
        elif nombre == "LPV":
            from ctrl_lpv import disenar
            d["LPV"] = disenar()
        _guardar()
    return d[nombre]


def fab_pid(friccion=True):
    from ctrl_pid import PIDDiscreto
    from modelo import CompensadorFriccion
    c = PIDDiscreto(*diseno("PID")["par"])
    return CompensadorFriccion(c) if friccion else c


def fab_hinf(friccion=True):
    from ctrl_hinf import controlador
    return controlador(diseno("Hinf"), friccion)


def fab_lpv(friccion=True):
    from ctrl_lpv import ControladorLPV
    from modelo import CompensadorFriccion
    c = ControladorLPV(diseno("LPV"))
    return CompensadorFriccion(c) if friccion else c


def fab_rl(friccion=True):
    from ctrl_rl import ControladorResidual
    return ControladorResidual(friccion=friccion)


FABRICAS = dict(PID=fab_pid, Hinf=fab_hinf, LPV=fab_lpv, RL=fab_rl)
