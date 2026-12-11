# -*- coding: utf-8 -*-
"""
ctrl_hinf.py — Síntesis H-infinito por sensibilidad mixta (ecuación 11 de la guía).

Pasos:
  1) Ponderaciones W_P (desempeño), W_U (esfuerzo) y W_T (cota de incertidumbre).
  2) Planta aumentada con control.augw y síntesis con control.hinfsyn (Glover-Doyle).
  3) Verificación del signo de la realimentación (polos de lazo cerrado).
  4) Reducción de orden: residualización del modo rápido espurio (|p| > 1e4 rad/s) y
     análisis de los valores singulares de Hankel.
  5) Discretización Tustin con predistorsión en la frecuencia de cruce.
  6) Implementación en forma de observador (anti-windup) + prefiltro de 2 GDL.
"""
import numpy as np
import control as ct
from modelo import (T, MO_NOM, planta, W_P, W_T, frec, margenes, ControladorEE,
                    ganancia_aw, CompensadorFriccion)

# Parámetros de diseño (justificación en la tesis, capítulo V)
PARAM = dict(M=2.0, wB=1.8, A=1e-4,       # W_P: pico de |S|, ancho de banda, error est.
             ku=0.05,                     # W_U: |KS| <= 20 V/rad
             r0=0.6, rinf=4.0, wcT=12.0,  # W_T: cubre l_m(w) total (paramétrico + dinámico)
             tauf=0.15)                   # prefiltro de referencia 1/(tauf s + 1)^2


def quita_modos_rapidos(K, wmax=1e4):
    """Residualiza (matchdc) los modos con |Re(p)| > wmax: polos 'en el infinito' del central."""
    Km, _ = ct.canonical_form(ct.ss(K), "modal")
    idx = [i for i in range(Km.nstates) if abs(Km.A[i, i]) > wmax]
    return (ct.modred(Km, idx, "matchdc") if idx else Km), idx


def disenar(par=PARAM, verbose=False):
    G0 = planta(MO_NOM)
    WP = W_P(par["M"], par["wB"], par["A"])
    WU = ct.tf([par["ku"]], [1])
    WTs = W_T(par["r0"], par["rinf"], par["wcT"])
    P = ct.augw(G0, WP, WU, WTs)
    K, CL, gam, rcond = ct.hinfsyn(P, 1, 1)
    # convención de signo: python-control arma v = r - y (e) y u = K v -> realimentación negativa
    polos_cl = ct.poles(ct.feedback(G0 * K, 1))
    assert np.all(polos_cl.real < 0), "convención de signo incorrecta"
    Kr, quitados = quita_modos_rapidos(K)
    hsv = np.real(ct.hankel_singular_values(ct.ss(Kr)))
    Kc = ct.sample_system(Kr, T, "tustin")
    wc = margenes(Kc, MO_NOM)["wc"]
    Kd = ct.sample_system(Kr, T, "tustin", prewarp_frequency=wc)
    F = ct.sample_system(ct.tf([1], [par["tauf"]**2, 2 * par["tauf"], 1]), T, "zoh")
    info = dict(K=K, Kr=Kr, Kd=Kd, F=F, gamma=gam, WP=WP, WU=WU, WT=WTs,
                orden_completo=K.nstates, orden_reducido=Kr.nstates, wc=wc,
                polos_K=ct.poles(K), polos_cl=polos_cl, hsv=hsv, modos_quitados=len(quitados))
    if verbose:
        print("gamma = %.4f | orden %d -> %d | wc = %.2f rad/s" % (gam, K.nstates, Kr.nstates, wc))
    return info


def controlador(info=None, friccion=True):
    info = info or disenar()
    c = ControladorEE(info["Kd"], ganancia_aw(info["Kd"], 0.6), info["F"], nombre="Hinf")
    return CompensadorFriccion(c) if friccion else c


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    inf = disenar(verbose=True)
    print("polos de K:", np.round(inf["polos_K"], 4))
    print("valores singulares de Hankel (K reducido):", np.round(inf["hsv"], 4))
