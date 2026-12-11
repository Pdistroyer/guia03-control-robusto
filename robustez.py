# -*- coding: utf-8 -*-
"""
robustez.py — Análisis de robustez (ítems 5c, 8 y S5/S6 de la guía).

  * barrido en frecuencia de |S|, |T|, |KS| y de |W_P S|, |W_T T| sobre la malla de Mo,
  * M_s, márgenes de ganancia/fase y margen de retardo por controlador y por Mo,
  * prueba analítica de S5 con LMI: estabilidad cuadrática del lazo cerrado sobre el
    politopo (theta1, s, phi) que contiene a TODA la familia de Mo y a la no linealidad
    gravitatoria (|q| <= 115 grados), para PID y H-inf (versiones continuas).
"""
import itertools
import numpy as np
import cvxpy as cp
import control as ct
from modelo import T, MALLA_MO, MO_NOM, planta, frec, lazo, margenes
from ctrl_lpv import constantes, lti_congelado

WV = np.logspace(-2, np.log10(np.pi / T) - 1e-3, 1500)


def ctrl_lineal(nombre, d, q0=0.0):
    """Controlador discreto equivalente (convención u = K e) de cada diseño lineal."""
    if nombre == "PID":
        from ctrl_pid import PIDDiscreto
        return PIDDiscreto(*d["par"]).tf_lazo()
    if nombre == "Hinf":
        return d["Kd"]
    if nombre == "LPV":
        return lti_congelado(d, np.cos(q0))           # ganancia planificada en el punto q0
    raise ValueError(nombre)


def barrido(K, mallas=MALLA_MO, q0=0.0):
    """Lazo congelado en el punto de operación q0 para cada Mo de la malla."""
    out = []
    for Mo in mallas:
        L, S, Tc, KS = lazo(K, Mo, q0)
        out.append(dict(Mo=Mo, S=np.abs(frec(S, WV)), T=np.abs(frec(Tc, WV)), KS=np.abs(frec(KS, WV)),
                        **margenes(K, Mo, q0)))
    return out


def condiciones_hinf(dH, mallas=MALLA_MO):
    """|W_P S|, |W_T T| y su suma para cada Mo con el K discreto (lazo muestreado)."""
    WP, WT = np.abs(frec(dH["WP"], WV)), np.abs(frec(dH["WT"], WV))
    res = []
    for Mo in mallas:
        _, S, Tc, _ = lazo(dH["Kd"], Mo)
        s, t = np.abs(frec(S, WV)), np.abs(frec(Tc, WV))
        res.append(dict(Mo=Mo, WPS=WP * s, WTT=WT * t, RP=WP * s + WT * t))
    # condiciones nominales (7)-(9): S y T del modelo nominal con la cota W_T
    _, S0, T0, _ = lazo(dH["Kd"], MO_NOM)
    s0, t0 = np.abs(frec(S0, WV)), np.abs(frec(T0, WV))
    nom = dict(RS=np.max(WT * t0), NP=np.max(WP * s0), RP=np.max(WP * s0 + WT * t0))
    return res, nom


# ------------------------------------------------------- LMI de estabilidad (S5)
def _planta_ss_param(t1, s, ph, k):
    """Planta (q, w) con u como entrada: A afín en (theta1, s, phi)."""
    A = np.array([[0, 1], [-(k["c0"] * s + k["c1"] * ph), -k["Bt"] * t1]])
    B = np.array([[0], [k["kt"] * t1]])
    return A, B


def lazo_cerrado_param(Kc, t1, s, ph, k):
    """A_cl de la planta paramétrica con el controlador continuo Kc (u = Kc (r - q))."""
    A, B = _planta_ss_param(t1, s, ph, k)
    Ak, Bk, Ck, Dk = (np.atleast_2d(m) for m in ct.ssdata(ct.ss(Kc)))
    C = np.array([[1.0, 0.0]])
    nk = Ak.shape[0]
    top = np.hstack([A - B @ Dk @ C, B @ Ck])
    bot = np.hstack([-Bk @ C, Ak])
    return np.vstack([top, bot]) if nk else A - B @ Dk @ C


def lmi_estabilidad_cuadratica(Kc, eps=1e-4, solo_q0_cero=False):
    """
    Busca P > 0 común con A_cl,i^T P + P A_cl,i < 0 en los vértices del politopo.
    solo_q0_cero=True: familia de Mo linealizada en q0 = 0 (2 vértices, s = 1, phi = theta1);
    False: familia de Mo y de puntos de operación |q0| <= 100 grados (8 vértices).
    """
    k = constantes()
    if solo_q0_cero:
        vert = [(t1, 1.0, t1) for t1 in k["th1"]]
    else:
        vert = list(itertools.product(k["th1"], k["s"], k["phi"]))
    Acl = [lazo_cerrado_param(Kc, *v, k) for v in vert]
    n = Acl[0].shape[0]
    P = cp.Variable((n, n), symmetric=True)
    cons = [P >> np.eye(n)] + [A.T @ P + P @ A << -eps * np.eye(n) for A in Acl]
    prob = cp.Problem(cp.Minimize(0), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS, max_iters=20000)
    max_re = max(np.linalg.eigvals(A).real.max() for A in Acl)
    return dict(estado=prob.status, max_re_vertices=max_re, n=n, vertices=len(vert))


def pid_continuo(par, Tf=0.03):
    Kp, Ki, Kd, b = par
    s = ct.tf("s")
    return ct.ss(Kp + Ki / s + Kd * s / (Tf * s + 1))


def hinf_continuo(dH):
    """K reducido continuo; el polo -6e-4 se mantiene (estable)."""
    return ct.ss(dH["Kr"])
