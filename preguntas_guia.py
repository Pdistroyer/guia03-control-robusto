# -*- coding: utf-8 -*-
"""
preguntas_guia.py — Respuestas numéricas a las cinco preguntas guía (sección 7).

Importante (PG1): los programas ejem7_1.m / ejem7_5.m del libro NO se reproducen en la
guía. Aquí se reconstruye el diseño CMI con la estructura que la guía describe
(secc. 2.8): p~ = ZOH{G(s; Mo=0)}, q~ = inversa de la parte invertible de p~ y
f(z) = (1 - a) z / (z - a). El período T_LIBRO y la ponderación de desempeño W_CMI
son SUPUESTOS que el grupo debe reemplazar por los valores de las pp. 354-368 del libro.
"""
import numpy as np
import control as ct
from servo_base import PAR, coeficientes
from modelo import (T, MO_NOM, MALLA_FINA, W, planta, planta_con_L, frec, lm_parametrico,
                    lm_dinamica, W_T, W_P, L_PROG, L_TABLA)

T_LIBRO = 0.01                 # SUPUESTO: reemplazar por el T de ejem7_5.m
W_CMI = W_P(2.0, 1.8)          # SUPUESTO: reemplazar por la ponderación del ejemplo 7.5


# ------------------------------------------------------------------- PG1
def cmi_libro(alfa, Ts=T_LIBRO):
    pz = ct.sample_system(planta(0.0), Ts, "zoh")
    num, den = pz.num[0][0], pz.den[0][0]               # p~ = (b1 z + b0)/(z^2 + a1 z + a0)
    b = np.trim_zeros(num, "f")
    # q~: inversa de p~ con el cero cercano a -1 reemplazado por su ganancia en z = 1
    qz = ct.tf(den, [np.sum(b), 0, 0], Ts) if len(b) == 2 else ct.tf(den, [np.sum(b), 0], Ts)
    f = ct.tf([1 - alfa, 0], [1, -alfa], Ts)
    lm2 = lambda zz: np.abs(frec_z(ct.sample_system(planta(0.045), Ts, "zoh"), zz) / frec_z(pz, zz) - 1)
    return pz, qz, f, lm2


def frec_z(sys, z):
    return np.asarray(sys(z)).ravel()


def pg1(alfas=(0.9, 0.955), Ts=T_LIBRO):
    out = {}
    w_libro = np.arange(0, np.pi / Ts + 1e-9, 1.0)          # w = 0:pi/T, paso 1 (programa)
    z_libro = np.exp(1j * w_libro)                           # z = exp(s), s = i*w  (ERROR)
    w_ok = np.logspace(-2, np.log10(np.pi / Ts) - 1e-4, 4000)
    z_ok = np.exp(1j * w_ok * Ts)                            # z = exp(j w T)       (correcto)
    Wd = ct.sample_system(W_CMI, Ts, "tustin")
    for a in alfas:
        pz, qz, f, lm2 = cmi_libro(a, Ts)
        res = {}
        for nombre, zz, ww in (("libro", z_libro, w_libro), ("correcto", z_ok, w_ok)):
            Tn = frec_z(pz * qz * f, zz)
            l = lm2(zz)
            rs = np.abs(Tn) * l                                # |p~ q~ f l_m| < 1  (7.47)
            rp = rs + np.abs(1 - Tn) * np.abs(frec_z(Wd, zz))   # forma CMI de (9)  (7.51)
            res[nombre] = dict(w=ww, RS=rs, RP=rp, RS_max=rs.max(), RP_max=rp.max(),
                               w_RPmax=ww[rp.argmax()])
        # frecuencia física realmente evaluada por el programa: Omega = angulo(z)/T
        res["omega_real"] = np.abs(np.angle(z_libro)) / Ts
        out[a] = res
    return out


# ------------------------------------------------------------------- PG2
def pg2(nominales=(0.0, 0.0225, MO_NOM, 0.045)):
    out = {}
    for Mo0 in nominales:
        lm, arg = lm_parametrico(Mo0)
        lm_libro = np.abs(frec(planta(0.045)) / frec(planta(Mo0)) - 1) if Mo0 != 0.045 else \
            np.abs(frec(planta(0.0)) / frec(planta(Mo0)) - 1)
        extremo = np.isin(np.round(arg, 6), [0.0, 0.045])
        # mejor W_T de primer orden que cubre l_m total y su frecuencia de cruce de 1
        lt = lm + lm_dinamica(L=L_TABLA, Mo=Mo0) + lm * lm_dinamica(L=L_TABLA, Mo=Mo0)
        mejor = None
        for r0 in np.arange(0.3, 1.5, 0.02):
            for ri in (2, 3, 4, 5):
                for wc in np.arange(1, 40, 0.25):
                    wt = np.abs(frec(W_T(min(r0, 0.99), ri, wc))) if r0 < 1 else None
                    if wt is not None and np.all(wt[W < np.pi / T] >= 1.05 * lt[W < np.pi / T]):
                        if mejor is None or wc > mejor[2]:
                            mejor = (r0, ri, wc)
        out[Mo0] = dict(lm=lm, lm_dos_plantas=lm_libro, Mo_peor=arg, peor_en_extremo=extremo.mean(),
                        lm_max=lm.max(), lm0=lm[0], WT=mejor, cruce=None if mejor is None else mejor[2])
    return out


# ------------------------------------------------------------------- PG3
def pg3():
    p = dict(PAR)
    filas = []
    base = coeficientes(0.045, p)[0]
    M_R2 = coeficientes(0.045, dict(p, Ro=0.02))[0]
    filas.append(("Ro 0,01 -> 0,02 m", "M(Mo=0,045)", base, M_R2, 100 * (M_R2 / base - 1)))
    for Lval, nm in ((L_PROG, "programas"), (L_TABLA, "tabla 3.2")):
        polo = p["R"] / Lval
        e10 = np.abs(frec(planta_con_L(0.0, Lval), np.array([10.0])) / frec(planta(0.0), np.array([10.0])) - 1)[0]
        e50 = np.abs(frec(planta_con_L(0.0, Lval), np.array([50.0])) / frec(planta(0.0), np.array([50.0])) - 1)[0]
        filas.append(("L = %.2e H (%s)" % (Lval, nm), "polo R/L [rad/s]; error rel. en 10 y 50 rad/s",
                      polo, e10, e50))
    kt = coeficientes(0.0)[3]
    filas.append(("Cc 0,15 -> 0,25 N m", "tensión equivalente [V]", 0.15 / kt, 0.25 / kt, 100 * (0.25 / 0.15 - 1)))
    M0, M45 = coeficientes(0.0)[0], coeficientes(0.045)[0]
    filas.append(("J = 0,007047 kg m2 (secc. 7.6.6)", "M(Mo=0), M(Mo=0,045) [kg m2]", M0, M45, 0.007047 / M0))
    # efecto de usar J en lugar de M sobre Kp y ap (Mo = 0)
    _, N0, Bt, kt = coeficientes(0.0)
    filas.append(("Kp, ap con J en vez de M", "Kp(M), Kp(J)", kt / M0, kt / 0.007047, (kt / 0.007047) / (kt / M0)))
    return filas


# ------------------------------------------------------------------- PG4
def pg4(q_grados=45.0, Cc=PAR["Cc"]):
    out = {}
    for Mo in (0.0, 0.045):
        M, N, Bt, kt = coeficientes(Mo)
        u = N * np.sin(np.radians(q_grados)) / kt
        out[Mo] = dict(u_eq=u, u_min=u - Cc / kt, u_max=u + Cc / kt, tau_grav=N * np.sin(np.radians(q_grados)))
    out["u_libro"] = 0.14
    out["Mo_compatible"] = None
    # Mo que hace u_eq = 0,14 V sin fricción
    from scipy.optimize import brentq
    g = lambda Mo: coeficientes(Mo)[1] * np.sin(np.radians(q_grados)) / coeficientes(Mo)[3] - 0.14
    out["Mo_para_0p14"] = brentq(g, -0.05, 0.045) if g(-0.05) * g(0.045) < 0 else None
    return out


# ------------------------------------------------------------------- PG5
def pg5(q0s=(0, 30, 45, 60, 90), cargas=(0.0, 0.045)):
    filas = []
    for q0 in q0s:
        for Mo in cargas:
            G = planta(Mo, q0=np.radians(q0))
            pol = ct.poles(G)
            Kp, ap, bp = G.num[0][0][-1], G.den[0][0][1], G.den[0][0][2]
            wn = np.sqrt(bp) if bp > 0 else 0.0
            filas.append(dict(q0=q0, Mo=Mo, bp=bp, wn=wn, zeta=ap / (2 * wn) if wn > 0 else np.inf,
                              G0=Kp / bp if bp > 1e-9 else np.inf, polos=pol))
    # error relativo respecto del nominal (q0 = 0, Mo nominal) incluyendo q0 hasta 90 grados
    G0 = frec(planta(MO_NOM))
    lm_q = np.max([np.abs(frec(planta(m, q0=np.radians(q))) / G0 - 1)
                   for m in MALLA_FINA[::10] for q in np.linspace(0, 89.9, 30)], axis=0)
    return filas, lm_q
