# -*- coding: utf-8 -*-
"""
preguntas_guia.py — Respuestas numéricas a las cinco preguntas guía (sección 7).

PG1 reproduce línea por línea el programa ejem7_5.m del libro (Rojas-Moreno, 2001, pp. 365-367):
T = 0,05 s, nominal Mo = 0, planta Mo = 0,045 kg, q~ = (z^2+a1 z+a2)/((b1+b2) z^2),
f = (1-a) z/(z-a), W = 0,5/|1 - pn q~| y M = |q la| + |(1 - pn q) W|, con la malla del
programa (w = 0:pi/T en pasos de 1, z = exp(i w)) y con la malla corregida (z = exp(j w T),
logarítmica). Con a = 0,955 se reproduce la figura 7.5(b) del libro.
"""
import numpy as np
import control as ct
from servo_base import PAR, coeficientes
from modelo import (T, MO_NOM, MALLA_FINA, W, planta, planta_con_L, frec, lm_parametrico,
                    lm_dinamica, W_T, L_PROG, L_TABLA)

T_LIBRO = 0.05                 # ejem7_1.m y ejem7_5.m


# ------------------------------------------------------------------- PG1
def _poly(sys):
    return np.trim_zeros(np.asarray(sys.num[0][0], float), "f"), np.asarray(sys.den[0][0], float)


def ejem7_5(alfa, w, z_de_w, Ts=T_LIBRO):
    """Condiciones del programa ejem7_5.m evaluadas en las frecuencias w (rad/s)."""
    p, pn = planta(0.045), planta(0.0)
    bp, ap = _poly(ct.sample_system(p, Ts, "zoh"))
    b, a = _poly(ct.sample_system(pn, Ts, "zoh"))
    Kp, (_, ap_c, bp_c) = p.num[0][0][-1], p.den[0][0]
    Kn, (_, an_c, bn_c) = pn.num[0][0][-1], pn.den[0][0]
    s, z = 1j * w, z_de_w(w)
    pnz, pz = np.polyval(b, z) / np.polyval(a, z), np.polyval(bp, z) / np.polyval(ap, z)
    qt = np.polyval(a, z) / (b.sum() * z**2)
    f = (1 - alfa) * z / (z - alfa)
    lmz = (pz - pnz) / pnz
    margen_RS_dB = 20 * np.log10(1 / np.abs(pnz * qt * lmz)) - 20 * np.log10(np.abs(f))   # > 0: RS
    PN, P = Kn / (s**2 + an_c * s + bn_c), Kp / (s**2 + ap_c * s + bp_c)
    q = qt * f
    with np.errstate(divide="ignore", invalid="ignore"):
        W = 0.5 / np.abs(1 - PN * qt)
        M = np.abs(q * (P - PN)) + np.abs((1 - PN * q) * W)
    return margen_RS_dB, M


def pg1(alfas=(0.9, 0.955), Ts=T_LIBRO):
    out = {}
    w_libro = np.arange(0, np.pi / Ts + 1e-9, 1.0)                 # w = 0:pi/T, paso 1
    w_ok = np.logspace(-3, np.log10(np.pi / Ts) - 1e-4, 4000)       # malla corregida
    for a in alfas:
        res = {}
        for nombre, ww, zf in (("libro", w_libro, lambda w: np.exp(1j * w)),
                               ("correcto", w_ok, lambda w: np.exp(1j * w * Ts))):
            rs, M = ejem7_5(a, ww, zf, Ts)
            k = np.nanargmax(M[1:]) + 1 if nombre == "libro" else np.nanargmax(M)
            res[nombre] = dict(w=ww, RS=rs, M=M, M_dB=20 * np.log10(M), RS_min_dB=np.nanmin(rs[1:]),
                               M_max=M[k], M_max_dB=20 * np.log10(M[k]), w_Mmax=ww[k])
        res["omega_real"] = np.abs(np.angle(np.exp(1j * w_libro))) / Ts
        out[a] = res
    # límite de M cuando w -> 0 (independiente de alfa) y barrido de alfa en la malla corregida
    barrido = [(a, ejem7_5(a, w_ok, lambda w: np.exp(1j * w * Ts), Ts)[1].max())
               for a in np.round(np.arange(0.0, 0.99, 0.05), 2)]
    out["barrido_alfa"] = barrido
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
