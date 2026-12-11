# -*- coding: utf-8 -*-
"""
modelo.py — Modelos lineales, incertidumbre y utilidades de análisis en frecuencia.

Se apoya en servo_base.py (planta común, sin cambios). Contiene:
  * familia lineal G(s; Mo) y modelo completo con inductancia,
  * error relativo de modelado l_m(w) y ponderación W_T(s),
  * funciones de sensibilidad, márgenes y M_s sobre la malla de Mo,
  * controlador discreto genérico en espacio de estados con anti-windup.
"""
import numpy as np
import control as ct
from servo_base import PAR, coeficientes

# ------------------------------------------------------------ decisiones base
T = 0.01                          # período de muestreo [s] (ver periodo_muestreo())
SUB = 50                          # subpasos RK4 por muestra -> h = 2e-4 s (ver nota)
MO_NOM = 0.0115                   # modelo nominal: minimiza max_w l_m(w) (kg)
MALLA_MO = np.linspace(0.0, 0.045, 10)          # malla de S5/S6 (10 valores)
MALLA_FINA = np.linspace(0.0, 0.045, 91)        # malla para l_m(w)
W = np.logspace(-2, 3, 1500)                    # rad/s
L_PROG, L_TABLA = 4.64e-3, 4.64e-2              # inductancia: programas / tabla 3.2


def planta(Mo, p=PAR, q0=0.0):
    """G(s) = Kp / (s^2 + ap s + bp) linealizada en q0 (bp = N cos(q0)/M)."""
    M, N, Bt, kt = coeficientes(Mo, p)
    return ct.tf([kt / M], [1.0, Bt / M, N * np.cos(q0) / M])


def planta_ss(Mo, p=PAR, q0=0.0):
    M, N, Bt, kt = coeficientes(Mo, p)
    A = np.array([[0.0, 1.0], [-N * np.cos(q0) / M, -Bt / M]])
    B = np.array([[0.0], [kt / M]])
    return A, B, np.array([[1.0, 0.0]]), np.zeros((1, 1))


def planta_con_L(Mo, L, p=PAR):
    """Modelo de tercer orden con la dinámica eléctrica (inductancia L)."""
    M, N, _, _ = coeficientes(Mo, p)
    B = p["n"]**2 * p["bm"] + p["bL"]
    n, K, E, R, Ka = p["n"], p["K"], p["E"], p["R"], p["Kact"]
    num = [n * K * Ka]
    den = np.polyadd(np.polymul([M, B, N], [L, R]), [0, 0, n**2 * K * E, 0])
    return ct.tf(num, den)


def frec(sys, w=W):
    """Respuesta en frecuencia compleja de un sistema SISO (continuo o discreto)."""
    return np.asarray(sys(1j * w if sys.dt in (0, None) else np.exp(1j * w * sys.dt))).ravel()


def lm_parametrico(Mo0=MO_NOM, malla=MALLA_FINA, w=W):
    """Ecuación (4): l_m(w) = max_Mo |G(jw;Mo)/G0(jw) - 1| y el Mo que lo produce."""
    G0 = frec(planta(Mo0), w)
    err = np.array([np.abs(frec(planta(m), w) / G0 - 1.0) for m in malla])
    return err.max(axis=0), malla[err.argmax(axis=0)]


def lm_dinamica(w=W, L=L_TABLA, Tm=T, Mo=MO_NOM):
    """Error relativo de la dinámica no modelada: inductancia + retardo 1,5T (ZOH + cómputo)."""
    ratio = frec(planta_con_L(Mo, L), w) / frec(planta(Mo), w)
    return np.abs(ratio * np.exp(-1j * w * 1.5 * Tm) - 1.0)


def lm_total(Mo0=MO_NOM, w=W, L=L_TABLA):
    lp, _ = lm_parametrico(Mo0, w=w)
    ld = lm_dinamica(w, L)
    return lp + ld + lp * ld          # |(1+d1)(1+d2) - 1| <= d1 + d2 + d1 d2


# ------------------------------------------------------------ ponderaciones
def W_T(r0=0.62, rinf=2.5, wcruce=40.0):
    """W_T = (tau s + r0)/((tau/rinf) s + 1); |W_T| ~ 1 en w = wcruce."""
    tau = np.sqrt((1 - r0**2) / (wcruce**2 * (1 - 1 / rinf**2)))   # |W_T(j wc)| = 1
    return ct.tf([tau, r0], [tau / rinf, 1.0])


def W_P(M=1.8, wB=2.5, A=1e-4):
    return ct.tf([1.0 / M, wB], [1.0, wB * A])


# ------------------------------------------------------------ análisis de lazo
def lazo(K, Mo, q0=0.0, discreto=True):
    """Devuelve L, S, T, KS para la planta Mo (discretizada con ZOH si K es discreto)."""
    G = planta(Mo, q0=q0)
    if discreto and K.dt not in (0, None):
        G = ct.sample_system(G, K.dt, "zoh")
    L = G * K
    S = ct.feedback(1, L)
    Tc = ct.feedback(L, 1)
    KS = ct.feedback(K, G)
    return L, S, Tc, KS


def margenes(K, Mo, q0=0.0):
    """M_s, GM [dB], PM [grados], margen de retardo [s] y estabilidad de lazo cerrado."""
    L, S, Tc, _ = lazo(K, Mo, q0)
    polos = ct.poles(Tc)
    estable = bool(np.all(np.abs(polos) < 1.0)) if K.dt else bool(np.all(polos.real < 0))
    w = np.logspace(-2, np.log10(np.pi / K.dt) - 1e-3 if K.dt else 3, 4000)
    Ms = np.max(np.abs(frec(S, w)))
    gm, pm, _, wpc, wgc, _ = ct.stability_margins(L, returnall=False)
    dm = np.deg2rad(pm) / wgc if (wgc and np.isfinite(wgc) and wgc > 0) else np.inf
    return dict(Ms=Ms, GM=20 * np.log10(gm) if np.isfinite(gm) and gm > 0 else np.inf,
                PM=pm, wc=wgc, DM=dm, estable=estable)


# ---------------------------------------------- controlador discreto genérico
class ControladorEE:
    """
    u_k = C x_k + D e_k ; x_{k+1} = A x_k + B e_k + L_aw (u_sat - u_k)
    Implementación en forma de observador (anti-windup): el controlador "ve" la
    señal realmente aplicada. Opcional: prefiltro discreto de la referencia (2 GDL)
    y acción anticipativa de la referencia filtrada.
    """
    def __init__(self, Kd, L_aw=None, prefiltro=None, nombre="EE"):
        self.A, self.B, self.C, self.D = (np.atleast_2d(np.asarray(m, float)) for m in
                                          ct.ssdata(ct.ss(Kd)))
        self.L_aw = np.zeros((self.A.shape[0], 1)) if L_aw is None else np.asarray(L_aw).reshape(-1, 1)
        self.F = None if prefiltro is None else ct.ss(prefiltro)
        self.nombre = nombre
        self.reiniciar()

    def reiniciar(self):
        self.x = np.zeros((self.A.shape[0], 1))
        self.xf = None if self.F is None else np.zeros((self.F.nstates, 1))
        self.u = 0.0
        self.inic = False

    def _filtra(self, r):
        if self.F is None:
            return r
        y = (self.F.C @ self.xf + self.F.D * r).item()
        self.xf = self.F.A @ self.xf + self.F.B * r
        return y

    def paso(self, r, y, t):
        rf = self._filtra(r)
        self.inic = True
        self.e = rf - y
        self.u = (self.C @ self.x + self.D * self.e).item()
        return self.u

    def aplicado(self, u_sat):
        self.x = self.A @ self.x + self.B * self.e + self.L_aw * (u_sat - self.u)


def ganancia_aw(Kd, polo=0.6):
    """L_aw tal que A - L_aw C tenga todos sus polos en |z| <= polo (dlqr dual)."""
    A, B, C, D = ct.ssdata(ct.ss(Kd))
    n = A.shape[0]
    if n == 0:
        return np.zeros((0, 1))
    # LQ dual sobre (A/polo, C/polo): A/polo - L C/polo estable  =>  rho(A - L C) < polo
    Kl, _, _ = ct.dlqr(A.T / polo, C.T / polo, np.eye(n) * 1e-4, np.eye(1))
    return Kl.T


class CompensadorFriccion:
    """
    Compensación de fricción por software (Rojas-Moreno, ec. 3.92), común a todos los
    controladores: u = u_c + (C_hat/kt) tanh(e/e0). Envuelve a cualquier controlador
    con la interfaz paso/aplicado; el controlador interno recibe la parte de la señal
    saturada que le corresponde (u_sat - u_fc) para su anti-windup.
    """
    def __init__(self, ctrl, Cc_hat=0.8 * PAR["Cc"], e0=np.radians(0.3)):
        self.c, self.e0 = ctrl, e0
        self.Uf = Cc_hat / coeficientes(0.0)[3]
        self.nombre = getattr(ctrl, "nombre", "ctrl")

    def reiniciar(self):
        self.c.reiniciar()

    def paso(self, r, y, t):
        self.uf = self.Uf * np.tanh((r - y) / self.e0)
        return self.c.paso(r, y, t) + self.uf

    def aplicado(self, u_sat):
        if hasattr(self.c, "aplicado"):
            self.c.aplicado(u_sat - self.uf)
