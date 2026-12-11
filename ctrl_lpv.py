# -*- coding: utf-8 -*-
"""
ctrl_lpv.py — Controlador LPV (planificado por el punto de operación) sintetizado con LMI.

Familia de linealizaciones del servomotor alrededor de (q0, Mo), fricción compensada:
    dq' = dw
    dw' = -theta2 dq - Bt theta1 dw + kt theta1 du        theta1 = 1/M(Mo)
    theta2 = N(Mo) cos(q0) / M(Mo) = c0 s + c1 phi,       s = cos(q0), phi = theta1 s
(bp = N/M es afín en theta1: bp = c0 + c1 theta1). Se aumenta con un filtro en la entrada
u' = wf (v - u) para que B sea constante (sugerencia de la guía, secc. 2.9) y con el
integrador del error xI' = r - q.

Variables de planificación:
    rho2 = s = cos(q)  -> MEDIDA (codificador) -> el controlador se planifica con ella
    rho1 = Mo          -> NO medida             -> se trata como incertidumbre (robusto)
Politopo: caja en (theta1, s, phi) de 8 vértices, |q0| <= 100 grados. La ganancia es afín
en s, K(s) = (Y0 + s Y1) X^-1, y A_cl es afín en (theta1, s, phi): las LMI en los 8
vértices dan estabilidad cuadrática de toda la familia de linealizaciones, para
variaciones arbitrarias de los parámetros (con una P = X^-1 común).
Nota: con s = sen(q)/q (modelo cuasi-LPV) la garantía sería para la regulación al
origen; para seguir referencias de hasta 90 grados importa la linealización (cos q0),
cuya rigidez gravitatoria se anula en 90 grados (pregunta guía 5).
Variante opcional ("q+Mo"): K afín en (theta1, s, phi) si Mo se conociera (cota superior).
"""
import itertools
import numpy as np
import cvxpy as cp
import control as ct
from servo_base import PAR, coeficientes
from modelo import T

Q_MAX = np.radians(100)                 # rango de operación cubierto por el politopo
WF = 30.0                               # filtro de entrada [rad/s]
WD, ZD = 100.0, 0.8                     # diferenciador para estimar w


def constantes(p=PAR):
    M0, _, Bt, kt = coeficientes(0.0, p)
    c = p["Lo"]**2 + 0.4 * p["Ro"]**2
    c0 = p["g"] * p["Lo"] / c
    c1 = p["g"] * p["Lo"] * (p["m"] / 2 - M0 / c)
    th1 = np.array([1 / coeficientes(0.045, p)[0], 1 / M0])
    smin = np.cos(Q_MAX)                 # rho2 = cos(q0) en [cos(100 grados), 1]
    return dict(Bt=Bt, kt=kt, c0=c0, c1=c1, th1=th1, s=np.array([smin, 1.0]),
                phi=np.array([min(th1[0] * smin, th1[1] * smin), th1[1]]))


def matrices(th1, s, phi, k):
    """A(theta) y B del modelo aumentado, estados x = [xI, dq, dw, u]."""
    A = np.array([[0, -1, 0, 0],
                  [0, 0, 1, 0],
                  [0, -(k["c0"] * s + k["c1"] * phi), -k["Bt"] * th1, k["kt"] * th1],
                  [0, 0, 0, -WF]], float)
    B = np.array([[0], [0], [0], [WF]], float)
    return A, B


def vertices(k):
    return list(itertools.product(k["th1"], k["s"], k["phi"]))


def disenar(alfa=1.5, radio=30.0, variante="q", verbose=False):
    k = constantes()
    n = 4
    X = cp.Variable((n, n), symmetric=True)
    nombres = ["Y0", "Ys"] + (["Yt", "Yp"] if variante == "q+Mo" else [])
    Y = {nm: cp.Variable((1, n)) for nm in nombres}
    mu = cp.Variable()
    cons = [X >> 1e-3 * np.eye(n)]
    for (t1, s, ph) in vertices(k):
        A, B = matrices(t1, s, ph, k)
        Yv = Y["Y0"] + s * Y["Ys"]
        if variante == "q+Mo":
            Yv = Yv + t1 * Y["Yt"] + ph * Y["Yp"]
        AX = A @ X + B @ Yv
        cons += [AX + AX.T + 2 * alfa * X << -1e-6 * np.eye(n),               # Re(lambda) < -alfa
                 cp.bmat([[-radio * X, AX], [AX.T, -radio * X]]) << 0,          # |lambda| < radio
                 cp.bmat([[mu * np.eye(1), Yv], [Yv.T, X]]) >> 0]              # cota de ganancia
    prob = cp.Problem(cp.Minimize(mu), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError("LMI infactibles: " + prob.status)
    Xv = X.value
    Kc = {nm: Y[nm].value @ np.linalg.inv(Xv) for nm in nombres}
    info = dict(K=Kc, X=Xv, alfa=alfa, radio=radio, variante=variante, estado=prob.status,
                mu=mu.value, k=k, eig_X=np.linalg.eigvalsh(Xv))
    if verbose:
        print("LMI:", prob.status, "| K0 =", np.round(Kc["Y0"], 3), "| Ks =", np.round(Kc["Ys"], 3))
    return info


def ganancia(info, s, th1=None, phi=None):
    K = info["K"]["Y0"] + s * info["K"]["Ys"]
    if info["variante"] == "q+Mo":
        K = K + th1 * info["K"]["Yt"] + phi * info["K"]["Yp"]
    return K.ravel()


def verifica_vertices(info):
    """Comprobación a posteriori: max Re(lambda) de A_cl en los 8 vértices y P = X^-1."""
    k, P = info["k"], np.linalg.inv(info["X"])
    out = []
    for (t1, s, ph) in vertices(k):
        A, B = matrices(t1, s, ph, k)
        Acl = A + B @ ganancia(info, s, t1, ph).reshape(1, -1)
        lyap = np.linalg.eigvalsh(Acl.T @ P + P @ Acl).max()
        out.append((t1, s, ph, np.linalg.eigvals(Acl).real.max(), lyap))
    return out


def sinc(q):
    return 1.0 if abs(q) < 1e-6 else np.sin(q) / q


class ControladorLPV:
    """
    Implementación discreta (T): integrador del error con anti-windup, filtro de entrada
    con estado igual a la señal realmente aplicada, diferenciador de 2.o orden para w y
    planificación con s = sinc(y). Prefiltro de referencia 1/(tauf s + 1)^2 (2 GDL).
    """
    def __init__(self, info, tauf=0.35, Mo_conocida=None, nombre="LPV"):
        self.info, self.nombre, self.Mo = info, nombre, Mo_conocida
        self.af = np.exp(-WF * T)
        Fd = ct.sample_system(ct.tf([1], [tauf**2, 2 * tauf, 1]), T, "zoh")
        self.F = ct.ss(Fd)
        Dd = ct.ss(ct.sample_system(ct.tf([WD**2, 0], [1, 2 * ZD * WD, WD**2]), T, "tustin"))
        self.Dd = Dd
        self.reiniciar()

    def reiniciar(self):
        self.xI = 0.0
        self.uf = 0.0
        self.xf = np.zeros((self.F.nstates, 1))
        self.xd = np.zeros((self.Dd.nstates, 1))
        self.u = 0.0

    def paso(self, r, y, t):
        rf = (self.F.C @ self.xf + self.F.D * r).item()
        self.xf = self.F.A @ self.xf + self.F.B * r
        w = (self.Dd.C @ self.xd + self.Dd.D * y).item()
        self.xd = self.Dd.A @ self.xd + self.Dd.B * y
        s = np.cos(y)                                     # planificación con el punto de operación
        if self.Mo is None:
            K = ganancia(self.info, s)
        else:
            t1 = 1 / coeficientes(self.Mo)[0]
            K = ganancia(self.info, s, t1, t1 * s)
        # el integrador del modelo es xI' = r - q (fila 1 de A con signo -q)
        x = np.array([self.xI, y - rf, w, self.uf])
        v = float(K @ x)
        self.KI = K[0]
        self.e = rf - y
        self.v = v
        # salida: estado del filtro de entrada (se actualiza tras conocer u_sat)
        self.u = self.af * self.uf + (1 - self.af) * v
        return self.u

    def aplicado(self, u_sat):
        self.uf = u_sat                                    # el filtro "ve" lo aplicado
        # anti-windup por cálculo hacia atrás sobre el integrador (Tt = 0,1 s)
        self.xI += T * self.e + (T / 0.1) * (u_sat - self.u) / self.KI


def lti_congelado(info, s=1.0, tauf=None):
    """
    Controlador LPV congelado en s (sin saturación) como sistema discreto de -y a u
    en la convención e = r - y (u = K e con r = 0), para calcular M_s y márgenes.
    Estados z = [xI, xd1, xd2, uf].
    """
    K = ganancia(info, s)
    KI, Kq, Kw, Ku = K
    af = np.exp(-WF * T)
    Dd = ct.ss(ct.sample_system(ct.tf([WD**2, 0], [1, 2 * ZD * WD, WD**2]), T, "tustin"))
    Ad, Bd, Cd, DdD = Dd.A, Dd.B, Dd.C, Dd.D.item()
    # u = af uf + (1-af)(KI xI + Kq y + Kw (Cd xd + DdD y) + Ku uf)
    Cu = np.hstack([[(1 - af) * KI], (1 - af) * Kw * Cd.ravel(), [af + (1 - af) * Ku]])
    Du = (1 - af) * (Kq + Kw * DdD)
    A = np.zeros((4, 4)); B = np.zeros((4, 1))
    A[0, 0] = 1.0; B[0, 0] = -T
    A[1:3, 1:3] = Ad; B[1:3, 0] = Bd.ravel()
    A[3, :] = Cu; B[3, 0] = Du
    Cy = ct.ss(A, B, Cu.reshape(1, -1), [[Du]], T)
    return -Cy                       # K(z) de e a u (e = -y)
