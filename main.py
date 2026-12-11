# -*- coding: utf-8 -*-
"""
main.py — Regenera TODAS las figuras y tablas de la tesis en resultados/.

    python3 main.py              # todo (usa diseños en caché si existen)
    python3 main.py --rehacer    # rehace PID, H-inf y LPV
    python3 main.py --rapido     # Monte Carlo con 40 corridas (prueba)

El entrenamiento RL es aparte (python3 ctrl_rl.py entrenar <semilla>); main.py
evalúa las políticas guardadas y elige la de mejor retorno de validación.
Semillas fijas: Monte Carlo 2026, ruido E5 1, validación RL 1000..1039.
"""
import os
import sys
import json
import time
import shutil
import warnings
import numpy as np
import pandas as pd
import control as ct

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from servo_base import PAR, simular, coeficientes, f_servo
from modelo import (T, SUB, MO_NOM, MALLA_MO, MALLA_FINA, W, planta, planta_ss, frec,
                    lm_parametrico, lm_dinamica, lm_total, L_TABLA, L_PROG)
from controladores import diseno, FABRICAS
from evaluacion import ESCENARIOS, E7, R45, MALLA_E2
from indices import indices_escalon, cumple_S123
from figuras import plt, ejes, guardar, comparativa, COLOR, LINEA, ETIQ, GRIS, TEXTO
import robustez as rb
import preguntas_guia as pg

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(RES, exist_ok=True)
R = lambda nm: os.path.join(RES, nm)
RESUMEN = {}
CTRLS = ["PID", "Hinf", "LPV", "RL"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================ 1. modelado
def modelado():
    log("1. Modelado y validación")
    filas = []
    for Mo in (0, 0.01, 0.02, 0.045):
        G = planta(Mo)
        Kp, ap, bp = G.num[0][0][-1], G.den[0][0][1], G.den[0][0][2]
        p = np.roots([1, ap, bp])
        A, B, C, D = planta_ss(Mo)
        rc = np.linalg.matrix_rank(ct.ctrb(A, B)); ro = np.linalg.matrix_rank(ct.obsv(A, C))
        filas.append(dict(Mo=Mo, Kp=Kp, ap=ap, bp=bp, wn=np.sqrt(bp), zeta=ap / (2 * np.sqrt(bp)),
                          G0=Kp / bp, polo_re=p[0].real, polo_im=abs(p[0].imag), rango_ctrb=rc, rango_obsv=ro))
    pd.DataFrame(filas).to_csv(R("tab_familia.csv"), index=False, float_format="%.4f")

    # lineal vs no lineal en lazo abierto: u constante que lleva el modelo lineal a 10, 45 y 90 grados
    class Cte:
        def __init__(s, u): s.u = u
        def reiniciar(s): pass
        def paso(s, r, y, t): return s.u
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
    tab = []
    for i, ang in enumerate((10, 45, 90)):
        for Mo, ls in ((0.0, "-"), (0.045, "--")):
            M, N, Bt, kt = coeficientes(Mo)
            u = np.radians(ang) * N / kt
            nl = simular(Cte(u), T, 8, lambda t: 0, Mo_fun=lambda t: Mo, sub=SUB, cuantizar=False,
                         p=dict(PAR, Cc=0.0, u_max=10))
            G = planta(Mo); tt = nl["t"]
            yl = np.asarray(ct.forced_response(G, tt, u * np.ones_like(tt)).outputs).ravel()
            ax[i].plot(tt, np.degrees(yl), color=COLOR["PID"], ls=ls, lw=1.2, label="lineal" if Mo == 0 else None)
            ax[i].plot(tt, np.degrees(nl["q"]), color=COLOR["Hinf"], ls=ls, lw=1.2, label="no lineal" if Mo == 0 else None)
            tab.append(dict(angulo=ang, Mo=Mo, u=u, q_lineal_final=np.degrees(yl[-1]),
                            q_no_lineal_final=np.degrees(nl["q"][-1]),
                            error_pct=100 * (np.degrees(nl["q"][-1]) - ang) / ang))
        ax[i].set_title("%d° (u = cte.)" % ang, loc="left"); ax[i].set_xlabel("Tiempo (s)"); ejes(ax[i])
    ax[0].set_ylabel(r"$q$ (grados)"); ax[0].legend(loc="lower right")
    fig.tight_layout(); guardar(fig, R("fig_lineal_vs_no_lineal"))
    pd.DataFrame(tab).to_csv(R("tab_lineal_vs_no_lineal.csv"), index=False, float_format="%.3f")


# ============================================================ 2. incertidumbre
def incertidumbre():
    log("2. Incertidumbre")
    dH = diseno("Hinf")
    lp, arg = lm_parametrico()
    ld, ld2 = lm_dinamica(L=L_TABLA), lm_dinamica(L=L_PROG)
    lt = lm_total()
    wt = np.abs(frec(dH["WT"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for m in MALLA_FINA[::10]:
        ax.loglog(W, np.abs(frec(planta(m)) / frec(planta(MO_NOM)) - 1), color="#c9cdd3", lw=0.7)
    ax.loglog(W, lp, color=COLOR["PID"], lw=1.6, label=r"$\ell_m$ paramétrico (malla de 91 $M_o$)")
    ax.loglog(W, ld, color=COLOR["LPV"], lw=1.2, ls="-.", label=r"dinámica no modelada ($L$ tabla, retardo $1{,}5T$)")
    ax.loglog(W, lt, color=TEXTO, lw=1.2, ls=":", label=r"$\ell_m$ total")
    ax.loglog(W, wt, color=COLOR["Hinf"], lw=1.8, ls="--", label=r"$|W_T(j\omega)|$")
    ax.axhline(1, color=GRIS, lw=0.7); ax.axvline(np.pi / T, color=GRIS, lw=0.7, ls=":")
    ax.set_xlim(1e-2, 1e3); ax.set_ylim(1e-3, 20)
    ax.set_xlabel(r"$\omega$ (rad/s)"); ax.set_ylabel("error relativo"); ejes(ax); ax.legend(loc="upper left")
    fig.tight_layout(); guardar(fig, R("fig_incertidumbre_lm"))
    RESUMEN["incertidumbre"] = dict(Mo_nominal=MO_NOM, lm_param_max=float(lp.max()), lm_param_0=float(lp[0]),
                                    margen_WT_min=float(np.min(wt[W < np.pi / T] / lt[W < np.pi / T])),
                                    wT_cruce=float(W[np.argmax(wt >= 1)]))


# ============================================================ 3. muestreo
def muestreo():
    log("3. Período de muestreo")
    filas = []
    for nm in ("PID", "Hinf", "LPV"):
        K = rb.ctrl_lineal(nm, diseno(nm))
        for Mo in (0.0, 0.045):
            _, _, Tc, _ = rb.lazo(K, Mo)
            mag = np.abs(frec(Tc, rb.WV))
            wbw = rb.WV[np.argmax(mag < 1 / np.sqrt(2))] if np.any(mag < 1 / np.sqrt(2)) else np.nan
            filas.append(dict(ctrl=nm, Mo=Mo, w_BW=wbw, ws_sobre_wBW=2 * np.pi / T / wbw))
    # modo dominante del proceso y tiempo de cómputo se informan en el escenario E1
    df = pd.DataFrame(filas)
    df.to_csv(R("tab_muestreo.csv"), index=False, float_format="%.3f")
    # efecto de la discretización: H-inf continuo vs discreto (respuesta lineal nominal)
    dH = diseno("Hinf")
    t = np.arange(0, 5, T)
    G = planta(MO_NOM); Gd = ct.sample_system(G, T, "zoh")
    yc = np.asarray(ct.step_response(ct.feedback(G * dH["Kr"], 1), t).outputs).ravel()
    yd = np.asarray(ct.step_response(ct.feedback(Gd * dH["Kd"], 1), t).outputs).ravel()
    RESUMEN["muestreo"] = dict(T=T, ws=2 * np.pi / T, max_dif_continuo_discreto=float(np.max(np.abs(yc - yd))),
                               min_ws_sobre_wBW=float(df.ws_sobre_wBW.min()))


# ============================================================ 4-6. diseños
def disenos(rehacer=False):
    log("4-6. Diseños")
    dP = diseno("PID", rehacer); dH = diseno("Hinf", rehacer); dL = diseno("LPV", rehacer)
    # --- PID: historial de iteraciones
    from ctrl_pid import costo, MS_MAX
    J, info = costo(dP["par"], detalle=True)
    pd.DataFrame(info, columns=["Mo", "Mp_lineal", "ts_lineal", "Ms", "umax45"]).to_csv(
        R("tab_pid_familia.csv"), index=False, float_format="%.3f")
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    for i, h in enumerate(dP["hist"]):
        c = [np.log10(max(costo(x, malla=MALLA_MO[::3]), 1e-3)) for x in h[::3]]
        ax.plot(np.arange(len(c)) * 3, c, lw=1.2, color=list(COLOR.values())[i], ls=list(LINEA.values())[i],
                label="arranque %d" % (i + 1))
    ax.set_xlabel("iteración de Nelder-Mead"); ax.set_ylabel(r"$\log_{10}$ costo (ITAE + penalidades)")
    ejes(ax); ax.legend(); fig.tight_layout(); guardar(fig, R("fig_pid_sintonia"))
    RESUMEN["PID"] = dict(zip(["Kp", "Ki", "Kd", "b"], map(float, dP["par"])))
    RESUMEN["PID"]["Ms_max_familia"] = float(max(r[3] for r in info))
    # --- H-inf: ponderaciones, gamma, Hankel
    from ctrl_hinf import PARAM
    RESUMEN["Hinf"] = dict(param=PARAM, gamma=float(dH["gamma"]), orden=int(dH["orden_completo"]),
                           orden_reducido=int(dH["orden_reducido"]), wc=float(dH["wc"]),
                           hankel=[float(x) for x in dH["hsv"]],
                           polos_K=[str(np.round(p, 4)) for p in dH["polos_K"]])
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for nm, sis, c, ls in (("1/|W_P|", 1 / dH["WP"], COLOR["PID"], "-"), ("1/|W_T|", 1 / dH["WT"], COLOR["Hinf"], "--"),
                           ("1/|W_U|", 1 / dH["WU"], COLOR["LPV"], "-.")):
        ax.loglog(W, np.abs(frec(sis)), color=c, ls=ls, lw=1.5, label=r"$%s$" % nm.replace("W_", "W_"))
    S0 = rb.lazo(dH["Kd"], MO_NOM)[1]; T0 = rb.lazo(dH["Kd"], MO_NOM)[2]
    ax.loglog(rb.WV, np.abs(frec(S0, rb.WV)), color=TEXTO, lw=1.0, label=r"$|S_0|$")
    ax.loglog(rb.WV, np.abs(frec(T0, rb.WV)), color=GRIS, lw=1.0, ls=":", label=r"$|T_0|$")
    ax.set_xlim(1e-2, 3e2); ax.set_ylim(1e-3, 1e2); ax.set_xlabel(r"$\omega$ (rad/s)"); ax.set_ylabel("magnitud")
    ejes(ax); ax.legend(ncol=2, loc="lower right"); fig.tight_layout(); guardar(fig, R("fig_hinf_ponderaciones"))
    res, nom = rb.condiciones_hinf(dH)
    RESUMEN["Hinf"].update({k: float(v) for k, v in nom.items()})
    RESUMEN["Hinf"]["max_WPS_familia"] = float(max(r["WPS"].max() for r in res))
    RESUMEN["Hinf"]["max_WTT_familia"] = float(max(r["WTT"].max() for r in res))
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    WPm, WTm = np.abs(frec(dH["WP"], rb.WV)), np.abs(frec(dH["WT"], rb.WV))
    s0, t0 = np.abs(frec(S0, rb.WV)), np.abs(frec(T0, rb.WV))
    for r in res:                                   # familia (tono más oscuro = más carga)
        a = 0.25 + 0.5 * r["Mo"] / 0.045
        ax[0].semilogx(rb.WV, r["WPS"], color=COLOR["Hinf"], alpha=a, lw=0.9)
        ax[1].semilogx(rb.WV, r["WTT"], color=COLOR["Hinf"], alpha=a, lw=0.9)
    ax[0].semilogx(rb.WV, WPm * s0, color=TEXTO, lw=1.4, label="nominal")
    ax[1].semilogx(rb.WV, WTm * t0, color=TEXTO, lw=1.4, label="nominal")
    ax[2].semilogx(rb.WV, WPm * s0 + WTm * t0, color=TEXTO, lw=1.4, label="nominal, ec. (9)")
    for i, t in enumerate((r"$|W_P S|$ (NP; familia)", r"$|W_T T|$ (RS)", r"$|W_P S_0|+|W_T T_0|$ (RP)")):
        ax[i].axhline(1, color=TEXTO, lw=0.8, ls="--"); ax[i].set_title(t, loc="left"); ax[i].set_xlabel(r"$\omega$ (rad/s)"); ejes(ax[i])
    ax[0].legend(loc="lower left"); ax[0].set_ylabel("magnitud"); fig.tight_layout(); guardar(fig, R("fig_hinf_rs_np_rp"))
    # --- LPV
    from ctrl_lpv import verifica_vertices, ganancia, constantes
    v = verifica_vertices(dL)
    pd.DataFrame(v, columns=["theta1", "s", "phi", "max_Re_lambda", "max_eig_AtP_PA"]).to_csv(
        R("tab_lpv_vertices.csv"), index=False, float_format="%.4f")
    k = constantes()
    ss = np.linspace(k["s"][0], 1, 50)
    G = np.array([ganancia(dL, s) for s in ss])
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    for j, (nm, c, ls) in enumerate(((r"$K_I$", COLOR["PID"], "-"), (r"$K_q$", COLOR["Hinf"], "--"),
                                     (r"$K_\omega$", COLOR["LPV"], "-."), (r"$K_u$", COLOR["RL"], ":"))):
        ax.plot(ss, G[:, j], color=c, ls=ls, lw=1.5, label=nm)
    ax.set_xlabel(r"$\rho_2=\cos(q)$"); ax.set_ylabel("ganancia"); ejes(ax); ax.legend(ncol=4)
    fig.tight_layout(); guardar(fig, R("fig_lpv_ganancias"))
    RESUMEN["LPV"] = dict(alfa=dL["alfa"], radio=dL["radio"], estado_LMI=dL["estado"], eig_X=[float(x) for x in dL["eig_X"]],
                          K0=dL["K"]["Y0"].ravel().tolist(), Ks=dL["K"]["Ys"].ravel().tolist(),
                          vertices=len(v), max_Re_vertices=float(max(x[3] for x in v)),
                          max_lyap=float(max(x[4] for x in v)), rango_s=[float(k["s"][0]), 1.0],
                          rango_theta1=k["th1"].tolist())


# ============================================================ RL: curvas y selección
def rl():
    log("6b. Aprendizaje por refuerzo")
    from ctrl_rl import DIR, SEMILLAS, EntornoServo, PoliticaNumpy, DELTA_MAX, PASOS
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    val, tiempos = {}, {}
    env = EntornoServo()

    def retorno(pol):
        tot = []
        for kk in range(40):
            o, _ = env.reset(seed=1000 + kk); s = 0.0
            for _ in range(env.n):
                o, r, _, tr, _ = env.step(np.zeros(1) if pol is None else pol(o)); s += r
            tot.append(s)
        return np.mean(tot), np.std(tot)
    val["base"] = retorno(None)
    for i, s in enumerate(SEMILLAS):
        mon = os.path.join(DIR, "monitor_s%d.monitor.csv" % s)
        if not os.path.exists(mon):
            continue
        d = pd.read_csv(mon, skiprows=1)
        pasos = np.cumsum(d.l)
        ax.plot(pasos, d.r.rolling(20, min_periods=1).mean(), color=list(COLOR.values())[i],
                ls=list(LINEA.values())[i], lw=1.3, label="semilla %d" % s)
        val[s] = retorno(PoliticaNumpy(os.path.join(DIR, "politica_s%d.npz" % s)))
        with open(os.path.join(DIR, "tiempo_s%d.json" % s)) as f:
            tiempos[s] = json.load(f)["segundos"]
    ax.axhline(val["base"][0], color=GRIS, ls="--", lw=1.0, label=r"$\mathcal{H}_\infty$ solo ($\Delta u=0$)")
    ax.set_xlabel("pasos de entrenamiento"); ax.set_ylabel("retorno por episodio (media móvil 20)")
    ejes(ax); ax.legend(ncol=2, loc="lower right"); fig.tight_layout(); guardar(fig, R("fig_rl_aprendizaje"))
    semillas = [s for s in SEMILLAS if s in val]
    mejor = max(semillas, key=lambda s: val[s][0])
    shutil.copy(os.path.join(DIR, "politica_s%d.npz" % mejor), os.path.join(DIR, "politica_elegida.npz"))
    RESUMEN["RL"] = dict(algoritmo="SAC", delta_max=DELTA_MAX, pasos=PASOS,
                         retorno_validacion={str(k): [float(x) for x in v] for k, v in val.items()},
                         tiempo_entrenamiento_s={str(k): float(v) for k, v in tiempos.items()},
                         semilla_elegida=int(mejor))


# ============================================================ 7. escenarios
def escenarios():
    log("7. Escenarios E1-E6, E8")
    filas, regs = [], {}
    for nm in CTRLS:
        for esc, fn in ESCENARIOS.items():
            f, rg = fn(FABRICAS[nm])
            for x in f:
                x["controlador"] = nm
            filas += f
            for k, v in rg.items():
                regs.setdefault(k, {})[nm] = v
        log("   ", nm, "listo")
    df = pd.DataFrame(filas)
    df.to_csv(R("tab_indices_escenarios.csv"), index=False, float_format="%.4f")
    # tiempo de cómputo por muestra (E1) y por controlador
    lims = dict(E1=(-5, 55), E3=(-5, 55), E4=(-5, 105), E5=(-10, 105), E6=(40, 50), E8=(-5, 55))
    for clave, rg in regs.items():
        esc = clave.split("_")[0]
        if esc == "E2":
            continue
        tf = rg[next(iter(rg))]["t"][-1]
        comparativa(rg, R("fig_%s" % clave.replace(".", "p")), titulo=clave.replace("_", ", Mo = "),
                    ylim_q=lims.get(esc), ylim_u=(-1.5, 1.5), ylim_a=(-60, 60), xlim=(0, tf))
    # E2: familia lineal, un panel por controlador con iguales ejes
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.4), sharey=True, sharex=True)
    for i, nm in enumerate(CTRLS):
        for Mo in MALLA_E2:
            rg = regs["E2_%.3f" % Mo][nm]
            ax[i].plot(rg["t"], np.degrees(rg["q"]), color=COLOR[nm], lw=0.9, alpha=0.35 + 0.65 * Mo / 0.045)
        ax[i].set_title(ETIQ[nm], loc="left"); ax[i].set_xlabel("Tiempo (s)"); ax[i].set_xlim(0, 6); ax[i].set_ylim(-2, 50); ejes(ax[i])
    ax[0].set_ylabel(r"$q$ (grados)"); fig.tight_layout(); guardar(fig, R("fig_E2_familia"))
    with open(R("registros_E5.npz"), "wb") as f:
        np.savez(f, **{"%s_%s" % (nm, k): v for nm, rg in regs["E5"].items() for k, v in rg.items()})
    return df


def montecarlo(n=200):
    log("7b. Monte Carlo E7 (%d corridas por controlador)" % n)
    filas, est = [], []
    for nm in CTRLS:
        res = E7(FABRICAS[nm], n=n)
        for r in res:
            r["controlador"] = nm
        filas += res
        d = pd.DataFrame(res)
        for k in ("Mp", "ts", "ess", "IAE", "ITAE", "umax", "TV"):
            fin = d[k].replace(np.inf, np.nan)
            est.append(dict(controlador=nm, indice=k, media=fin.mean(), desv=fin.std(),
                            peor=d[k].max(), no_finitos=int(np.isinf(d[k]).sum())))
        est.append(dict(controlador=nm, indice="cumple_S1_S3_pct", media=100 * d.cumple.mean()))
        log("   ", nm, "cumple S1-S3: %.1f %%" % (100 * d.cumple.mean()))
    pd.DataFrame(filas).to_csv(R("tab_montecarlo_corridas.csv"), index=False, float_format="%.4f")
    pd.DataFrame(est).to_csv(R("tab_montecarlo_estadisticos.csv"), index=False, float_format="%.4f")
    d = pd.DataFrame(filas)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for i, (k, lab, lim) in enumerate((("Mp", "sobreimpulso (%)", 5), ("ts", r"$t_s$ (s)", 4), ("ess", r"$|e_{ss}|$ (grados)", 0.5))):
        datos = [d[d.controlador == nm][k].replace(np.inf, 10).values for nm in CTRLS]
        bp = ax[i].boxplot(datos, patch_artist=True, widths=0.55, medianprops=dict(color=TEXTO))
        for b, nm in zip(bp["boxes"], CTRLS):
            b.set_facecolor(COLOR[nm]); b.set_alpha(0.75)
        ax[i].axhline(lim, color=TEXTO, ls="--", lw=0.8)
        ax[i].set_xticks(range(1, 5), [ETIQ[c] for c in CTRLS], fontsize=7); ax[i].set_title(lab, loc="left"); ejes(ax[i])
    fig.tight_layout(); guardar(fig, R("fig_E7_montecarlo"))


def barrido_hinf():
    """Tabla de exploración de W_P del capítulo V (mismo flujo que el diseño final)."""
    log("5b. Barrido de W_P del H-inf")
    from ctrl_hinf import PARAM, disenar, controlador
    from evaluacion import E3, E5
    filas = []
    for M, wB in ((1.8, 1.5), (1.8, 1.8), (2.0, 1.8), (1.8, 2.0), (1.8, 3.0), (1.8, 6.0)):
        d = disenar(dict(PARAM, M=M, wB=wB))
        _, nom = rb.condiciones_hinf(d)
        fab = lambda friccion=True, d=d: controlador(d, friccion)
        f3, _ = E3(fab); f5, _ = E5(fab)
        filas.append(dict(M=M, wB=wB, gamma=d["gamma"], RS=nom["RS"], NP=nom["NP"], RP=nom["RP"],
                          ts_E3="%.2f / %.2f" % (f3[0]["ts"], f3[1]["ts"]), dev_carga_E5=f5[4]["dev_max"]))
    pd.DataFrame(filas).to_csv(R("tab_barrido_hinf.csv"), index=False, float_format="%.3f")


# ============================================================ 8. robustez
def robustez():
    log("8. Robustez")
    filas = []
    fig, ax = plt.subplots(3, 3, figsize=(7.4, 6.2), sharex=True)
    for j, nm in enumerate(("PID", "Hinf", "LPV")):
        K = rb.ctrl_lineal(nm, diseno(nm))
        for r in rb.barrido(K):
            a = 0.3 + 0.7 * r["Mo"] / 0.045
            for i, k in enumerate(("S", "T", "KS")):
                ax[i, j].loglog(rb.WV, r[k], color=COLOR[nm], alpha=a, lw=0.9)
            filas.append(dict(controlador=nm, q0=0, **{k: r[k] for k in ("Mo", "Ms", "GM", "PM", "wc", "DM", "estable")}))
        for r in rb.barrido(rb.ctrl_lineal(nm, diseno(nm), np.pi / 2), q0=np.pi / 2):
            filas.append(dict(controlador=nm, q0=90, **{k: r[k] for k in ("Mo", "Ms", "GM", "PM", "wc", "DM", "estable")}))
        ax[0, j].set_title(ETIQ[nm], loc="left")
    for i, k in enumerate((r"$|S|$", r"$|T|$", r"$|KS|$")):
        ax[i, 0].set_ylabel(k)
        for j in range(3):
            ax[i, j].set_ylim((1e-3, 5) if i < 2 else (1e-2, 1e2)); ejes(ax[i, j])
            if i == 0:
                ax[i, j].axhline(2, color=TEXTO, ls="--", lw=0.8)
    for j in range(3):
        ax[2, j].set_xlabel(r"$\omega$ (rad/s)")
    fig.tight_layout(); guardar(fig, R("fig_robustez_S_T_KS"))
    df = pd.DataFrame(filas)
    df.to_csv(R("tab_margenes.csv"), index=False, float_format="%.4f")
    # S5 analítica: estabilidad cuadrática por LMI
    RESUMEN["S5_LMI"] = {}
    for nm, Kc in (("PID", rb.pid_continuo(diseno("PID")["par"])), ("Hinf", rb.hinf_continuo(diseno("Hinf")))):
        for fam, solo in (("Mo_q0=0", True), ("Mo_y_q0<=100", False)):
            v = rb.lmi_estabilidad_cuadratica(Kc, solo_q0_cero=solo)
            RESUMEN["S5_LMI"]["%s_%s" % (nm, fam)] = dict(estado=v["estado"], vertices=v["vertices"],
                                                          max_re=float(v["max_re_vertices"]))
    RESUMEN["S5_LMI"]["LPV_Mo_y_q0<=100"] = dict(estado=diseno("LPV")["estado"], max_re=RESUMEN.get("LPV", {}).get("max_Re_vertices"))
    RESUMEN["S6"] = {nm: float(df[(df.controlador == nm) & (df.q0 == 0)].Ms.max()) for nm in ("PID", "Hinf", "LPV")}
    # índices en función de Mo (modelo no lineal, 45 grados)
    filas = []
    for nm in CTRLS:
        for Mo in MALLA_MO:
            reg = simular(FABRICAS[nm](), T, 10, lambda t: R45, Mo_fun=lambda t: Mo, sub=SUB)
            filas.append(dict(controlador=nm, Mo=Mo, **indices_escalon(reg, r0=0, r1=45)))
    d = pd.DataFrame(filas); d.to_csv(R("tab_indices_vs_Mo.csv"), index=False, float_format="%.4f")
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.4))
    for i, (k, lab) in enumerate((("Mp", "sobreimpulso (%)"), ("ts", r"$t_s$ (s)"), ("ITAE", "ITAE"), ("energia", r"$\sum u^2T$"))):
        for nm in CTRLS:
            x = d[d.controlador == nm]
            ax[i].plot(x.Mo, x[k], color=COLOR[nm], ls=LINEA[nm], marker="o", ms=3, lw=1.2, label=ETIQ[nm])
        ax[i].set_title(lab, loc="left"); ax[i].set_xlabel(r"$M_o$ (kg)"); ejes(ax[i])
    ax[0].legend(fontsize=7); fig.tight_layout(); guardar(fig, R("fig_indices_vs_Mo"))


# ============================================================ 9. preguntas guía
def preguntas():
    log("9. Preguntas guía")
    out = {}
    r1 = pg.pg1()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for a, c in ((0.9, COLOR["PID"]), (0.955, COLOR["Hinf"])):
        res = r1[a]
        ax[0].semilogx(res["correcto"]["w"], res["correcto"]["M_dB"], color=c, lw=1.3,
                       label=r"$\alpha=%.3g$, $z=e^{j\omega T}$" % a)
        wl = res["libro"]["w"][1:]
        ax[0].semilogx(wl, res["libro"]["M_dB"][1:], "o-", ms=2.5, lw=0.6, color=c, alpha=0.7,
                       label=r"$\alpha=%.3g$, $z=e^{jw}$ (programa)" % a)
        out["PG1_alfa_%.3f" % a] = {k: dict(RS_min_dB=float(res[k]["RS_min_dB"]), M_max=float(res[k]["M_max"]),
                                            M_max_dB=float(res[k]["M_max_dB"]), w_Mmax=float(res[k]["w_Mmax"]))
                                    for k in ("libro", "correcto")}
    ax[0].axhline(0, color=TEXTO, ls="--", lw=0.8); ax[0].set_xlim(1e-3, 70); ax[0].set_ylim(-20, 25)
    ax[0].set_xlabel(r"$\omega$ (rad/s)"); ax[0].set_ylabel(r"$M(\omega)$ (dB), ec. 7.51"); ax[0].legend(fontsize=6.3)
    wl = r1[0.9]["libro"]["w"]
    ax[1].plot(wl, wl, color=GRIS, lw=0.8, ls="--", label=r"$\Omega=w$ (lo que se rotula)")
    ax[1].plot(wl, r1[0.9]["omega_real"], ".", ms=3, color=TEXTO, label=r"$\Omega=|\angle e^{jw}|/T$ (lo que se evalúa)")
    ax[1].set_xlabel(r"$w$ del programa (rad/s)"); ax[1].set_ylabel(r"frecuencia (rad/s)"); ax[1].legend(fontsize=6.5)
    ejes(ax[0]); ejes(ax[1]); fig.tight_layout(); guardar(fig, R("fig_PG1_frecuencias"))
    pd.DataFrame(r1["barrido_alfa"], columns=["alfa", "M_max_correcto"]).to_csv(R("tab_PG1_barrido_alfa.csv"),
                                                                           index=False, float_format="%.3f")
    out["PG1_nota"] = "Reproduce ejem7_5.m (T = 0,05 s); con alfa = 0,955 coincide con la figura 7.5(b) del libro"
    r2 = pg.pg2()
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    for (Mo0, v), c, ls in zip(r2.items(), COLOR.values(), LINEA.values()):
        ax.loglog(W, v["lm"], color=c, ls=ls, lw=1.4, label=r"nominal $M_o=%.4g$ kg" % Mo0)
        out["PG2_nominal_%.4f" % Mo0] = dict(lm_max=float(v["lm_max"]), lm0=float(v["lm0"]),
                                             lm_dos_plantas_max=float(v["lm_dos_plantas"].max()),
                                             fraccion_peor_en_extremo=float(v["peor_en_extremo"]),
                                             WT=None if v["WT"] is None else [float(x) for x in v["WT"]])
    ax.axhline(1, color=TEXTO, ls="--", lw=0.8); ax.set_xlim(1e-2, 1e2)
    ax.set_xlabel(r"$\omega$ (rad/s)"); ax.set_ylabel(r"$\ell_m(\omega)$"); ejes(ax); ax.legend(fontsize=7)
    fig.tight_layout(); guardar(fig, R("fig_PG2_nominal"))
    pd.DataFrame(pg.pg3(), columns=["discrepancia", "magnitud", "valor_1", "valor_2", "relacion_o_pct"]).to_csv(
        R("tab_PG3.csv"), index=False, float_format="%.6g")
    r4 = pg.pg4()
    out["PG4"] = {str(k): (v if not isinstance(v, dict) else {kk: float(vv) for kk, vv in v.items()}) for k, v in r4.items()}
    filas, lmq = pg.pg5()
    pd.DataFrame([{k: (str(np.round(v, 3)) if k == "polos" else v) for k, v in f.items()} for f in filas]).to_csv(
        R("tab_PG5.csv"), index=False, float_format="%.4f")
    out["PG5_lm_con_q0_max"] = float(lmq.max())
    RESUMEN["preguntas_guia"] = out


# ============================================================ 10. animación
def animacion():
    log("10. Animación E5")
    from matplotlib import animation
    d = np.load(R("registros_E5.npz"))
    t = d["PID_t"]
    Lo = PAR["Lo"]
    fig, ax = plt.subplots(1, 4, figsize=(8, 2.6))
    lineas, textos = [], []
    for i, nm in enumerate(CTRLS):
        a = ax[i]; a.set_xlim(-1, 1); a.set_ylim(-1, 1); a.set_aspect("equal"); a.axis("off")
        a.set_title(ETIQ[nm], color=COLOR[nm])
        ref, = a.plot([], [], color=GRIS, lw=1, ls="--")
        barra, = a.plot([], [], color=COLOR[nm], lw=3)
        bola, = a.plot([], [], "o", color=COLOR[nm], ms=7)
        a.plot(0, 0, "ks", ms=5)
        lineas.append((ref, barra, bola))
    txt = fig.text(0.5, 0.02, "", ha="center", fontsize=8)
    idx = np.arange(0, len(t), 5)

    def cuadro(k):
        for (ref, barra, bola), nm in zip(lineas, CTRLS):
            q, r = d["%s_q" % nm][k], d["%s_r" % nm][k]
            x, y = Lo * np.sin(q), -Lo * np.cos(q)
            barra.set_data([0, x], [0, y]); ref.set_data([0, Lo * np.sin(r)], [0, -Lo * np.cos(r)])
            mo = 0.0 if t[k] < 15 else 0.045
            bola.set_data([x], [y]); bola.set_markersize(4 + 200 * mo)
        txt.set_text("t = %.1f s   Mo = %s kg   tau_d = %s N m" % (t[k], "0" if t[k] < 15 else "0,045",
                                                                 "0,05" if 25 <= t[k] < 28 else "0"))
        return []
    an = animation.FuncAnimation(fig, cuadro, frames=idx, interval=50)
    an.save(R("animacion_E5.gif"), writer=animation.PillowWriter(fps=20))
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    rehacer = "--rehacer" in sys.argv
    n_mc = 40 if "--rapido" in sys.argv else 200
    modelado(); incertidumbre(); disenos(rehacer); muestreo(); rl()
    barrido_hinf(); df = escenarios(); montecarlo(n_mc); robustez(); preguntas(); animacion()
    import tablas_latex; tablas_latex.main()
    with open(R("resumen.json"), "w", encoding="utf-8") as f:
        json.dump(RESUMEN, f, indent=2, ensure_ascii=False, default=str)
    log("Listo en %.1f min" % ((time.time() - t0) / 60))
