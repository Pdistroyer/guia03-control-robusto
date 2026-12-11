# -*- coding: utf-8 -*-
"""
tablas_latex.py — Convierte las tablas CSV de resultados/ en tablas LaTeX (resultados/tex/)
para que la tesis use exactamente los números que produce el código.
Uso: python3 tablas_latex.py   (main.py lo llama al final)
"""
import os
import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
TEX = os.path.join(RES, "tex")
NOM = {"PID": "PID", "Hinf": r"$\mathcal{H}_\infty$", "LPV": "LPV", "RL": "RL residual"}


def f(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "---"
    if isinstance(x, (float, np.floating)) and np.isinf(x):
        return r"$\infty$"
    if isinstance(x, (bool, np.bool_)):
        return "sí" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(x)
    try:
        return ("{:.%df}" % d).format(float(x)).replace(".", "{,}")
    except (TypeError, ValueError):
        return str(x)


def escribe(nombre, cuerpo):
    os.makedirs(TEX, exist_ok=True)
    with open(os.path.join(TEX, nombre + ".tex"), "w", encoding="utf-8") as fh:
        fh.write(cuerpo)


def tabla(df, cols, cab, formato, dec=None):
    dec = dec or {}
    filas = [" & ".join(cab) + r" \\ \midrule"]
    for _, r in df.iterrows():
        filas.append(" & ".join(NOM.get(r[c], r[c]) if c == "controlador" else
                                (f(r[c], dec.get(c, 2)) if not isinstance(r[c], str) else r[c])
                                for c in cols) + r" \\")
    return ("\\begin{tabular}{%s}\n\\toprule\n" % formato + "\n".join(filas) +
            "\n\\bottomrule\n\\end{tabular}\n")


def main():
    d = pd.read_csv(os.path.join(RES, "tab_indices_escenarios.csv"))
    def caso(c):
        if c.startswith("Mo="):
            return r"$M_o=%s$" % c[3:].replace(".", "{,}")
        if "->" in c:
            a, b = c.split("->")
            return r"$%s\to%s$" % (a, b)
        return {"carga t=15": r"carga ($t=15$ s)", "torque 25-28": r"$\tau_d$ (25--28 s)"}.get(c, c)
    d["caso"] = d["caso"].map(caso)
    cab = ["Esc.", "Ctrl.", "Caso", "$M_p$ (\\%)", "$t_s$ (s)", "$|e_{ss}|$ (°)", "IAE", "ITAE",
           "$|u|_{\\max}$", "$\\sum u^2T$", "TV", "Sat. (\\%)"]
    cols = ["escenario", "controlador", "caso", "Mp", "ts", "ess", "IAE", "ITAE", "umax", "energia", "TV", "sat"]
    for esc in ("E1", "E3", "E4", "E8"):
        x = d[d.escenario == esc]
        escribe("tab_%s" % esc, tabla(x, cols, cab, "lllrrrrrrrrr"))
    x = d[d.escenario == "E1"].copy()
    escribe("tab_tcomp", tabla(x, ["controlador", "t_comp_us"], ["Controlador", "Tiempo por muestra ($\\mu$s)"], "lr", {"t_comp_us": 1}))
    # E2: resumen peor caso por controlador
    e2 = d[d.escenario == "E2"].groupby("controlador", sort=False).agg(Mp=("Mp", "max"), ts=("ts", "max"),
                                                                      ess=("ess", "max"), ITAE=("ITAE", "max")).reset_index()
    escribe("tab_E2", tabla(e2, ["controlador", "Mp", "ts", "ess", "ITAE"],
                            ["Controlador", "$M_p$ máx. (\\%)", "$t_s$ máx. (s)", "$|e_{ss}|$ máx. (°)", "ITAE máx."], "lrrrr"))
    # E5
    x = d[(d.escenario == "E5") & d.caso.str.contains("to")]
    escribe("tab_E5", tabla(x, ["controlador", "caso", "Mp", "ts", "ess", "ITAE", "TV"],
                            ["Ctrl.", "Cambio (°)", "$M_p$ (\\%)", "$t_s$ (s)", "$|e_{ss}|$ (°)", "ITAE", "TV"], "llrrrrr"))
    x = d[(d.escenario == "E5") & ~d.caso.str.contains("to") & (d.caso != "global")]
    escribe("tab_E5_dist", tabla(x, ["controlador", "caso", "dev_max", "t_retorno"],
                                 ["Ctrl.", "Perturbación", "Desv. máx. (°)", "Retorno a $\\pm0{,}5^\\circ$ (s)"], "llrr"))
    x = d[(d.escenario == "E5") & (d.caso == "global")]
    escribe("tab_E5_glob", tabla(x, ["controlador", "IAE", "ISE", "ITAE", "umax", "energia", "TV", "sat"],
                                 ["Ctrl.", "IAE", "ISE", "ITAE", "$|u|_{\\max}$", "$\\sum u^2T$", "TV", "Sat. (\\%)"], "lrrrrrrr"))
    x = d[d.escenario == "E6"]
    escribe("tab_E6", tabla(x, ["controlador", "caso", "dev_max", "t_retorno", "umax", "TV"],
                            ["Ctrl.", "Caso", "Desv. máx. (°)", "Retorno (s)", "$|u|_{\\max}$ (V)", "TV"], "llrrrr"))
    # Monte Carlo
    m = pd.read_csv(os.path.join(RES, "tab_montecarlo_estadisticos.csv"))
    filas = []
    for c in ("PID", "Hinf", "LPV", "RL"):
        y = m[m.controlador == c].set_index("indice")
        g = lambda k, col: y.loc[k, col] if k in y.index else np.nan
        filas.append(dict(controlador=c, Mp=f"{f(g('Mp','media'))} / {f(g('Mp','desv'))} / {f(g('Mp','peor'))}",
                          ts=f"{f(g('ts','media'))} / {f(g('ts','desv'))} / {f(g('ts','peor'))}",
                          ess=f"{f(g('ess','media'),3)} / {f(g('ess','desv'),3)} / {f(g('ess','peor'),3)}",
                          ITAE=f"{f(g('ITAE','media'),3)} / {f(g('ITAE','peor'),3)}",
                          cumple=f(g('cumple_S1_S3_pct', 'media'), 1)))
    escribe("tab_MC", tabla(pd.DataFrame(filas), ["controlador", "Mp", "ts", "ess", "ITAE", "cumple"],
                            ["Ctrl.", "$M_p$ (\\%) med./desv./peor", "$t_s$ (s) med./desv./peor",
                             "$|e_{ss}|$ (°) med./desv./peor", "ITAE med./peor", "Cumple S1--S3 (\\%)"], "lccccc"))
    # márgenes
    g = pd.read_csv(os.path.join(RES, "tab_margenes.csv"))
    res = []
    for (c, q0), y in g.groupby(["controlador", "q0"], sort=False):
        res.append(dict(controlador=c, q0="%d°" % q0, Ms=y.Ms.max(), GM=y.GM.abs().min(), PM=y.PM.min(),
                        DM=y.DM.min(), est="%d/%d" % (y.estable.sum(), len(y))))
    escribe("tab_margenes", tabla(pd.DataFrame(res), ["controlador", "q0", "Ms", "GM", "PM", "DM", "est"],
                                  ["Ctrl.", "$q_0$", "$M_s$ máx.", "$|$GM$|$ mín. (dB)", "PM mín. (°)",
                                   "Margen de retardo mín. (s)", "Estables"], "llrrrrr", {"DM": 3}))
    # familia, muestreo, PG3, PG5, LPV
    fam = pd.read_csv(os.path.join(RES, "tab_familia.csv"))
    fam["polos"] = [r"$%s\pm j%s$" % (f(a, 3), f(b, 3)) for a, b in zip(fam.polo_re, fam.polo_im)]
    escribe("tab_familia", tabla(fam, ["Mo", "Kp", "ap", "bp", "wn", "zeta", "G0", "polos", "rango_ctrb", "rango_obsv"],
                                 ["$M_o$ (kg)", "$K_p$", "$a_p$", "$b_p$", "$\\omega_n$", "$\\zeta$", "$G(0)$", "Polos",
                                  "rg$\\,\\mathcal C$", "rg$\\,\\mathcal O$"], "rrrrrrrcrr",
                                 {"Mo": 3, "Kp": 4, "ap": 4, "bp": 4, "wn": 3, "zeta": 3, "G0": 3}))
    lv = pd.read_csv(os.path.join(RES, "tab_lineal_vs_no_lineal.csv"))
    escribe("tab_lineal_vs_no_lineal", tabla(lv, ["angulo", "Mo", "u", "q_lineal_final", "q_no_lineal_final", "error_pct"],
                                             ["$q$ objetivo (°)", "$M_o$ (kg)", "$u$ (V)", "$q$ lineal (°)", "$q$ no lineal (°)",
                                              "Error (\\%)"], "rrrrrr", {"angulo": 0, "Mo": 3, "u": 3, "error_pct": 1}))
    mu = pd.read_csv(os.path.join(RES, "tab_muestreo.csv"))
    mu["ctrl"] = mu.ctrl.map(NOM)
    escribe("tab_muestreo", tabla(mu, ["ctrl", "Mo", "w_BW", "ws_sobre_wBW"],
                                  ["Ctrl.", "$M_o$ (kg)", "$\\omega_{BW}$ (rad/s)", "$\\omega_s/\\omega_{BW}$"], "lrrr", {"Mo": 3, "ws_sobre_wBW": 1}))
    p5 = pd.read_csv(os.path.join(RES, "tab_PG5.csv"))
    p5.loc[p5.bp < 1e-6, ["wn", "zeta", "G0"]] = np.nan
    escribe("tab_PG5", tabla(p5, ["q0", "Mo", "bp", "wn", "zeta", "G0", "polos"],
                             ["$q_0$ (°)", "$M_o$ (kg)", "$b_p\\cos q_0$", "$\\omega_n$", "$\\zeta$", "$G(0)$", "Polos"],
                             "rrrrrrl", {"q0": 0, "Mo": 3, "zeta": 3}))
    lv = pd.read_csv(os.path.join(RES, "tab_lpv_vertices.csv"))
    escribe("tab_lpv_vertices", tabla(lv, ["theta1", "s", "phi", "max_Re_lambda", "max_eig_AtP_PA"],
                                      ["$\\theta_1$", "$s=\\cos q_0$", "$\\phi$", "máx Re$\\,\\lambda(A_{cl})$",
                                       "máx $\\lambda(A_{cl}^TP+PA_{cl})$"], "rrrrr"))
    pf = pd.read_csv(os.path.join(RES, "tab_pid_familia.csv"))
    escribe("tab_pid_familia", tabla(pf, ["Mo", "Mp_lineal", "ts_lineal", "Ms", "umax45"],
                                     ["$M_o$ (kg)", "$M_p$ (\\%)", "$t_s$ (s)", "$M_s$", "$|u|_{\\max}$ (V)"], "rrrrr", {"Mo": 3}))
    iv = pd.read_csv(os.path.join(RES, "tab_indices_vs_Mo.csv"))
    piv = iv.pivot(index="Mo", columns="controlador", values="ITAE").reset_index()
    escribe("tab_itae_vs_Mo", tabla(piv, ["Mo", "PID", "Hinf", "LPV", "RL"],
                                    ["$M_o$ (kg)", "PID", "$\\mathcal{H}_\\infty$", "LPV", "RL"], "rrrrr",
                                    {"Mo": 3, "PID": 3, "Hinf": 3, "LPV": 3, "RL": 3}))
    bh = pd.read_csv(os.path.join(RES, "tab_barrido_hinf.csv"))
    bh["ts_E3"] = bh.ts_E3.str.replace(".", "{,}", regex=False)
    escribe("tab_barrido_hinf", tabla(bh, ["M", "wB", "gamma", "RS", "NP", "RP", "ts_E3", "dev_carga_E5"],
                                      ["$M$", "$\\omega_B^*$", "$\\gamma$", "RS", "NP", "RP", "$t_s$ E3 (s)", "Desv. carga E5 (°)"],
                                      "rrrrrrcr", {"M": 1, "wB": 1, "gamma": 3}))
    print("tablas LaTeX en", TEX)


if __name__ == "__main__":
    main()
