# -*- coding: utf-8 -*-
"""figuras.py — Estilo común y gráficas comparativas (misma escala y límites en todos los ejes)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paleta categórica en orden fijo (validada para daltonismo en pares adyacentes) +
# estilo de línea como codificación secundaria (impresión en B/N).
COLOR = {"PID": "#257de0", "Hinf": "#f47230", "LPV": "#00b894", "RL": "#d28e05"}
LINEA = {"PID": "-", "Hinf": "--", "LPV": "-.", "RL": ":"}
ETIQ = {"PID": "PID", "Hinf": r"$\mathcal{H}_\infty$", "LPV": "LPV", "RL": r"RL residual"}
TEXTO, GRIS, REJILLA = "#1f2328", "#8a9099", "#e3e5e8"

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9.5,
                     "axes.labelcolor": TEXTO, "mathtext.fontset": "cm",
                     "legend.fontsize": 8, "legend.frameon": False, "savefig.dpi": 200})


def ejes(ax):
    ax.grid(True, color=REJILLA, linewidth=0.6)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(GRIS)
    ax.tick_params(colors=TEXTO, labelsize=8)


def guardar(fig, ruta):
    fig.savefig(ruta + ".pdf", bbox_inches="tight")
    fig.savefig(ruta + ".png", bbox_inches="tight")
    plt.close(fig)


def comparativa(regs, ruta, titulo="", ylim_q=None, ylim_u=(-1.5, 1.5), ylim_a=None, xlim=None):
    """q(t), u(t) y q''(t) de todos los controladores en los mismos ejes."""
    fig, ax = plt.subplots(3, 1, figsize=(7.0, 6.0), sharex=True)
    primero = True
    for nm, reg in regs.items():
        t = reg["t"]
        if primero:
            ax[0].plot(t, np.degrees(reg["r"]), color=GRIS, lw=1.0, ls=(0, (4, 2)), label="referencia")
            primero = False
        kw = dict(color=COLOR[nm], ls=LINEA[nm], lw=1.4, label=ETIQ[nm])
        ax[0].plot(t, np.degrees(reg["q"]), **kw)
        ax[1].step(t, reg["u"], where="post", **kw)
        ax[2].plot(t, reg["acc"], **kw)
    ax[1].axhline(1.4, color=GRIS, lw=0.7, ls=":"); ax[1].axhline(-1.4, color=GRIS, lw=0.7, ls=":")
    ax[0].set_ylabel(r"$q$ (grados)"); ax[1].set_ylabel(r"$u$ (V)"); ax[2].set_ylabel(r"$\ddot q$ (rad/s$^2$)")
    ax[2].set_xlabel("Tiempo (s)")
    if ylim_q: ax[0].set_ylim(*ylim_q)
    if ylim_u: ax[1].set_ylim(*ylim_u)
    if ylim_a: ax[2].set_ylim(*ylim_a)
    if xlim: ax[2].set_xlim(*xlim)
    for a in ax:
        ejes(a)
    ax[0].legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.02), borderaxespad=0)
    if titulo:
        fig.suptitle(titulo, x=0.02, ha="left", fontsize=9.5)
    fig.align_ylabels(ax)
    fig.tight_layout(h_pad=0.4)
    guardar(fig, ruta)
