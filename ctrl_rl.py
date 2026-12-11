# -*- coding: utf-8 -*-
"""
ctrl_rl.py — Control residual por aprendizaje por refuerzo (SAC) sobre el controlador H-inf.

    u = sat( u0 + du ),   u0 = H-inf (+ compensación de fricción),   |du| <= DELTA_MAX
El H-inf garantiza el desempeño base; la política aprende una corrección acotada
(Johannink et al., 2019). Recompensa por muestra:
    r_k = -0,1 [ min(|r_m - y|/E_REF, 10) + LAMBDA_D (d(du)/DELTA_MAX)^2 + LAMBDA_R (du/DELTA_MAX)^2 ]
con r_m la salida de un modelo de referencia 1/(TAU_M s + 1)^2 (respuesta deseada sin
sobreimpulso). Una primera versión que penalizaba e = r - y y la energía de u produjo una
política que frenaba la respuesta e incumplía S8 (documentado en la tesis). Entrenamiento con aleatorización de dominio sobre la planta
común (mismas ecuaciones que servo_base.f_servo, integradas con RK4 en flotantes).

Uso:
    python3 ctrl_rl.py entrenar      # 3 semillas -> resultados/rl/
"""
import os
import sys
import math
import json
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import control as ct
from servo_base import PAR, Q_ENC
from modelo import T, SUB

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados", "rl")
DELTA_MAX = 0.25            # V (aprox. 18 % de u_max): corrección acotada
SEMILLAS = (0, 1, 2)
PASOS = 60_000              # pasos de entrenamiento por semilla
TAU_M = 0.2                 # modelo de referencia r_m = r/(TAU_M s + 1)^2 (sin sobreimpulso)
LAMBDA_D, LAMBDA_R = 0.5, 0.05
E_MAX = 0.8                 # rad (normalización de la observación)
E_REF = 0.05                # rad (escala del error en la recompensa, ~3 grados)


def fabrica_base(friccion=True):
    from controladores import fab_hinf
    return fab_hinf(friccion)


class Caracteristicas:
    """Modelo de referencia y diferenciador (mismos para entrenamiento e inferencia)."""
    def __init__(self):
        self.F = ct.ss(ct.sample_system(ct.tf([1], [TAU_M**2, 2 * TAU_M, 1]), T, "zoh"))
        self.D = ct.ss(ct.sample_system(ct.tf([60.0**2, 0], [1, 2 * 0.8 * 60, 60.0**2]), T, "tustin"))
        self.reiniciar()

    def reiniciar(self):
        self.xf = np.zeros((self.F.nstates, 1))
        self.xd = np.zeros((self.D.nstates, 1))
        self.du = 0.0

    def __call__(self, r, y, u0):
        rf = (self.F.C @ self.xf + self.F.D * r).item()
        self.xf = self.F.A @ self.xf + self.F.B * r
        w = (self.D.C @ self.xd + self.D.D * y).item()
        self.xd = self.D.A @ self.xd + self.D.B * y
        self.em = rf - y                               # error respecto del modelo de referencia
        return np.array([(r - y) / E_MAX, (rf - y) / E_MAX, y / 1.6, w / 5.0, u0 / 1.4,
                         self.du / DELTA_MAX, math.cos(y)], dtype=np.float32)


# ---------------------------------------------------------------- entorno
class EntornoServo(gym.Env):
    """Episodios de 8 s (tres cambios de referencia, como en E5) con carga, parámetros y
    disturbio aleatorios (aleatorización de dominio)."""
    metadata = {}

    def __init__(self, duracion=8.0, semilla=None):
        self.n = int(round(duracion / T))
        self.observation_space = spaces.Box(-10, 10, (7,), np.float32)
        self.action_space = spaces.Box(-1, 1, (1,), np.float32)
        self.base = fabrica_base()
        self.car = Caracteristicas()
        self.rng = np.random.default_rng(semilla)

    # ---- dinámica (idéntica a servo_base.f_servo) en flotantes
    def _coef(self, Mo):
        p = self.p
        B = p["n"]**2 * p["bm"] + p["bL"]
        Jeff = p["n"]**2 * p["Jm"] + p["JL"]
        M = Jeff + p["m"] * p["Lo"]**2 / 3 + Mo * p["Lo"]**2 + 0.4 * Mo * p["Ro"]**2
        N = p["g"] * p["Lo"] * (Mo + p["m"] / 2)
        Bt = B + p["n"]**2 * p["K"] * p["E"] / p["R"]
        kt = p["n"] * p["K"] * p["Kact"] / p["R"]
        return M, N, Bt, kt

    def _integra(self, u, Mo, td):
        M, N, Bt, kt = self._coef(Mo)
        Cc = self.p["Cc"]
        q, w = self.x
        h = T / SUB

        def f(q, w):
            return w, (kt * u - N * math.sin(q) - Bt * w - Cc * math.tanh(w / 1e-3) - td) / M
        for _ in range(SUB):
            a1, b1 = f(q, w)
            a2, b2 = f(q + h / 2 * a1, w + h / 2 * b1)
            a3, b3 = f(q + h / 2 * a2, w + h / 2 * b2)
            a4, b4 = f(q + h * a3, w + h * b3)
            q += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            w += h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        self.x = (q, w)

    def _medir(self):
        y = self.x[0] + math.radians(0.05) * self.rng.standard_normal()
        return Q_ENC * round(y / Q_ENC)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        g = self.rng
        self.p = dict(PAR)
        for k in ("R", "K", "E", "bm", "Cc"):
            self.p[k] = PAR[k] * g.uniform(0.9, 1.1)
        self.Mo0, self.Mo1 = g.uniform(0, 0.045), g.uniform(0, 0.045)
        self.t_carga = g.uniform(2.0, 7.0) if g.random() < 0.4 else 1e9
        q0 = 0.0                                   # arranque en reposo, varilla colgando
        self.r0 = q0
        self.tr = [g.uniform(0.2, 1.0), g.uniform(2.8, 3.5), g.uniform(5.5, 6.0)]
        self.rr = [math.radians(g.uniform(-20, 95)) for _ in range(3)]
        self.td_amp = g.uniform(-0.05, 0.05) if g.random() < 0.3 else 0.0
        self.td_t0 = g.uniform(1.5, 6.0); self.td_t1 = self.td_t0 + g.uniform(0.5, 3)
        self.x = (q0, 0.0)
        self.k = 0
        self.base.reiniciar()
        self.car.reiniciar()
        self._prepara()
        return self.obs, {}

    def _r(self, t):
        r = self.r0
        for ti, ri in zip(self.tr, self.rr):
            if t >= ti:
                r = ri
        return r

    def _prepara(self):
        t = self.k * T
        self.y = self._medir()
        self.r = self._r(t)
        self.u0 = self.base.paso(self.r, self.y, t)
        self.obs = self.car(self.r, self.y, self.u0)

    def step(self, a):
        t = self.k * T
        du = DELTA_MAX * float(np.clip(a[0], -1, 1))
        u = min(max(self.u0 + du, -PAR["u_max"]), PAR["u_max"])
        self.base.aplicado(u - du)
        Mo = self.Mo0 if t < self.t_carga else self.Mo1
        td = self.td_amp if self.td_t0 <= t < self.td_t1 else 0.0
        self._integra(u, Mo, td)
        em = self.car.em                           # error frente al modelo de referencia
        rew = -0.1 * (min(abs(em) / E_REF, 10.0)
                      + LAMBDA_D * ((du - self.car.du) / DELTA_MAX)**2 + LAMBDA_R * (du / DELTA_MAX)**2)
        self.car.du = du
        self.k += 1
        self._prepara()
        trunc = self.k >= self.n
        return self.obs, float(rew), False, trunc, {}


# ---------------------------------------------------------------- inferencia
class PoliticaNumpy:
    """Media determinista del actor SAC evaluada con numpy (inferencia ligera)."""
    def __init__(self, ruta):
        d = np.load(ruta)
        self.W = [(d["w%d" % i], d["b%d" % i]) for i in range(int(d["n"]))]

    def __call__(self, obs):
        h = obs.astype(np.float64)
        for i, (W, b) in enumerate(self.W):
            h = W @ h + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
        return np.tanh(h)


def exporta_actor(modelo, ruta):
    sd = {k: v.cpu().numpy() for k, v in modelo.actor.state_dict().items()}
    capas = [("latent_pi.0", None), ("latent_pi.2", None), ("mu", None)]
    out = {}
    for i, (nm, _) in enumerate(capas):
        out["w%d" % i], out["b%d" % i] = sd[nm + ".weight"], sd[nm + ".bias"]
    out["n"] = len(capas)
    np.savez(ruta, **out)


class ControladorResidual:
    def __init__(self, ruta=None, friccion=True, nombre="RL"):
        ruta = ruta or os.path.join(DIR, "politica_elegida.npz")
        self.pol = PoliticaNumpy(ruta)
        self.base = fabrica_base(friccion)
        self.car = Caracteristicas()
        self.nombre = nombre

    def reiniciar(self):
        self.base.reiniciar()
        self.car.reiniciar()

    def paso(self, r, y, t):
        self.u0 = self.base.paso(r, y, t)
        obs = self.car(r, y, self.u0)
        self.du = DELTA_MAX * float(self.pol(obs)[0])
        return self.u0 + self.du

    def aplicado(self, u_sat):
        self.base.aplicado(u_sat - self.du)
        self.car.du = self.du


# ---------------------------------------------------------------- entrenamiento
def entrenar(semilla, pasos=PASOS):
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.monitor import Monitor
    torch.set_num_threads(1)
    os.makedirs(DIR, exist_ok=True)
    env = Monitor(EntornoServo(semilla=semilla), os.path.join(DIR, "monitor_s%d" % semilla))
    modelo = SAC("MlpPolicy", env, seed=semilla, learning_rate=3e-4, buffer_size=100_000,
                 batch_size=256, gamma=0.98, tau=0.01, learning_starts=2000, train_freq=1,
                 policy_kwargs=dict(net_arch=[64, 64]), verbose=0, device="cpu")
    t0 = time.time()
    modelo.learn(total_timesteps=pasos)
    dur = time.time() - t0
    modelo.save(os.path.join(DIR, "sac_s%d" % semilla))
    exporta_actor(modelo, os.path.join(DIR, "politica_s%d.npz" % semilla))
    with open(os.path.join(DIR, "tiempo_s%d.json" % semilla), "w") as f:
        json.dump(dict(semilla=semilla, pasos=pasos, segundos=dur), f)
    return dur


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "entrenar":
        s = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        print("semilla", s, "duración %.0f s" % entrenar(s))
