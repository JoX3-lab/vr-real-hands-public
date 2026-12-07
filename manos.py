# -*- coding: utf-8 -*-
"""VR Real Hands (ligera) - deteccion de manos para el modo "Camaras y volante".

- Manos: MediaPipe en las dos camaras (en un hilo aparte) -> 21 puntos en 3D. Se pasan al MUNDO con la posicion
  de la cabeza en el momento de la imagen, asi no se arrastran al girar la cabeza.
- Volante: un aro del tamano real, colocado con "Calibrar volante" (agarrandolo con las dos manos a las 9 y 3)
  y girado con el eje del volante real.
- Agarre: si una mano esta en el aro, se "pega" al aro y gira con el angulo real del volante en cada imagen.
- Mascara: de cada camara se deja ver solo lo que hay donde estan las manos, los antebrazos y el volante.
"""
import time, threading
from collections import deque
import numpy as np
import cv2
import base as prueba
from base import log, emparejar, pnp_mano, Seguidor, EXTR

CONEX = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12),
         (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20), (0, 5), (0, 17)]
PALMA = [0, 1, 5, 9, 13, 17]
AGARRE = [5, 9, 13, 17, 6, 10, 14, 18]          # nudillos y primeras falanges: por aqui pasa el aro al agarrarlo
RADIO_DEDO = {0: 0.011, 1: 0.011, 2: 0.010, 3: 0.009, 4: 0.008}   # por articulacion (aprox.)

def radio_punto(k):
    if k == 0: return 0.020
    f = (k - 1) % 4          # 0 base, 1, 2, 3 punta
    return [0.0105, 0.0095, 0.0085, 0.0075][f]

def proyectar_camara(Ph, ci):
    """Puntos en el sistema de la cabeza (Nx3) -> pixeles (u, v) de la imagen 640x480 de la camara ci y si se ven.
    Mismo modelo de lente que la reproyeccion de la capa (ojo de pez r = f * theta)."""
    Rc, tc = EXTR[ci]
    d = (Ph - tc) @ Rc
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    rxy = np.hypot(dx, dy); theta = np.arctan2(rxy, -dz)
    k = np.where(rxy > 1e-9, prueba.F_EQ * theta / np.maximum(rxy, 1e-9), prueba.F_EQ)
    u = prueba.CX + dx * k; v = prueba.CY - dy * k
    ok = (dz < 0) & (theta < 1.4) & (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    return u, v, ok

def prioridad_baja():
    """Este hilo cede el procesador al juego y a la imagen (la deteccion de manos puede esperar unos milisegundos)."""
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetThreadPriority(k.GetCurrentThread(), -1)        # THREAD_PRIORITY_BELOW_NORMAL
    except Exception:
        pass

# ------------------------------------------------------------------ deteccion de manos (hilo aparte)
class Manos3D:
    def __init__(self, complejidad=1):
        from concurrent.futures import ThreadPoolExecutor
        self.complejidad = complejidad; self.dets = None; self.fallo = False
        self.intervalo = 0.05                                # segundos minimos entre detecciones (lo ajusta el programa)
        self.pool = ThreadPoolExecutor(max_workers=2, initializer=prioridad_baja)
        self.seg = Seguidor()
        self.kdq = [deque(maxlen=90), deque(maxlen=90)]
        self.lock = threading.Lock(); self.evento = threading.Event()
        self.pendiente = None
        self.resultado = {}            # hueco -> (t_imagen, P_mundo 21x3, estereo)
        self.vel = {}                  # hueco -> velocidad de cada punto (21x3, m/s), para adelantar la mano
        self.parar = False
        self.n = 0; self.t_proc = 0.0; self.t_info = time.time()
        # fondo medido (puntos 3D del mundo por detras del volante): se pone en negro en la imagen que ve MediaPipe
        # (la mesa iluminada detras de las manos le confunde). None = no se quita nada.
        self.fondo = None; self._fondo_id = None; self._fondo_pts = None
        self.n_mp = 0; self.n_fondo = 0; self.t_fondo = 0.0
        self.hilo = threading.Thread(target=self._bucle, daemon=True); self.hilo.start()

    def _cargar(self):
        """MediaPipe se carga dentro del hilo: asi la imagen no se congela mientras arranca (~1 s)."""
        import mediapipe as mp
        mpm = mp.solutions.hands
        self.dets = [mpm.Hands(static_image_mode=False, max_num_hands=2, model_complexity=self.complejidad,
                               min_detection_confidence=prueba.DET_CONF, min_tracking_confidence=prueba.TRACK_CONF) for _ in range(2)]
        log("Deteccion de manos iniciada (MediaPipe, complejidad %d)." % self.complejidad)

    def enviar(self, frame, H_img, t_img):
        """Ultima imagen y posicion de la cabeza cuando se tomo. Si el hilo va ocupado, se queda la mas nueva."""
        with self.lock:
            self.pendiente = (frame, H_img, t_img)
        self.evento.set()

    def _kcorr(self, ci):
        return float(np.median(self.kdq[ci])) if len(self.kdq[ci]) >= 10 else 1.0

    def _bucle(self):
        prioridad_baja()
        try:
            self._cargar()
        except Exception as e:
            log("Deteccion de manos: no se pudo cargar MediaPipe:", repr(e)); self.fallo = True; return
        while not self.parar:
            self.evento.wait(0.5); self.evento.clear()
            with self.lock:
                p, self.pendiente = self.pendiente, None
            if p is None:
                continue
            try:
                self._procesar(*p)
            except Exception as e:
                log("Modo 3D: error detectando manos:", repr(e))

    def _procesar(self, frame, H_img, t_img):
        t0 = time.time()
        alto = frame.shape[0]; mitad = frame.shape[1] // 2
        crudos = [frame[:, :mitad], frame[:, mitad:]]
        self.n_mp += 1
        try:
            quitar = self._mascaras_fondo(H_img, t_img, mitad, alto)
        except Exception as e:
            quitar = None; self.fondo = None
            log("Deteccion de manos: no se pudo quitar el fondo (%r). Sigo sin quitarlo." % (e,))
        if quitar is not None:                               # el fondo en negro ANTES de ajustar el contraste
            crudos = [cv2.multiply(crudos[i], cv2.bitwise_not(quitar[i]), scale=1.0 / 255.0) for i in range(2)]
            self.n_fondo += 1
        ojos = [prueba.mejorar(crudos[0]), prueba.mejorar(crudos[1])]
        rgbs = [cv2.cvtColor(o, cv2.COLOR_GRAY2RGB) for o in ojos]
        res2d = [f.result() for f in [self.pool.submit(self.dets[i].process, rgbs[i]) for i in range(2)]]
        manos2d = [[], []]; mundo = [[], []]
        for i in range(2):
            if res2d[i].multi_hand_landmarks:
                wl = getattr(res2d[i], "multi_hand_world_landmarks", None)
                for k, lm in enumerate(res2d[i].multi_hand_landmarks):
                    manos2d[i].append(np.array([[q.x * mitad, q.y * alto] for q in lm.landmark]))
                    mundo[i].append(np.array([[q.x, q.y, q.z] for q in wl[k].landmark]) if (wl and k < len(wl)) else None)
        pares = emparejar(manos2d[0], manos2d[1])
        final = [(i_, j_, P_) for i_, j_, P_ in pares]
        usL = {q[0] for q in pares}; usR = {q[1] for q in pares}
        for ci in range(2):
            for k, m2 in enumerate(manos2d[ci]):
                if (k in usL) if ci == 0 else (k in usR): continue
                if mundo[ci][k] is None: continue
                Pm = pnp_mano(m2, mundo[ci][k], ci)
                if Pm is None: continue
                o = EXTR[ci][1]; Pm = Pm + (self._kcorr(ci) - 1.0) * (Pm[0] - o)
                if any(np.linalg.norm(Pm[0] - f_[2][0]) < 0.07 for f_ in final): continue
                final.append((k, -1, Pm) if ci == 0 else (-1, k, Pm))
        for (pi, pj, Pe) in pares:                       # aprende la correccion de distancia de 1 camara
            for ci, kk in ((0, pi), (1, pj)):
                if mundo[ci][kk] is None: continue
                Pm = pnp_mano(manos2d[ci][kk], mundo[ci][kk], ci)
                if Pm is None: continue
                o = EXTR[ci][1]
                rm = float(np.linalg.norm(Pe[0] - o) / max(np.linalg.norm(Pm[0] - o), 1e-6))
                if 0.5 < rm < 2.0: self.kdq[ci].append(rm)
        manos = self.seg.actualizar(final, t_img)
        R = H_img[:3, :3]; T = H_img[:3, 3]
        res = {}
        for h, (P, Pf, i_, j_) in manos.items():
            res[h] = (t_img, Pf @ R.T + T, i_ >= 0 and j_ >= 0)
        with self.lock:
            for h in (0, 1):
                if h in res:
                    prev = self.resultado.get(h)
                    v = np.zeros((21, 3))
                    if prev is not None:
                        dtd = res[h][0] - prev[0]
                        salto = float(np.linalg.norm(res[h][1][0] - prev[1][0]))
                        if 0.02 < dtd < 0.25 and salto < 0.25:          # detecciones seguidas de la misma mano
                            v = (res[h][1] - prev[1]) / dtd
                            n = np.linalg.norm(v, axis=1, keepdims=True)
                            v = v * np.minimum(1.0, 2.5 / np.maximum(n, 1e-6))   # como mucho 2,5 m/s
                            if h in self.vel:
                                v = 0.6 * v + 0.4 * self.vel[h]               # algo suavizada
                    self.vel[h] = v
                    self.resultado[h] = res[h]
        dt = time.time() - t0
        self.n += 1; self.t_proc += dt
        self.t_media = dt if not hasattr(self, "t_media") else 0.95 * self.t_media + 0.05 * dt
        self.n_total = getattr(self, "n_total", 0) + 1
        if False and self.complejidad == 1 and self.n_total > 60 and self.t_media > 0.075:   # desactivado: el modelo ligero apenas ahorra y ve peor las manos en 3D
            # procesador cargado: modelo ligero de MediaPipe (aprox. la mitad de trabajo, algo menos preciso)
            import mediapipe as mp
            self.complejidad = 0
            self.dets = [mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=0,
                                                  min_detection_confidence=prueba.DET_CONF, min_tracking_confidence=prueba.TRACK_CONF) for _ in range(2)]
            log("Deteccion de manos: tarda %.0f ms por imagen (procesador cargado): paso al modelo ligero." % (1000 * self.t_media))
        espera = self.intervalo - dt                         # como mucho ~20 por segundo (5 con las dos manos en el aro): procesador para el juego
        if espera > 0:
            time.sleep(espera)
        if time.time() - self.t_info > 30:
            extra = ""
            if self.n_fondo:
                extra = " Fondo quitado en %d de %d (%.1f ms)." % (self.n_fondo, self.n_mp, 1000 * self.t_fondo / self.n_fondo)
            log("Modo 3D: %.1f detecciones por segundo, %.0f ms cada una.%s" % (self.n / (time.time() - self.t_info), 1000 * self.t_proc / max(self.n, 1), extra))
            self.n = 0; self.t_proc = 0.0; self.t_info = time.time(); self.n_mp = 0; self.n_fondo = 0; self.t_fondo = 0.0

    def _mascaras_fondo(self, H_img, t_img, ancho, alto):
        """Para cada camara: 255 donde se ve fondo medido (por detras del volante) y NO hay una mano conocida.
        - Las manos ya detectadas (adelantadas con su velocidad) se protegen con margen: su imagen nunca se borra.
        - Con menos de dos manos seguidas, una de cada 3 imagenes va sin quitar nada: asi se encuentra una mano NUEVA
          que aparezca delante del fondo (MediaPipe tambien sigue la mano con la imagen anterior)."""
        Xw = self.fondo
        if Xw is None or H_img is None or len(Xw) == 0:
            return None
        if self._fondo_id is not id(Xw):                     # menos puntos (se dibuja a un cuarto de resolucion)
            self._fondo_id = id(Xw)
            paso = max(1, len(Xw) // 6000)                   # a 160x120 sobran: con 6000 ya se cubre todo
            self._fondo_pts = np.ascontiguousarray(Xw[::paso], np.float32)
        t_e = time.time()
        with self.lock:
            prev = dict(self.resultado); vel = dict(self.vel)
        recientes = {h: r for h, r in prev.items() if -0.05 < t_img - r[0] < 0.6}
        if len(recientes) < 2 and self.n_mp % 3 == 0:
            return None
        R = H_img[:3, :3]; T = H_img[:3, 3]
        Xh = (self._fondo_pts - T) @ R                        # en el sistema de la cabeza de esta imagen
        manos_h = []
        for h, (t_d, P, _e) in recientes.items():
            dt = float(np.clip(t_img - t_d, 0.0, 0.15))
            Pp = P + vel.get(h, np.zeros((21, 3))) * dt
            fin = antebrazo(Pp)
            pts = np.vstack([Pp, fin[None, :]]) if fin is not None else Pp
            manos_h.append((pts - T) @ R)
        e = 4                                                 # se trabaja a 1/4 de resolucion
        w, h = ancho // e, alto // e
        res = []
        for ci in (0, 1):
            m = np.zeros((h, w), np.uint8)
            u, v, ok = proyectar_camara(Xh, ci)
            u = (u[ok] / e).astype(np.int32); v = (v[ok] / e).astype(np.int32)
            den = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            m[v[den], u[den]] = 255
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            if manos_h:
                prot = np.zeros((h, w), np.uint8)
                for Ph in manos_h:
                    uu, vv, okm = proyectar_camara(Ph, ci)
                    if okm.sum() < 10:
                        continue
                    Q = np.round(np.stack([uu[okm], vv[okm]], 1) * (4.0 / e)).astype(np.int32)
                    cv2.fillConvexPoly(prot, cv2.convexHull(Q), 255, cv2.LINE_8, shift=2)
                    prof = float(np.median(np.linalg.norm(Ph[okm] - EXTR[ci][1], axis=1)))
                    mg = int(np.clip(prueba.F_EQ * 0.05 / max(prof, 0.1) / e, 2, 25))   # 5 cm de margen
                    prot_m = cv2.dilate(prot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mg + 1, 2 * mg + 1)))
                    m = cv2.bitwise_and(m, cv2.bitwise_not(prot_m))
            m = cv2.GaussianBlur(m, (0, 0), 1.0)
            res.append(cv2.resize(m, (ancho, alto), interpolation=cv2.INTER_LINEAR))
        self.t_fondo += time.time() - t_e
        return res

    def manos(self):
        with self.lock:
            return dict(self.resultado)

    def velocidades(self):
        with self.lock:
            return dict(self.vel)

    def cerrar(self):
        self.parar = True; self.evento.set()
        try:
            self.pool.shutdown(wait=False)
        except Exception:
            pass

# ------------------------------------------------------------------ volante
def rot_eje(n, ang):
    n = n / np.linalg.norm(n); K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

# Mano agarrando el aro (puno), en el sistema del agarre: x = a lo largo del aro hacia las 12, y = hacia fuera del aro,
# z = hacia el piloto. El tubo del aro esta en el origen (radio ~1,4 cm). Medidas aproximadas de una mano adulta.
PUNO = np.array([
    [0.000, 0.040, 0.085],                                                    # 0 muneca (hacia el piloto)
    [0.022, 0.035, 0.060], [0.040, 0.022, 0.038], [0.045, 0.000, 0.032], [0.042, -0.016, 0.022],   # pulgar
    [0.030, 0.030, 0.028], [0.032, 0.020, -0.018], [0.030, -0.006, -0.028], [0.028, -0.022, -0.012],  # indice
    [0.010, 0.032, 0.026], [0.011, 0.022, -0.020], [0.010, -0.006, -0.031], [0.009, -0.023, -0.014],  # corazon
    [-0.009, 0.031, 0.024], [-0.009, 0.021, -0.019], [-0.009, -0.005, -0.029], [-0.009, -0.020, -0.013],  # anular
    [-0.026, 0.028, 0.022], [-0.026, 0.019, -0.016], [-0.025, -0.002, -0.024], [-0.024, -0.015, -0.011],  # menique
])

def puno_en_aro(V, radio, phi, ang, hombro=None):
    """Puno agarrando el aro en el angulo phi (del volante sin girar; 0 = las 3, pi/2 = las 12), con el volante girado ang.
    hombro: posicion aproximada del hombro de ese lado (mundo); el antebrazo apunta hacia el, como el brazo real."""
    C = V[:3, 3]; r = V[:3, 0]; u = V[:3, 1]; n = V[:3, 2]
    a = phi + ang
    d = np.cos(a) * r + np.sin(a) * u                    # hacia fuera
    t = -np.sin(a) * r + np.cos(a) * u                   # tangente antihoraria
    x = t if np.cos(phi) >= 0 else -t                    # el pulgar mira hacia las 12 (lado derecho: antihorario)
    p = C + radio * d
    P = p[None, :] + PUNO[:, 0:1] * x[None, :] + PUNO[:, 1:2] * d[None, :] + PUNO[:, 2:3] * n[None, :]
    # punto 22: hacia el codo (hacia el piloto, hacia abajo y algo hacia fuera), para dibujar el antebrazo
    if hombro is not None:                                   # el antebrazo va de la muneca hacia el hombro (no gira con el volante)
        dirc = np.asarray(hombro, float) - P[0]; dirc /= np.linalg.norm(dirc) + 1e-12
    else:
        fuera = np.cos(phi) * r                              # lado del cuerpo (sin girar con el volante)
        dirc = n * 1.0 - u * 0.55 + fuera * 0.35; dirc /= np.linalg.norm(dirc)
    return np.vstack([P, P[0] + dirc * 0.17])

def antebrazo(P):
    """Extremo del antebrazo: el punto 22 si lo hay (puno), o prolongando muneca-nudillos (mano detectada)."""
    if len(P) > 21:
        return P[21]
    d = P[0] - P[9]; nd = np.linalg.norm(d)
    return None if nd < 1e-6 else P[0] + d / nd * 0.17

MANTENER_AGARRE = 30.0      # s: una mano agarrada que deja de detectarse sigue en el aro (MediaPipe pierde a menudo el puno)
MANTENER_CAMARA = 3.0       # s: en el modo camaras y volante, menos: si la mano ya no esta, no se ve un "antebrazo fantasma"
                            # con el fondo de detras (piernas, mesa); el aro ya deja ver la mano que lo agarra

class Agarre:
    """Mano pegada al aro: se guarda en el sistema del volante (sin girar) y gira con el angulo real."""
    def __init__(self):
        self.activa = False; self.local = None; self.t_ult = -9.0; self.t_det = -9.0; self.phi = 0.0; self.lejos = 0

    def actualizar(self, P, t_det, V, radio, ang_det, ahora):
        """P: mano detectada (mundo). Decide si esta agarrando y guarda la mano en el sistema del volante."""
        C = V[:3, 3]; n = V[:3, 2]
        g = P[AGARRE].mean(0)
        q = g - ((g - C) @ n) * n
        d = q - C; nd = np.linalg.norm(d)
        if nd < 1e-6:
            self.activa = False; return
        p = C + radio * d / nd
        dist = float(np.linalg.norm(g - p))
        umbral = 0.12 if self.activa else 0.085                # histeresis: cuesta mas soltar que agarrar
        if dist < umbral:
            Pc = P + (p - g)                                    # la mano exactamente sobre el aro
            Rinv = rot_eje(n, -ang_det)                         # se lleva a "volante centrado"
            self.local = (Pc - C) @ Rinv.T
            dl = Rinv @ d
            phi = float(np.arctan2(dl @ V[:3, 1], dl @ V[:3, 0]))   # donde agarra (con el volante recto)
            if self.activa:
                # ya estaba agarrando: la deteccion tiene varios cm de error, asi que el puno no se mueve por
                # cambios pequenos (menos de 4 cm a lo largo del aro) y los grandes se siguen poco a poco
                dphi = (phi - self.phi + np.pi) % (2 * np.pi) - np.pi
                if abs(dphi) * radio > 0.04:
                    self.phi = float(self.phi + 0.35 * dphi)
            else:
                self.phi = phi
            self.activa = True; self.t_ult = ahora; self.lejos = 0
        elif self.activa and self.lejos < 1:
            self.lejos += 1                                     # una sola deteccion lejos no suelta la mano (puede ser un error)
        else:
            self.activa = False
        self.t_det = t_det

    def mano(self, V, ang_ahora):
        C = V[:3, 3]; n = V[:3, 2]
        return self.local @ rot_eje(n, ang_ahora).T + C

class Render3D:
    def __init__(self):
        self.agarres = {0: Agarre(), 1: Agarre()}

    HOMBRO = np.array([0.19, -0.28, 0.06])              # hombro derecho respecto a la cabeza (m; el izquierdo, x negativa)

    def _hombro(self, h):
        """Posicion aproximada del hombro (0 = izquierdo, 1 = derecho) a partir de la cabeza (self.cabeza, 4x4 mundo)."""
        H = getattr(self, "cabeza", None)
        if H is None:
            return None
        o = self.HOMBRO * np.array([1.0 if h == 1 else -1.0, 1.0, 1.0])
        return H[:3, :3] @ o + H[:3, 3]

    def seleccionar(self, manos_det, V, radio, ang_ahora, ang_en, ahora, libre=0.35, mantener=MANTENER_AGARRE):
        """Manos a dibujar: pegadas al aro (giran con el angulo real) o libres (ultima deteccion reciente)."""
        manos = {}
        for h in (0, 1):                                     # manos en el aro que ya no se detectan: siguen agarrando
            if h not in manos_det and V is not None and self.agarres[h].activa and ahora - self.agarres[h].t_ult < mantener:
                manos[h] = puno_en_aro(V, radio, self.agarres[h].phi, ang_ahora, self._hombro(h))
        for h, (t_det, P, _est) in manos_det.items():
            ag = self.agarres[h]
            if V is not None and ag.activa and ahora - t_det > 0.3:      # la deteccion es vieja: sigue en el aro
                manos[h] = puno_en_aro(V, radio, ag.phi, ang_ahora, self._hombro(h)); continue
            if V is not None and t_det != ag.t_det:
                ag.actualizar(P, t_det, V, radio, ang_en(t_det), ahora)
            if V is not None and ag.activa and ahora - ag.t_ult < mantener:
                manos[h] = puno_en_aro(V, radio, ag.phi, ang_ahora, self._hombro(h))   # puno que gira con el volante real
            elif ahora - t_det < libre:
                manos[h] = P
        return manos

    def mascara(self, manos_det, V, radio, ang_img, ang_en, A, Wp, Hp, centro, OW, OH, ahora, vel=None, t_img=None, con_volante=True,
                con_nucleo=False, corte=None, solo_manos=False, atras=0.0, solo_nucleo=False, mantener=MANTENER_CAMARA, libre=0.6):
        """Modo hibrido: mascara (0-255, OH x OW) de la imagen de UNA camara con solo manos, antebrazos y volante.
        centro: posicion de esa camara en el mundo (la imagen de la camara se proyecta en la capa desde ella).
        vel / t_img: velocidad de cada mano y momento de la imagen: la mano se adelanta a donde estara en esa imagen
        (la deteccion llega con 50-70 ms de retraso) y, si se mueve deprisa, el margen crece un poco.
        solo_nucleo: solo hace falta la mano sin margen (modo camara con recorte): devuelve (None, nucleo), menos trabajo."""
        manos = self.seleccionar(manos_det, V, radio, ang_img, ang_en, ahora, libre=libre, mantener=mantener)
        H = getattr(self, "cabeza", None)
        if H is not None:                                    # fuera "manos" imposibles (MediaPipe a veces ve una en la pantalla)
            for h in list(manos):
                d = manos[h][0] - H[:3, 3]
                if not (0.12 < np.linalg.norm(d) < 0.85) or d[1] > 0.10:
                    del manos[h]
        extra = {}
        if vel and t_img is not None:
            for h, P in list(manos.items()):
                det = manos_det.get(h)
                if det is None or det[1] is not P or h not in vel:
                    continue                                 # mano en el aro: ya gira con el volante, sin retraso
                dt = float(np.clip(t_img - det[0], 0.0, 0.15))
                v = vel[h]
                manos[h] = P + v * dt
                extra[h] = float(min(0.015, 0.35 * np.linalg.norm(v[0]) * dt))   # la prediccion no es perfecta: algo de holgura
        esc = 0.25                                          # se dibuja a un cuarto de resolucion (se suaviza de todas formas)
        w, h = int(OW * esc), int(OH * esc)
        m = np.zeros((h, w), np.uint8)
        mv = m if not solo_manos else np.zeros((h, w), np.uint8)   # el volante aparte si se piden las manos solas
        nuc = np.zeros((h, w), np.uint8) if con_nucleo else None    # solo la mano (sin margen): nunca se oculta
        proy = self._proyector(A, Wp, Hp, centro, w, h)

        def lineas(dst, Q, K, pares, r_extra, minimo=2):
            for a, b in pares:
                g = max(minimo, int(round((radio_punto(a) + r_extra) * K[a] + (radio_punto(b) + r_extra) * K[b])))
                cv2.line(dst, (int(Q[a, 0]), int(Q[a, 1])), (int(Q[b, 0]), int(Q[b, 1])), 255, g, cv2.LINE_AA, shift=2)

        if V is not None and con_volante:                   # el volante: disco del aro (con botones y radios) + margen
            C = V[:3, 3]; r = V[:3, 0]; u = V[:3, 1]
            angs = np.linspace(0, 2 * np.pi, 49)
            X = C[None, :] + (radio + 0.008) * (np.cos(angs)[:, None] * r[None, :] + np.sin(angs)[:, None] * u[None, :])
            uu, vv, _k, _p, ok = proy(X)
            if np.all(ok):
                cv2.fillPoly(mv, [np.round(np.stack([uu, vv], 1) * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
            if atras > 0.005:                                # y lo que hay detras del aro hasta el limite 'Se ve hasta' (la base,
                Xa = X - V[:3, 2][None, :] * atras           # la columna...): un cilindro del tamano del aro hacia atras
                ua, va, _k2, _p2, oka = proy(Xa)
                if np.all(oka) and np.all(ok):
                    Q = np.round(np.vstack([np.stack([uu, vv], 1), np.stack([ua, va], 1)]) * 4).astype(np.int32)
                    cv2.fillConvexPoly(mv, cv2.convexHull(Q), 255, cv2.LINE_AA, shift=2)
        for _h, P in manos.items():
            if corte is not None and float(np.mean((P[PALMA] - corte[0]) @ corte[1])) < 0:
                continue                                     # mano por detras del limite (detras del volante): no se ve
            fin = antebrazo(P)
            X = np.vstack([P[:21], (P[0] + (fin - P[0]) * 0.45)[None, :] if fin is not None else P[:1]])
            u, v, K, _p, ok = proy(X)                         # todos los puntos de la mano proyectados de una vez
            if not np.all(ok):
                continue
            Q = np.round(np.stack([u, v], 1) * 4).astype(np.int32)
            hull = cv2.convexHull(Q[PALMA])
            if not solo_nucleo:
                mg = 0.007 + extra.get(_h, 0.0)              # margen pequeno: con mas se veia un "halo" de fondo alrededor
                lineas(m, Q, K, CONEX, mg)
                cv2.fillConvexPoly(m, hull, 255, cv2.LINE_AA, shift=2)
                cv2.polylines(m, [Q[[0, 5, 9, 13, 17]]], True, 255, max(2, int(round(0.04 * K[9]))), cv2.LINE_AA, shift=2)
            if fin is not None and not solo_nucleo:         # muneca y el principio del antebrazo (corto: mas largo ensena fondo)
                cv2.line(m, tuple(int(x) for x in Q[0]), tuple(int(x) for x in Q[21]), 255,
                         max(2, int(round(0.030 * K[0] + 0.033 * K[21]))), cv2.LINE_AA, shift=2)
            if nuc is not None:
                lineas(nuc, Q, K, CONEX, -0.002, 1)
                cv2.fillConvexPoly(nuc, hull, 255, cv2.LINE_AA, shift=2)
                if fin is not None:                         # la muneca tambien es mano
                    cv2.line(nuc, tuple(int(x) for x in Q[0]), tuple(int(x) for x in Q[21]), 255,
                             max(1, int(round(0.024 * K[0] + 0.026 * K[21]))), cv2.LINE_AA, shift=2)
        if solo_nucleo and nuc is not None:
            if not nuc.any():                                # sin manos: nada que dibujar ni suavizar
                return None, np.zeros((OH, OW), np.uint8)
            return None, cv2.resize(cv2.GaussianBlur(nuc, (0, 0), 1.0), (OW, OH), interpolation=cv2.INTER_LINEAR)
        if solo_manos:                                       # manos solas (sin el volante): para el volante 3D mezclado
            self.solo_manos = cv2.resize(cv2.GaussianBlur(m, (0, 0), 1.0), (OW, OH), interpolation=cv2.INTER_LINEAR)
            m = cv2.max(m, mv)
        m = cv2.GaussianBlur(m, (0, 0), 1.0)                 # borde mas corto (con 1,5 el difuminado hacia un halo)
        m = cv2.resize(m, (OW, OH), interpolation=cv2.INTER_LINEAR)
        if nuc is None:
            return m
        return m, cv2.resize(cv2.GaussianBlur(nuc, (0, 0), 1.0), (OW, OH), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _proyector(A, Wp, Hp, E, OW, OH):
        Ai = np.linalg.inv(A)
        e = Ai[:3, :3] @ E + Ai[:3, 3]
        k = OW / Wp
        def proy(X):
            ty = X.dtype if X.dtype == np.float32 else np.float64      # muchos puntos (fondo): en float32, mas rapido
            R = Ai[:3, :3].T.astype(ty); T = Ai[:3, 3].astype(ty); ee = e.astype(ty)
            x = X @ R + T
            den = ee[2] - x[:, 2]
            ok = den > 0.02
            t = ee[2] / np.where(ok, den, 1.0)
            # solo x e y del punto en el plano (la z no hace falta)
            u = ((ee[0] + t * (x[:, 0] - ee[0])) / Wp + 0.5) * OW
            v = (0.5 - (ee[1] + t * (x[:, 1] - ee[1])) / Hp) * OH
            return u, v, t * k, None, ok & (t > 0)          # (el 4o valor, la distancia, no lo usaba nadie)
        return proy
