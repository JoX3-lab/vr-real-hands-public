# -*- coding: utf-8 -*-
# VR Real Hands (ligera) - base: registro (diagnostico.txt), lectura de las camaras de las gafas
# y la geometria de las dos camaras. Solo LEE las camaras: no toca iRacing, ni Rectus, ni la base del volante.
import sys, os, time, ctypes, traceback
import numpy as np
import cv2

# carpeta de los datos (ajustes, registro, calibracion): la del programa. Empaquetado como .exe, la carpeta del .exe
CONGELADO = bool(getattr(sys, "frozen", False))
AQUI = os.path.dirname(os.path.abspath(sys.executable if CONGELADO else __file__))
_RUTA_LOG = os.path.join(AQUI, "diagnostico.txt")
try:                                                     # el registro no crece sin fin: al pasar de 2 MB se guarda aparte
    if os.path.getsize(_RUTA_LOG) > 2_000_000:
        os.replace(_RUTA_LOG, os.path.join(AQUI, "diagnostico_anterior.txt"))
except OSError:
    pass
LOG = open(_RUTA_LOG, "a", encoding="utf-8")

def log(*a):
    s = time.strftime("[%H:%M:%S] ") + " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")
    LOG.flush()

APP_TIPO = "VRApplication_Other"   # el overlay lo cambia a VRApplication_Overlay
TIPO_IMAGEN = "Distorted"   # "Distorted" (la que mejor funciono) o "Undistorted" (peor en las pruebas)

class Camara:
    def __init__(self):
        import openvr
        self.vr = openvr
        openvr.init(getattr(openvr, APP_TIPO))
        self.cam = openvr.VRTrackedCamera()
        self.hmd = openvr.k_unTrackedDeviceIndex_Hmd
        log("Tiene camara:", self.cam.hasCamera(self.hmd))
        self.tipo = (openvr.VRTrackedCameraFrameType_Undistorted if TIPO_IMAGEN == "Undistorted"
                     else openvr.VRTrackedCameraFrameType_Distorted)
        log("Tipo de imagen:", TIPO_IMAGEN)
        r = self.cam.getCameraFrameSize(self.hmd, self.tipo)
        log("getCameraFrameSize ->", r)
        self.w, self.h, self.size = [int(x) for x in r[-3:]]
        log("Ancho, alto, bytes por frame:", self.w, self.h, self.size)
        self.handle = self.cam.acquireVideoStreamingService(self.hmd)
        log("Servicio de video abierto:", self.handle)
        self.buf = (ctypes.c_ubyte * self.size)()
        self.header = openvr.CameraVideoStreamFrameHeader_t()
        self.ultima_secuencia = -1
        self.variante = None
        self.calibracion()

    def calibracion(self):
        """Anota en el log la calibracion de AMBAS camaras (solo lectura)."""
        v = self.vr
        for nombre, tipo in (("Distorted", v.VRTrackedCameraFrameType_Distorted),
                             ("Undistorted", v.VRTrackedCameraFrameType_Undistorted)):
            for idx in (0, 1):
                try:
                    r = self.cam.getCameraIntrinsics(self.hmd, idx, tipo)
                    foc = [round(x, 2) for x in r[0].v]
                    cen = [round(x, 2) for x in r[1].v]
                    log("Intrinsecos camara %d (%s): focal=%s centro=%s" % (idx, nombre, foc, cen))
                except Exception as e:
                    log("Intrinsecos camara %d (%s) no disponibles: %r" % (idx, nombre, e))
        try:
            sysv = v.VRSystem()
            prop = getattr(v, "Prop_CameraToHeadTransforms_Matrix34_Array")
            tag = getattr(v, "k_unHmdMatrix34PropertyTag")
            buf = (v.HmdMatrix34_t * 2)()
            tam = ctypes.sizeof(buf)
            variantes = [lambda: buf, lambda: ctypes.byref(buf), lambda: ctypes.addressof(buf)]
            ok = False
            for i, f in enumerate(variantes):
                try:
                    n = sysv.getArrayTrackedDeviceProperty(self.hmd, prop, tag, f(), tam)
                    log("Camara->cabeza: bytes devueltos:", n, "(variante %d)" % i)
                    ok = True
                    break
                except Exception as e:
                    log("Camara->cabeza variante %d fallo: %r" % (i, e))
            if ok:
                for idx in range(2):
                    filas = [[round(buf[idx].m[r][c], 6) for c in range(4)] for r in range(3)]
                    log("Camara %d -> cabeza:" % idx)
                    for fila in filas:
                        log("   ", fila)
        except Exception as e:
            log("Camara->cabeza no disponible: %r" % (e,))

    def _llamar(self):
        c = self.cam
        variantes = [
            lambda: c.getVideoStreamFrameBuffer(self.handle, self.tipo, self.buf, self.size),
            lambda: c.getVideoStreamFrameBuffer(self.handle, self.tipo, ctypes.byref(self.buf), self.size),
            lambda: c.getVideoStreamFrameBuffer(self.handle, self.tipo, ctypes.addressof(self.buf), self.size),
        ]
        if self.variante is not None:
            self.header = variantes[self.variante]()
            return
        ultimo = None
        for i, f in enumerate(variantes):
            try:
                self.header = f()
                self.variante = i
                log("Llamada a getVideoStreamFrameBuffer: variante", i, "OK")
                log("Cabecera devuelta:", type(self.header), getattr(self.header, "nFrameSequence", "sin nFrameSequence"))
                return
            except Exception as e:
                ultimo = e
                log("Variante", i, "fallo:", repr(e))
        raise ultimo

    def leer(self):
        """Devuelve (imagen_gris, es_nueva) o (None, False)."""
        self._llamar()
        seq = getattr(self.header, "nFrameSequence", None)
        nueva = True if seq is None else (seq != self.ultima_secuencia)
        if seq is not None:
            self.ultima_secuencia = seq
        a = np.frombuffer(self.buf, dtype=np.uint8)
        n, w, h = self.size, self.w, self.h
        if n >= w * h * 4:
            img = cv2.cvtColor(a[:w*h*4].reshape(h, w, 4), cv2.COLOR_RGBA2GRAY)
        elif n >= w * h * 3:
            img = cv2.cvtColor(a[:w*h*3].reshape(h, w, 3), cv2.COLOR_RGB2GRAY)
        else:
            img = a[:w*h].reshape(h, w).copy()   # NV12 o gris: el primer plano es luminancia
        return img, nueva

    def cerrar(self):
        try:
            self.cam.releaseVideoStreamingService(self.handle)
            self.vr.shutdown()
        except Exception:
            pass

# --- Configuracion de la deteccion en directo (resultado del analisis de capturas) ---
MEJORAR = True        # contraste local: en las capturas mejoro la deteccion de la camara izquierda
DET_CONF = 0.2        # confianza minima para DETECTAR una mano (antes 0.5)
TRACK_CONF = 0.3      # confianza minima para SEGUIRLA (antes 0.5)
COMPLEJIDAD = 1       # modelo completo (antes 0 = ligero); mas preciso pero mas lento
PARALELO = True       # procesar cada camara en un hilo distinto

CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

def mejorar(g):
    """Estira el brillo de esta camara y aplica ecualizacion local."""
    lo, hi = np.percentile(g, (1, 99))
    if hi - lo < 8:
        hi = lo + 8
    e = np.clip((g.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return CLAHE.apply(e)


INTR = {0: (270.45, 270.42, 325.69, 236.91), 1: (269.56, 269.75, 317.40, 236.78)}
EXTR = {
    0: (np.array([[0.908378, -0.148752, 0.390796], [-0.003805, 0.931604, 0.363449], [-0.418132, -0.331636, 0.845683]]),
        np.array([-0.060344, -0.000281, -0.062383])),
    1: (np.array([[0.903904, 0.15598, -0.398281], [-0.002186, 0.93281, 0.360357], [0.427728, -0.324858, 0.843512]]),
        np.array([0.059931, -0.000259, -0.061775])),
}

def rayo(cam, u, v):
    R, t = EXTR[cam]; fx, fy, cx, cy = INTR[cam]
    d = R @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
    return t, d / np.linalg.norm(d)

def triangular(u0, v0, u1, v1):
    o0, d0 = rayo(0, u0, v0); o1, d1 = rayo(1, u1, v1)
    A = np.stack([d0, -d1], axis=1)
    s, _r, _k, _sv = np.linalg.lstsq(A, o1 - o0, rcond=None)
    p0 = o0 + s[0] * d0; p1 = o1 + s[1] * d1
    return (p0 + p1) / 2, float(np.linalg.norm(p0 - p1)), s


F_EQ = 293.0
CX, CY = 320.0, 240.0
WHEEL_CLICS = {   # clics del aro (izq, der) hechos con las gafas en la posicion de la captura del volante
    "izq": ((397, 238), (85, 264)), "sup": ((499, 158), (163, 159)),
    "der": ((577, 266), (263, 233)), "inf": ((469, 333), (191, 327)), "centro": ((484, 251), (175, 250)),
}
MOSTRAR_VOLANTE = True


def rayos_eq(uv, Rm):
    x = (uv[:, 0] - CX) / F_EQ; y = -(uv[:, 1] - CY) / F_EQ
    rho = np.hypot(x, y)
    s = np.where(rho > 1e-9, np.sin(rho) / np.maximum(rho, 1e-9), 1.0)
    d = np.stack([x * s, y * s, -np.cos(rho)], 1) @ Rm.T
    return d / np.linalg.norm(d, axis=1, keepdims=True)

def triangular_n(uvL, uvR):
    d0 = rayos_eq(uvL, EXTR[0][0]); d1 = rayos_eq(uvR, EXTR[1][0])
    o0 = EXTR[0][1]; o1 = EXTR[1][1]; w = o0 - o1
    b = np.sum(d0 * d1, 1); d = d0 @ w; e = d1 @ w
    den = 1 - b * b + 1e-12
    s0 = (b * e - d) / den; s1 = (e - b * d) / den
    p0 = o0 + s0[:, None] * d0; p1 = o1 + s1[:, None] * d1
    return (p0 + p1) / 2, np.linalg.norm(p0 - p1, axis=1), s0, s1

def evaluar_par(a, b):
    P, gap, s0, s1 = triangular_n(a, b)
    frac = float(np.mean((s0 > 0) & (s1 > 0)))
    gm = float(np.median(gap))
    hueso = float(np.linalg.norm(P[9] - P[0]))
    ok = frac >= 0.8 and gm < 0.02 and 0.05 <= hueso <= 0.13
    coste = gm + (1 - frac) * 0.1 + (0.0 if 0.06 <= hueso <= 0.12 else 0.03)
    return ok, coste, P

def emparejar(manosL, manosR):
    """Une manos de las dos camaras por GEOMETRIA (no por la etiqueta izquierda/derecha de MediaPipe)."""
    cand = []
    for i, a in enumerate(manosL):
        for j, b in enumerate(manosR):
            ok, c, P = evaluar_par(a, b)
            if ok: cand.append((c, i, j, P))
    cand.sort(key=lambda t: t[0])
    ui, uj, res = set(), set(), []
    for c, i, j, P in cand:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); res.append((i, j, P))
    return res

MANO_USUARIO = 0.082    # palma-nudillo (cm) medido con tu mano en estereo: 8.0-8.3 cm
R_CV2CAM = np.diag([1.0, -1.0, -1.0])   # OpenCV (x der, y abajo, z delante) <-> camara SteamVR (x der, y arriba, z atras)

def pnp_mano(pts2d, W, cam):
    """3D de la mano con UNA sola camara: forma 3D de MediaPipe (escalada a tu mano) + perspectiva (PnP)."""
    try:
        W = np.asarray(W, float).copy()
        W *= MANO_USUARIO / max(float(np.linalg.norm(W[9] - W[0])), 1e-6)
        x = (pts2d[:, 0] - CX) / F_EQ; y = -(pts2d[:, 1] - CY) / F_EQ
        rho = np.hypot(x, y)
        if rho.max() > 1.2: return None
        s_ = np.where(rho > 1e-9, np.sin(rho) / np.maximum(rho, 1e-9), 1.0)
        d = np.stack([x * s_, y * s_, -np.cos(rho)], 1)       # rayos en la camara SteamVR
        dc = d @ R_CV2CAM.T                                    # a convencion OpenCV
        imgp = (dc[:, :2] / dc[:, 2:3]).astype(np.float64)
        flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)
        ok, rv, tv = cv2.solvePnP(W.astype(np.float64), imgp, np.eye(3), None, flags=flag)
        if not ok: return None
        Rm, _ = cv2.Rodrigues(rv)
        Pcv = W @ Rm.T + tv.reshape(1, 3)
        proj = Pcv[:, :2] / Pcv[:, 2:3]
        if float(np.mean(np.linalg.norm(proj - imgp, axis=1))) * F_EQ > 20: return None
        Pc = Pcv @ R_CV2CAM.T
        if np.mean(Pc[:, 2] < 0) < 0.99: return None
        Rcam, tcam = EXTR[cam]
        P = Pc @ Rcam.T + tcam
        dist = float(np.linalg.norm(P[0] - tcam))
        return P if 0.10 < dist < 0.9 else None
    except Exception:
        return None

class OneEuro:
    def __init__(self, mc=1.0, beta=8.0, dc=1.0):
        self.mc, self.beta, self.dc = mc, beta, dc; self.reset()
    def reset(self):
        self.t = None
    @staticmethod
    def _alpha(dt, fc):
        tau = 1.0 / (2 * np.pi * fc); return 1.0 / (1.0 + tau / dt)
    def __call__(self, x, t):
        if self.t is None:
            self.t = t; self.xp = x.copy(); self.xh = x.copy(); self.dxh = np.zeros_like(x); return x.copy()
        dt = max(t - self.t, 1e-3)
        dx = (x - self.xp) / dt
        ad = self._alpha(dt, self.dc)
        self.dxh = ad * dx + (1 - ad) * self.dxh
        vel = float(np.linalg.norm(self.dxh, axis=1).mean())
        a = self._alpha(dt, self.mc + self.beta * vel)
        self.xh = a * x + (1 - a) * self.xh
        self.xp = x.copy(); self.t = t
        return self.xh.copy()

class Seguidor:
    """Asigna las manos 3D a dos huecos (0 = lado izquierdo de la cabeza, 1 = derecho) y las suaviza."""
    def __init__(self):
        self.filtros = [OneEuro(), OneEuro()]; self.ult_pos = [None, None]; self.ult_t = [-9.0, -9.0]
        self.suavizar = True
    def actualizar(self, res, ahora):
        """res: lista (i, j, P). Devuelve dict hueco -> (P_crudo, P_filtrado)."""
        res = res[:2]; out = {}
        if len(res) == 2:
            a = sorted(res, key=lambda r: r[2][0][0]); asign = [(0, a[0]), (1, a[1])]
        elif len(res) == 1:
            P = res[0][2]
            cands = [h for h in (0, 1) if self.ult_pos[h] is not None and ahora - self.ult_t[h] < 0.5]
            h = None
            if cands:
                hh = min(cands, key=lambda k: np.linalg.norm(self.ult_pos[k] - P[0]))
                if np.linalg.norm(self.ult_pos[hh] - P[0]) < 0.25: h = hh
            if h is None: h = 0 if P[0][0] < 0 else 1
            asign = [(h, res[0])]
        else:
            asign = []
        for h, r in asign:
            P = r[2]
            if ahora - self.ult_t[h] > 0.3: self.filtros[h].reset()
            Pf = self.filtros[h](P, ahora) if self.suavizar else P
            self.ult_pos[h] = Pf[0].copy(); self.ult_t[h] = ahora
            out[h] = (P, Pf, r[0], r[1])
        return out

