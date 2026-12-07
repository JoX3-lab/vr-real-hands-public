# -*- coding: utf-8 -*-
"""Volante 3D escaneado (opcional) para el modo "Camaras y volante".

Carga un modelo .glb (por ejemplo un escaneo hecho con Meshy, fotogrametria, etc.), encuentra solo el eje del
volante y su centro, y lo deja listo para dibujarlo con la tarjeta grafica (gl3d.py) en el sitio del volante real
calibrado, girando con el eje del volante. El programa NO trae ningun modelo: cada uno usa el suyo.
"""
import os, json, struct, glob, threading
import numpy as np
import cv2
from base import log


def cargar_glb(ruta):
    """Lector minimo de .glb (glTF binario): devuelve (V, N, UV, F, imagenes). Junta todas las mallas del archivo."""
    d = open(ruta, "rb").read()
    if d[:4] != b"glTF":
        raise ValueError("no es un archivo .glb")
    o = 12; trozos = []
    while o < len(d):
        cl, _ct = struct.unpack_from("<II", d, o); trozos.append(d[o + 8:o + 8 + cl]); o += 8 + cl
    J = json.loads(trozos[0]); B = trozos[1] if len(trozos) > 1 else b""

    def acc(i):
        a = J["accessors"][i]; bv = J["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        x = np.frombuffer(B, dt, count=a["count"] * n, offset=off)
        return x.reshape(a["count"], n) if n > 1 else x

    Vs, Ns, UVs, Fs = [], [], [], []; base = 0; mat = None
    for malla in J.get("meshes", []):
        for pr in malla.get("primitives", []):
            at = pr["attributes"]
            V = acc(at["POSITION"]).astype(np.float64)
            N = acc(at["NORMAL"]).astype(np.float64) if "NORMAL" in at else np.zeros_like(V)
            UV = acc(at["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in at else np.zeros((len(V), 2))
            F = acc(pr["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in pr else np.arange(len(V)).reshape(-1, 3)
            Vs.append(V); Ns.append(N); UVs.append(UV); Fs.append(F + base); base += len(V)
            if mat is None:
                mat = pr.get("material")
    imgs = []
    for im in J.get("images", []):
        if "bufferView" not in im:
            continue
        bv = J["bufferViews"][im["bufferView"]]; o0 = bv.get("byteOffset", 0)
        imgs.append(cv2.imdecode(np.frombuffer(B[o0:o0 + bv["byteLength"]], np.uint8), cv2.IMREAD_COLOR))
    # la textura de color base del material (si se puede saber); si no, la primera imagen
    tex = None
    try:
        m = J["materials"][mat]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        fuente = J["textures"][m]["source"]
        bv = J["bufferViews"][J["images"][fuente]["bufferView"]]; o0 = bv.get("byteOffset", 0)
        tex = cv2.imdecode(np.frombuffer(B[o0:o0 + bv["byteLength"]], np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        tex = imgs[0] if imgs else None
    if tex is None:
        tex = np.full((4, 4, 3), 90, np.uint8)
    return np.vstack(Vs), np.vstack(Ns), np.vstack(UVs), np.vstack(Fs), tex


def preparar(V0, N0):
    """Sistema del volante dentro del modelo: eje de giro (el lado plano del aro, por PCA), arriba = +Y del modelo,
    centro del aro en el origen. Devuelve (V local, N local, radio exterior en unidades del modelo)."""
    c = V0.mean(0); X = V0 - c
    _w, E = np.linalg.eigh(np.cov(X.T)); n = E[:, 0]                # direccion de menor extension = eje de giro
    arriba = np.array([0.0, 1.0, 0.0])
    if abs(n @ arriba) > 0.9:
        arriba = np.array([0.0, 0.0, 1.0])
    # hacia el piloto: por detras del aro sobresale el eje / anclaje rapido (cola larga), por delante casi nada
    L0 = X @ n
    if np.mean(L0 ** 3) > 0:
        n = -n
    up = arriba - n * (arriba @ n); up /= np.linalg.norm(up); rx = np.cross(up, n)
    Rm = np.stack([rx, up, n], 0)
    L = X @ Rm.T
    lo = np.percentile(L, 0.2, axis=0); hi = np.percentile(L, 99.8, axis=0)
    cx, cy = (lo[:2] + hi[:2]) / 2
    r = np.hypot(L[:, 0] - cx, L[:, 1] - cy); aro = r > 0.9 * np.percentile(r, 99.8)
    cz = float(np.median(L[aro, 2]))
    L -= [cx, cy, cz]
    rmax = float(max(hi[0] - lo[0], hi[1] - lo[1]) / 2)
    return L, N0 @ Rm.T, rmax


def buscar_modelo(carpetas):
    for c in carpetas:
        for ruta in sorted(glob.glob(os.path.join(c, "*.glb"))):
            return ruta
    return None


class Volante3D:
    """Carga el modelo en otro hilo (unos segundos) y lo sube a la grafica cuando este listo (en el hilo principal)."""
    def __init__(self, ruta):
        self.ruta = ruta; self.datos = None; self.error = None; self.subido = False
        threading.Thread(target=self._cargar, daemon=True).start()

    def _cargar(self):
        try:
            V, N, UV, F, tex = cargar_glb(self.ruta)
            Vl, Nl, rmax = preparar(V, N)
            self.datos = (Vl, Nl, UV, F, cv2.cvtColor(tex, cv2.COLOR_BGR2RGB), rmax)
            log("Volante 3D: '%s' cargado: %d vertices, %d triangulos, radio %.3f (unidades del modelo)."
                % (os.path.basename(self.ruta), len(V), len(F), rmax))
        except Exception as e:
            self.error = repr(e); log("Volante 3D: no se pudo cargar '%s': %r" % (self.ruta, e))

    def subir(self, gl):
        if self.subido or self.datos is None:
            return self.subido
        Vl, Nl, UV, F, tex, self.rmax = self.datos
        gl.subir_modelo("volante", Vl, Nl, UV, F, tex)
        self.subido = True; self.datos = (None, None, None, None, None, self.rmax)
        return True

    def unidades(self, cm, diam_cm, escala=1.0):
        """Centimetros reales -> unidades del modelo (con el tamano con el que se dibuja)."""
        s = (diam_cm / 200.0) / max(self.rmax, 1e-6) * escala
        return (cm / 100.0) / max(s, 1e-9)

    def matriz(self, V, ang, diam_cm, escala=1.0, giro_grados=0.0, voltear=False):
        """Del modelo al mundo: en el volante calibrado V (4x4), girado ang (rad) con el eje real."""
        from manos import rot_eje
        s = (diam_cm / 200.0) / max(self.rmax, 1e-6) * escala
        M = np.eye(4)
        R = V[:3, :3].copy()
        if voltear:                                         # modelo al reves (cara de atras hacia el piloto)
            R = R @ np.diag([-1.0, 1.0, -1.0])
        Rg = rot_eje(V[:3, 2], ang + np.radians(giro_grados))
        M[:3, :3] = Rg @ R * s
        M[:3, 3] = V[:3, 3]
        return M
