# VR Real Hands - Fase 2: imagen de las camaras recortada, dentro del visor (overlay de SteamVR).
# Lee las camaras del visor (como en la prueba anterior), las reproyecta con el modelo validado
# y las muestra como una capa estereo (cada ojo ve su camara) con recorte ajustable.
# No toca iRacing ni Rectus ni la base MOZA. Rectus NO debe estar en marcha a la vez (usa las mismas camaras).
#
# Uso:   venv\Scripts\python overlay_camaras.py            (con SteamVR abierto)
#        python overlay_camaras.py simular imagen.png       (sin visor: genera PNG de prueba)
import sys, os, re, time, json, ctypes, traceback, threading
import numpy as np
import cv2

import base as prueba
from base import log, EXTR, F_EQ, CX, CY
from idioma import tr

class CamaraSuave(prueba.Camara):
    """Lectura de las camaras SIN avalancha de copias.
    Antes se pedia la imagen entera (2,4 MB) unas 200 veces por segundo para ver si habia una nueva; las camaras
    solo dan 30 por segundo. Ahora: 1) no se pregunta antes de ~25 ms desde la ultima imagen nueva; 2) se pregunta
    solo por la cabecera (sin copiar la imagen); 3) la imagen se copia una vez por cada imagen nueva."""
    ESPERA_MIN = 0.025       # s desde la ultima imagen nueva antes de volver a preguntar (camara a 30 img/s = 33 ms)
    ENTRE_CONSULTAS = 0.004  # s minimos entre consultas de cabecera
    def __init__(self):
        super().__init__()
        self.t_nueva = 0.0; self.t_consulta = 0.0; self.solo_cabecera = True
        self.n_consultas = 0; self.n_copias = 0; self.t_info = time.time()

    def _cabecera(self):
        """Secuencia de la ultima imagen disponible sin copiar la imagen, o None si no se puede."""
        if not self.solo_cabecera:
            return None
        try:
            import openvr
            h = openvr.CameraVideoStreamFrameHeader_t()
            err = self.cam.function_table.getVideoStreamFrameBuffer(self.handle, self.tipo, None, 0,
                                                                   ctypes.byref(h), ctypes.sizeof(h))
            return h.nFrameSequence if err == 0 else None
        except Exception as e:
            self.solo_cabecera = False
            log("Camara: no se puede pedir solo la cabecera (%r); se copia la imagen pero con menos frecuencia." % (e,))
            return None

    def leer(self):
        ahora = time.time()
        if ahora - self.t_nueva < self.ESPERA_MIN or ahora - self.t_consulta < self.ENTRE_CONSULTAS:
            return None, False
        self.t_consulta = ahora; self.n_consultas += 1
        if self.variante is not None:                       # la primera llamada completa ya se hizo
            seq = self._cabecera()
            if seq is not None and seq == self.ultima_secuencia:
                return None, False
            if seq is None and not self.solo_cabecera and ahora - self.t_nueva < 0.030:
                return None, False
        img, nueva = super().leer()
        self.n_copias += 1
        if nueva:
            self.t_nueva = ahora
        if ahora - self.t_info > 60:
            log("Camara: %d consultas y %d copias de imagen en el ultimo minuto (antes eran ~12000 copias)." % (self.n_consultas, self.n_copias))
            self.n_consultas = 0; self.n_copias = 0; self.t_info = ahora
        return (img, True) if nueva else (None, False)

AQUI = prueba.AQUI           # carpeta del programa (empaquetado: la del .exe)
FICHERO_AJUSTES = os.path.join(AQUI, "ajustes.json")
AJUSTES_ANTIGUOS = os.path.join(os.path.dirname(AQUI), "overlay_ajustes.json")   # los de la version de pruebas, si los hay

OW, OH = 640, 480            # resolucion por ojo
LUT_BRILLO = [None] + [np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8) for g in (0.7, 0.5, 0.35)]
HFOV_REF = 110.0             # campo de vision horizontal (grados) que cubre la capa a escala 1
PITCH_REF = 15.0             # la ventana de la capa esta centrada 15 grados por debajo de la mirada (donde estan manos y volante)
UMBRAL_GRANO = 12.0          # diferencias menores que esto (por unidad de brillo) se consideran grano y no se realzan
OBJETIVO_MEDIA = 105.0       # brillo medio objetivo para el brillo automatico

DEFECTO = dict(
    ox=0.0, oy=0.0,          # desplazamiento de la capa (metros, + = derecha / arriba)
    escala=1.0,              # tamano de la capa (1 = tamano real)
    dist=0.50,               # distancia del plano de reproyeccion (metros): ajustala a donde estan tus manos/volante
    crop_cx=0.50, crop_cy=0.72, crop_w=0.80, crop_h=0.50,   # recorte: centro y tamano (fraccion de la imagen)
    suave=0.20,              # suavizado del borde del recorte
    forma="elipse",          # "elipse", "rectangulo" o "dibujada" (zonas dibujadas a mano)
    capa_bajada=0.0,         # baja la ventana de la capa (fraccion del alto) para ver mas abajo (piernas)
    poligonos=[],            # zonas dibujadas a mano: lista de listas de puntos (x, y) en fraccion de la imagen
    opac=1.0,                # opacidad
    gain=1.0, auto=True,     # brillo manual y brillo automatico por camara
    clahe=False,             # contraste local
    aspecto=1.0,             # correccion de proporcion de la capa (por si sale aplastada)
    intercambiar=False,      # intercambia la imagen de ojo izquierdo y derecho
    mono=0,                  # 0 = estereo (cada ojo su camara), 1 = solo camara izquierda en ambos ojos, 2 = solo la derecha
    visible=True,
    modo="normal",           # "normal" (camara con recorte manual) o "manos" (camaras y volante: solo manos, antebrazos y volante)
    fps_envio=30,            # imagenes por segundo que se envian a SteamVR (en el modo por archivo se limita a 15)
    voltear=True,            # voltear la imagen en vertical antes de subirla a la grafica (si sale boca abajo, desmarcar)
    solo_recorte=True,       # enviar a SteamVR solo la zona recortada (mucho menos trabajo)
    boton_fijar=None,        # tecla o boton de mando (volante) que fija la capa: {"tipo":"tecla","vk":N} o {"tipo":"mando","id":N,"boton":N}
    brillo_obj=80.0,         # brillo medio al que lleva el brillo automatico (antes 105: quedaba demasiado claro frente a la cabina)
    retraso=60.0,            # retraso de las camaras (ms): la imagen se coloca con la posicion de la cabeza de hace este tiempo
    retraso_auto=True,       # medir el retraso automaticamente (si la camara da su posicion)
    nitidez=0.8,             # realce de detalles (0 = sin realce). Solo realza bordes claros, no el grano
    ruido=0.6,               # limpieza de grano en lo que esta quieto (0 = nada, 0.85 = maximo). Lo que se mueve no se toca
    vol3d=None,              # modo camaras y volante: volante en el sistema de "fijar" (matriz 4x4 en lista). Se crea con "Calibrar volante 3D"
    vol3d_abs=None,          # el mismo volante en el mundo de SteamVR (no depende de la cabeza al arrancar)
    deteccion="normal",      # deteccion de manos: "normal" (~12/s) o "ligera" (~6/s, para PCs justos)
    capturas_diag=False,     # guardar unas pocas capturas (camara + posiciones) en capturas_diagnostico\ para analizar fallos
    vol_diam=28.0,           # diametro del aro (cm)
    vol_grados=900.0,        # giro de tope a tope del volante real (grados)
    vol_invertir=False,      # invertir el sentido de giro del volante 3D
    vol_centro=0.0,          # valor del eje con el volante recto (se toma al calibrar)
    vol_incl=10.0,           # grados que se pone mas vertical el volante virtual (respecto a mirar a la cabeza)
    vol_adelante=0.0,        # ajuste fino del volante virtual (cm): + = mas lejos del piloto
    vol_altura=0.0,          # ajuste fino del volante virtual (cm): + = mas arriba
    resolucion=1.5,          # resolucion de la capa: 1.0 (640x480 por ojo), 1.5 o 2.0. Se aplica al reiniciar el programa
    vol_modelo=False,        # modo camaras y volante: dibujar un volante 3D escaneado (.glb) en lugar de la imagen del volante
    vol_modelo_ruta="",      # archivo .glb del volante ("" = el primero que haya en la carpeta del programa o en la de arriba)
    vol_modelo_escala=1.0,   # ajuste fino del tamano del modelo (1 = el diametro del aro de arriba)
    vol_modelo_brillo=2.0,   # brillo del modelo
    vol_modelo_giro=0.0,     # grados para poner derecho el modelo si sale girado
    vol_modelo_voltear=False,  # si el modelo sale del reves (se ve la parte de atras)
    suavizar_dibujo=True,    # el recorte dibujado a mano se convierte en una curva suave
    limitar_zona=True,       # modo camaras y volante: nunca se ve nada fuera de la zona del recorte
    tono_piel=0.5,           # tinte de piel en lo claro (0 = blanco y negro, 1 = mucho tono)
    blancos=0.80,            # brillo maximo de lo blanco (0,6-1): menos = no deslumbra; lo oscuro no cambia
    ocultar_fondo=False,     # camaras y volante: ocultar lo que este mas de 10 cm por detras del volante (dos camaras)
    fondo_cm=10.0,           # cuanto por detras del volante se sigue viendo
    vol_modelo_corte=2.0,    # volante 3D: no dibujar lo que este mas de estos cm por detras del aro (base, anclaje). 20 = no recortar
    vol_modelo_mezcla=1.0,   # volante 3D: 0 = imagen de la camara, 1 = modelo; en medio = luz de la camara con el detalle del modelo
    vol_bloq_incl=False,     # calibrar no cambia la inclinacion del volante (solo su posicion)
    vol_diam_real=0.0,       # cm, por fuera del aro (con una cinta metrica). 0 = el que mida la calibracion
    gafas_abajo=0.045,       # m: centro de las gafas -> muesca de la nariz (se corrige solo con el diametro real)
    idioma="auto",           # idioma de la app: "auto" (el de Windows), "es" o "en"
    ver_regla=False,         # prueba de escala: cuadricula de 10 cm sobre el aro (se apaga sola al arrancar)
    aro_desde=0.0,           # metodo "aro": ocultar por fuera del aro desde esta altura sobre su centro (cm)
    aro_radios=4.0,
    aro_margen_dentro=0.5,   # metodo "aro": separacion del hueco de dentro respecto al borde interior del aro (cm; negativo = mas pegado)
    aro_margen=0.3,          # metodo "aro": donde empieza lo oculto respecto al borde del aro (cm; negativo = mas pegado)          # metodo "aro": el hueco de dentro se oculta por encima de esta altura sobre el centro (cm), gira con el volante
    fundido=True,            # fundido suave entre imagenes de la camara (60 envios por segundo en vez de 30)
    rellenar=True,           # lo que una camara no ve (borde de su campo de vision) se completa con la otra
    gpu=True,                # procesar la imagen con la tarjeta grafica (menos procesador); si falla, vuelve solo al procesador
    anclado=True,            # imagen FIJA en el cockpit (como Room View) en vez de pegada a las gafas
    patron=False,            # patron de prueba (circulo y cuadrado) para ajustar la proporcion; no se guarda
)

# ---------------------------------------------------------------- ajustes
def cargar_ajustes():
    aj = dict(DEFECTO)
    try:
        ruta = FICHERO_AJUSTES if os.path.exists(FICHERO_AJUSTES) else AJUSTES_ANTIGUOS
        with open(ruta, "r", encoding="utf-8") as f:
            aj.update({k: v for k, v in json.load(f).items() if k in DEFECTO})
        aj["patron"] = False
    except Exception:
        pass
    if aj.get("modo") not in ("normal", "manos"):
        aj["modo"] = "normal"
    global _BAJADA
    _BAJADA = float(np.clip(aj.get("capa_bajada", 0.0), 0.0, 0.45))
    return aj

def guardar_ajustes(aj):
    try:
        with open(FICHERO_AJUSTES, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in aj.items() if k != "patron"}, f, indent=1)
        return True
    except Exception as e:
        log("No se pudieron guardar los ajustes:", repr(e))
        return False

# ---------------------------------------------------------------- reproyeccion
_BAJADA = 0.0                # ajuste "capa_bajada": se lee al cargar los ajustes

def centro_y(D):
    """Altura del centro de la capa. "capa_bajada" (fraccion del alto) baja la ventana entera para ver mas abajo
    (piernas): se aprovecha la parte de arriba que el recorte dibujado deja vacia. Solo cuesta lo que se dibuje de mas."""
    return -D * np.tan(np.radians(PITCH_REF)) - _BAJADA * 2 * D * np.tan(np.radians(HFOV_REF / 2)) * OH / OW

def construir_mapas(D):
    """Para cada ojo: de cada pixel de la capa (plano a distancia D delante de la cabeza) a la camara correspondiente.
    Se asume que lo que se ve en ese pixel esta justo en el plano (exacto para lo que este a distancia D)."""
    wref = 2 * D * np.tan(np.radians(HFOV_REF / 2)); href = wref * OH / OW
    X = ((np.arange(OW) + 0.5) / OW - 0.5) * wref
    Y = (0.5 - (np.arange(OH) + 0.5) / OH) * href + centro_y(D)
    XX, YY = np.meshgrid(X, Y)
    P = np.stack([XX, YY, np.full_like(XX, -D)], -1).reshape(-1, 3)
    res = []
    for ci in (0, 1):
        R, t = EXTR[ci]
        d = (P - t) @ R                         # rayo expresado en el sistema de la camara
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        rxy = np.hypot(dx, dy)
        theta = np.arctan2(rxy, -dz)
        k = np.where(rxy > 1e-9, F_EQ * theta / np.maximum(rxy, 1e-9), F_EQ)
        mx = (CX + dx * k).reshape(OH, OW).astype(np.float32)
        my = (CY - dy * k).reshape(OH, OW).astype(np.float32)
        valido = (mx >= 0) & (mx <= 639) & (my >= 0) & (my <= 479) & (theta.reshape(OH, OW) < 1.4)
        res.append((mx, my, valido))
    return res

_HILOS_MAPAS = None

def mapas_desde_M(M, W, paso=None, caja=None):
    """Como construir_mapas, pero para un plano FIJO en el mundo. M (4x4) lleva puntos del plano (origen en su centro,
    x derecha, y arriba, ancho W metros) al sistema de la cabeza EN EL MOMENTO de la imagen. Se calcula en una rejilla
    reducida y se amplia (los mapas son suaves), asi cuesta muy poco por imagen."""
    if paso is None:
        paso = max(1, OW // 160)                    # rejilla de 160x120 puntos sea cual sea la resolucion
    href = W * OH / OW
    if caja is None:
        cx0, cy0, cw, ch = 0, 0, OW, OH
    else:                                           # solo la zona del recorte (multiplo de "paso"): mucho menos trabajo
        cx0, cx1, cy0, cy1 = caja; cw, ch = cx1 - cx0, cy1 - cy0
    ow, oh = cw // paso, ch // paso
    X = ((cx0 + (np.arange(ow) + 0.5) * paso) / OW - 0.5) * W
    Y = (0.5 - (cy0 + (np.arange(oh) + 0.5) * paso) / OH) * href
    XX, YY = np.meshgrid(X, Y)
    P = np.stack([XX, YY, np.zeros_like(XX)], -1).reshape(-1, 3)
    Ph = P @ M[:3, :3].T + M[:3, 3]
    global _HILOS_MAPAS
    if _HILOS_MAPAS is None:
        from concurrent.futures import ThreadPoolExecutor
        _HILOS_MAPAS = ThreadPoolExecutor(max_workers=2)
    return [f.result() for f in [_HILOS_MAPAS.submit(_mapa_camara, ci, Ph, ow, oh, cw, ch) for ci in (0, 1)]]

def mapa_capa_baja(M, W, ci, w, h):
    """Mapas (mx, my) de la capa ENTERA a baja resolucion (w x h) hacia la camara ci (pixeles 640x480)."""
    href = W * OH / OW
    X = ((np.arange(w) + 0.5) / w - 0.5) * W
    Y = (0.5 - (np.arange(h) + 0.5) / h) * href
    XX, YY = np.meshgrid(X, Y)
    P = np.stack([XX, YY, np.zeros_like(XX)], -1).reshape(-1, 3)
    Ph = P @ M[:3, :3].T + M[:3, 3]
    R, t = EXTR[ci]
    d = (Ph - t) @ R
    rxy = np.hypot(d[:, 0], d[:, 1]); theta = np.arctan2(rxy, -d[:, 2])
    k = np.where(rxy > 1e-9, F_EQ * theta / np.maximum(rxy, 1e-9), F_EQ)
    mx = (CX + d[:, 0] * k).reshape(h, w).astype(np.float32); my = (CY - d[:, 1] * k).reshape(h, w).astype(np.float32)
    detras = (d[:, 2] >= 0).reshape(h, w)
    mx[detras] = -100; my[detras] = -100
    return mx, my

def _mapa_camara(ci, Ph, ow, oh, cw, ch):
    """Mapas de UNA camara (las dos se hacen a la vez en dos hilos)."""
    if True:
        R, t = EXTR[ci]
        d = (Ph - t) @ R
        dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
        rxy = np.hypot(dx, dy)
        theta = np.arctan2(rxy, -dz)
        k = np.where(rxy > 1e-9, F_EQ * theta / np.maximum(rxy, 1e-9), F_EQ)
        mx = (CX + dx * k).reshape(oh, ow).astype(np.float32)
        my = (CY - dy * k).reshape(oh, ow).astype(np.float32)
        va = ((mx >= 0) & (mx <= 639) & (my >= 0) & (my <= 479) & (theta.reshape(oh, ow) < 1.4)).astype(np.float32)
        va = va * (dz.reshape(oh, ow) < 0)          # solo lo que esta delante de la camara
        return (cv2.resize(mx, (cw, ch), interpolation=cv2.INTER_LINEAR),
                cv2.resize(my, (cw, ch), interpolation=cv2.INTER_LINEAR),
                cv2.resize(va.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR) > 0.5)

def caja_de_mascara(m8):
    """Rectangulo (x0, x1, y0, y1) que contiene la parte visible del recorte, alineado a la rejilla de los mapas.
    None si el recorte ocupa casi todo (no compensa)."""
    paso = max(1, OW // 160)
    filas = np.where(m8.max(axis=1) > 0)[0]; cols = np.where(m8.max(axis=0) > 0)[0]
    if len(filas) == 0 or len(cols) == 0:
        return None
    x0 = max(0, (int(cols[0]) - 2) // paso * paso); x1 = min(OW, -(-(int(cols[-1]) + 3) // paso) * paso)
    y0 = max(0, (int(filas[0]) - 2) // paso * paso); y1 = min(OH, -(-(int(filas[-1]) + 3) // paso) * paso)
    if (x1 - x0) * (y1 - y0) > 0.9 * OW * OH:
        return None
    return (x0, x1, y0, y1)

def curva_tonos(gan, blancos=0.80):
    """Tabla de brillo: aclara las sombras (se ve el detalle en lo oscuro) y comprime los blancos de forma suave
    hasta 'blancos' (0,6-1,0): lo muy claro ya no deslumbra, pero sigue habiendo diferencias dentro de lo claro."""
    x = np.arange(256) / 255.0 * gan
    y = np.clip(x, 0, 4.0) ** 0.75                            # sombras mas visibles
    techo = float(np.clip(blancos, 0.5, 1.0)); rodilla = techo * 0.80
    alto = y > rodilla
    y = np.where(alto, rodilla + (techo - rodilla) * (1 - np.exp(-(y - rodilla) / (techo - rodilla))), y)
    return np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)

def _rampa(v01, R):
    """0-255 que sube de 0 en el borde de la zona valida (v01 = 0/1) a 255 a R px hacia dentro.
    La distancia se calcula a un cuarto de resolucion: casi no cuesta nada."""
    h, w = v01.shape
    p = cv2.resize(v01, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_NEAREST)
    if cv2.countNonZero(p) == p.size:                         # todo valido: sin borde que difuminar
        return v01 * 255
    d8 = cv2.convertScaleAbs(cv2.distanceTransform(p, cv2.DIST_L2, 3), alpha=4.0 * 255.0 / R)   # satura en 255 solo
    return cv2.multiply(cv2.resize(d8, (w, h), interpolation=cv2.INTER_LINEAR), v01)

def ajustar_aro(P, n_fijo=None):
    """Aro (circulo en 3D) que mejor encaja con muchos puntos P (N x 3), descartando los que se salen. n_fijo: normal
    del plano ya conocida (inclinacion bloqueada). Devuelve (centro, normal, radio, error medio m, arco cubierto en grados,
    validos) o None."""
    P = np.asarray(P, float)
    dentro = np.ones(len(P), bool)
    for _ in range(4):
        Q = P[dentro]
        if len(Q) < 30:
            return None
        c0 = Q.mean(0)
        n = np.linalg.svd(Q - c0)[2][2] if n_fijo is None else np.asarray(n_fijo, float) / np.linalg.norm(n_fijo)
        e1 = np.cross(n, [0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        x = (Q - c0) @ e1; y = (Q - c0) @ e2
        M = np.stack([2 * x, 2 * y, np.ones_like(x)], 1)
        a, b, c = np.linalg.lstsq(M, x * x + y * y, rcond=None)[0]
        R = float(np.sqrt(max(1e-9, c + a * a + b * b)))
        h = float((Q - c0) @ n @ np.ones(len(Q))) / len(Q) if n_fijo is not None else 0.0
        C = c0 + a * e1 + b * e2 + h * n
        d = P - C
        dn = d @ n
        rad = np.linalg.norm(d - np.outer(dn, n), axis=1)
        res = np.hypot(rad - R, dn)
        lim = max(0.004, 3.0 * float(np.median(res[dentro])))
        nuevo = res < lim
        if (nuevo == dentro).all():
            break
        dentro = nuevo
    q = P[dentro] - C
    th = np.sort(np.degrees(np.arctan2(q @ e2, q @ e1)))
    huecos = np.diff(np.concatenate([th, [th[0] + 360.0]]))
    arco = 360.0 - float(huecos.max())
    err = float(np.sqrt(np.mean(res[dentro] ** 2)))
    return C, n, R, err, arco, dentro

def buscar_aro_foto(g, cx, cy, R, paso_px=13):
    """Busca el aro en la foto de frente del volante (g, gris): el borde EXTERIOR (de oscuro a claro hacia fuera) en la
    mitad de arriba, alrededor del centro y radio que da la calibracion (cx, cy, R en pixeles de g). Prueba centros cerca
    y se queda con el de borde mas marcado. Devuelve (cx, cy, radio exterior, fuerza del borde) o None."""
    h, w = g.shape
    rmax = int(min(R * 1.35, 0.9 * max(h, w)))
    gs = cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)
    def perfil(x, y):
        P = cv2.warpPolar(gs, (rmax, 360), (float(x), float(y)), rmax, cv2.WARP_POLAR_LINEAR)   # filas = grados
        P = P[195:345]                                            # mitad de arriba (sin las manos ni el centro de abajo)
        d = P[:, 6:] - P[:, :-6]                                  # de oscuro (dentro) a claro (fuera)
        pr = np.median(d, 0)
        r0, r1 = int(R * 0.8) - 3, min(len(pr), int(R * 1.2) - 3)
        if r1 <= r0:
            return -1e9, 0
        k = int(np.argmax(pr[r0:r1])) + r0
        return float(pr[k]), k + 3
    mejor = (-1e9, 0, cx, cy)
    for paso, rango, base in ((3, paso_px, (cx, cy)), (1, 3, None)):
        bx, by = base if base else (mejor[2], mejor[3])
        for dy in range(-rango, rango + 1, paso):
            for dx in range(-rango, rango + 1, paso):
                f, r = perfil(bx + dx, by + dy)
                if f > mejor[0]:
                    mejor = (f, r, bx + dx, by + dy)
    if mejor[0] < 4.0:                                            # sin un borde claro: no se fia
        return None
    return mejor[2], mejor[3], float(mejor[1]), mejor[0]

def suavizar_zona(z, vueltas=4):
    """Contorno dibujado a mano -> curva suave y natural (Chaikin: en cada vuelta se recortan las esquinas)."""
    P = np.asarray(z, np.float64)
    for _ in range(vueltas):
        Q = np.roll(P, -1, axis=0)
        P = np.stack([0.75 * P + 0.25 * Q, 0.25 * P + 0.75 * Q], 1).reshape(-1, 2)
    return P

def construir_mascara(aj):
    U = (np.arange(OW) + 0.5) / OW; V = (np.arange(OH) + 0.5) / OH
    UU, VV = np.meshgrid(U, V)
    w = max(aj["crop_w"], 0.02); h = max(aj["crop_h"], 0.02)
    cx, cy = aj["crop_cx"], aj["crop_cy"]
    s = max(aj["suave"], 0.01)
    if aj["forma"] == "dibujada" and aj.get("poligonos"):
        m = np.zeros((OH, OW), np.uint8)
        for z in aj["poligonos"]:
            if len(z) >= 3:
                orig = np.zeros((OH, OW), np.uint8)
                cv2.fillPoly(orig, [np.round(np.asarray(z, np.float64) * [OW * 4, OH * 4]).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
                if aj.get("suavizar_dibujo", True):         # curva suave, pero sin salirse nunca de lo dibujado
                    sv = np.zeros((OH, OW), np.uint8)
                    cv2.fillPoly(sv, [np.round(suavizar_zona(z) * [OW * 4, OH * 4]).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
                    orig = cv2.min(orig, sv)
                m = cv2.max(m, orig)
        # el difuminado va solo HACIA DENTRO: fuera de la zona dibujada no se ve nunca nada
        ancho = max(1.0, float(aj["suave"]) * 30.0 * OW / 640.0)
        d = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
        r = np.clip(d / ancho, 0.0, 1.0)
        return (r * r * (3.0 - 2.0 * r)).astype(np.float32)        # transicion suave (sin escalon al principio ni al final)
    if aj["forma"] == "elipse":
        d = np.sqrt(((UU - cx) / (w / 2)) ** 2 + ((VV - cy) / (h / 2)) ** 2)
        m = np.clip((1 - d) / s, 0, 1)
    else:
        dist = np.minimum.reduce([UU - (cx - w / 2), (cx + w / 2) - UU, VV - (cy - h / 2), (cy + h / 2) - VV])
        m = np.clip(dist / (s * min(w, h) / 2), 0, 1)
    return m.astype(np.float32)

REGION_COMPLETA = (0, OW, 0, OH)
RESOLUCIONES = (1.0, 1.5, 2.0)

def aplicar_resolucion(f):
    """Cambia la resolucion de la capa (por ojo). Solo al arrancar: 1.0 = 640x480, 1.5 = 960x720, 2.0 = 1280x960."""
    global OW, OH, REGION_COMPLETA
    f = f if f in RESOLUCIONES else 1.0
    OW, OH = int(round(640 * f)), int(round(480 * f))
    REGION_COMPLETA = (0, OW, 0, OH)
    return f

def region_envio(aj):
    """Zona (x0, x1, y0, y1) de la imagen que hay que enviar. Horizontal: ajustada al recorte.
    Vertical: simetrica respecto al centro (asi la capa no necesita desplazamiento vertical)."""
    if not aj.get("solo_recorte", True) or aj["forma"] == "dibujada":
        return REGION_COMPLETA
    x0 = int(np.floor((aj["crop_cx"] - aj["crop_w"] / 2) * OW)) - 3
    x1 = int(np.ceil((aj["crop_cx"] + aj["crop_w"] / 2) * OW)) + 3
    x0 = max(0, x0); x1 = min(OW, x1)
    if x1 - x0 < 32:
        c = (x0 + x1) // 2; x0 = max(0, c - 16); x1 = min(OW, c + 16)
    mitad = max(abs(aj["crop_cy"] - aj["crop_h"] / 2 - 0.5), abs(aj["crop_cy"] + aj["crop_h"] / 2 - 0.5))
    y0 = max(0, int(np.floor((0.5 - mitad) * OH)) - 3)
    if OH - 2 * y0 < 32:
        y0 = (OH - 32) // 2
    return (x0, x1, y0, OH - y0)

class Render:
    def __init__(self):
        self.D = None; self.mapas = None
        self.clave_mascara = None; self.alfa = None; self.ref = None
        self.media = [OBJETIVO_MEDIA, OBJETIVO_MEDIA]
        self.previo = {}                                     # ultima imagen limpia de cada camara (limpieza de grano)
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def preparar(self, aj, region, M=None, mascara=None):
        if M is not None:                                   # plano fijo en el mundo: los mapas se recalculan en cada imagen
            clave = (aj["crop_cx"], aj["crop_cy"], aj["crop_w"], aj["crop_h"], aj["suave"], aj["forma"],
                     repr(aj["poligonos"]) if aj["forma"] == "dibujada" else None, aj["modo"] == "manos",
                     aj.get("limitar_zona", True), aj.get("suavizar_dibujo", True))
            if clave != getattr(self, "clave_m", None) or getattr(self, "m_dim", None) != (OW, OH):
                self.clave_m = clave; self.m_dim = (OW, OH)
                if aj["modo"] == "manos" and not aj.get("limitar_zona", True):   # sin limite: manos y volante en toda la imagen
                    self.m_u8 = np.full((OH, OW), 255, np.uint8)
                else:
                    self.m_u8 = np.ascontiguousarray(np.clip(construir_mascara(aj) * 255.0 + 0.5, 0, 255).astype(np.uint8))
                self.caja_m = caja_de_mascara(self.m_u8)
            # mientras se dibuja el recorte hace falta la imagen entera; si no, solo la zona del recorte
            if getattr(self, "completa", False):
                caja = None
            elif mascara is not None:
                # solo se trabaja en el recuadro donde algo se va a ver (manos, volante, recorte): a resolucion alta
                # esto ahorra la mayor parte del trabajo
                paso = max(1, OW // 160)
                junta = cv2.max(mascara[0], mascara[1])[::paso, ::paso]
                junta = cv2.bitwise_and(junta, np.ascontiguousarray(self.m_u8[::paso, ::paso]))
                ys, xs = np.nonzero(junta > 8)
                if len(xs) == 0:
                    caja = (0, paso * 8, 0, paso * 8)              # nada que ensenar: recuadro minimo
                else:
                    x0 = max(0, (int(xs.min()) - 2) * paso); x1 = min(OW, (int(xs.max()) + 3) * paso)
                    y0 = max(0, (int(ys.min()) - 2) * paso); y1 = min(OH, (int(ys.max()) + 3) * paso)
                    caja = (x0, x1, y0, y1)
                    if (x1 - x0) * (y1 - y0) > 0.9 * OW * OH:
                        caja = None
            else:
                caja = self.caja_m
            self.caja = caja
            self.mapas = mapas_desde_M(M, ancho_capa(aj["dist"]) * aj["escala"], caja=caja); self.D = None
            m8 = self.m_u8 if caja is None else np.ascontiguousarray(self.m_u8[caja[2]:caja[3], caja[0]:caja[1]])
            self.alfa = []; self.mapas_r = []; self.valido = []
            for i in range(2):
                mx, my, valido = self.mapas[i]
                v8 = valido.view(np.uint8)                   # 0/1, sirve de mascara para OpenCV
                self.alfa.append(cv2.bitwise_and(m8, m8, mask=v8))
                self.mapas_r.append((mx, my)); self.valido.append(v8)
            self.clave_mascara = None
            return
        if self.D is None or abs(self.D - aj["dist"]) > 1e-4:
            self.mapas = construir_mapas(aj["dist"]); self.D = aj["dist"]; self.clave_mascara = None
        clave = (aj["crop_cx"], aj["crop_cy"], aj["crop_w"], aj["crop_h"], aj["suave"], aj["forma"], region,
                 repr(aj["poligonos"]) if aj["forma"] == "dibujada" else None)
        if clave != self.clave_mascara:
            x0, x1, y0, y1 = region
            m = construir_mascara(aj)
            self.alfa = []; self.mapas_r = []; self.valido = []
            for i in range(2):
                mx, my, valido = self.mapas[i]
                self.valido.append(np.ascontiguousarray(valido.astype(np.uint8)[y0:y1, x0:x1]))
                self.alfa.append(np.ascontiguousarray((valido * m * 255).astype(np.uint8)[y0:y1, x0:x1]))
                self.mapas_r.append((np.ascontiguousarray(mx[y0:y1, x0:x1]), np.ascontiguousarray(my[y0:y1, x0:x1])))
            self.clave_mascara = clave

    def ojo(self, g, i, aj):
        if g.shape[1] != 640 or g.shape[0] != 480:
            g = cv2.resize(g, (640, 480))
        w = float(np.clip(aj.get("ruido", 0.0), 0.0, 0.85))
        p = self.previo.get(i)
        if w > 0.01 and p is not None:
            # limpieza en el tiempo: donde la imagen apenas cambia (diferencia < 16, del orden del grano de la camara)
            # se mezcla con la anterior; donde hay movimiento (manos) se deja la imagen nueva tal cual, sin estela
            # peso suave: maximo donde no cambia nada y baja a cero a medida que la diferencia crece (24 = movimiento)
            # asi no quedan manchas (antes era todo o nada) ni estela en los bordes de lo que se mueve
            mov = cv2.multiply(cv2.absdiff(g, p), 255.0 / 24.0)          # 0 = quieto ... 255 = se mueve (satura solo)
            peso = cv2.subtract(255, mov).astype(np.float32) * (w / 255.0)
            g = cv2.blendLinear(p, g, peso, 1.0 - peso)
        self.previo[i] = g
        if w > 0.01:
            g = cv2.medianBlur(g, 3)                         # quita los puntos sueltos de grano sin emborronar los bordes
        if aj["auto"]:
            m = float(cv2.mean(g[::4, ::4])[0])
            self.media[i] = 0.9 * self.media[i] + 0.1 * m
            gan = float(np.clip(float(aj.get("brillo_obj", OBJETIVO_MEDIA)) / max(self.media[i], 1.0), 0.7, 6.0)) * aj["gain"]
        else:
            gan = aj["gain"]
        clave_lut = (round(gan, 3), round(float(aj.get("blancos", 0.80)), 3))
        if getattr(self, "clave_lut", None) != clave_lut:
            self.clave_lut = clave_lut; self.lut = curva_tonos(gan, float(aj.get("blancos", 0.80)))
        g = cv2.LUT(g, self.lut)
        if aj["clahe"]:
            g = self.clahe.apply(g)
        mx, my = self.mapas_r[i]
        k = float(aj.get("nitidez", 0.0))
        antes = OW > 640                                     # capa mas grande que la camara: realzar antes es igual y mas barato
        if k > 0.01 and antes:
            borroso = cv2.GaussianBlur(g, (0, 0), 1.0)
            bordes = cv2.threshold(cv2.absdiff(g, borroso), UMBRAL_GRANO * min(gan, 3.0) * 0.6, 255, cv2.THRESH_BINARY)[1]
            g = cv2.copyTo(cv2.addWeighted(g, 1.0 + k, borroso, -k, 0), bordes, g)
        # bicubica: conserva mas detalle que la lineal al pasar la imagen a la capa
        # resolucion normal: lineal (lo mas ligero; el realce de despues mantiene la nitidez). Alta y muy alta: bicubica
        g = cv2.remap(g, mx, my, cv2.INTER_CUBIC if OW > 640 else cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if k > 0.01 and not antes:
            # realce de detalles DESPUES de pasar a la capa (antes, el paso a la capa volvia a suavizarlo):
            # solo en bordes claros, las diferencias pequenas (grano) no se amplifican
            borroso = cv2.GaussianBlur(g, (0, 0), 1.0)
            bordes = cv2.threshold(cv2.absdiff(g, borroso), UMBRAL_GRANO * min(gan, 3.0) * 0.6, 255, cv2.THRESH_BINARY)[1]
            g = cv2.copyTo(cv2.addWeighted(g, 1.0 + k, borroso, -k, 0), bordes, g)
        return g

    def recorte(self, aj):
        """(mascara del recorte 0-255 OH x OW, clave) para el procesado en la grafica (la misma que usa el procesador)."""
        clave = (aj["crop_cx"], aj["crop_cy"], aj["crop_w"], aj["crop_h"], aj["suave"], aj["forma"],
                 repr(aj["poligonos"]) if aj["forma"] == "dibujada" else None, aj["modo"] == "manos",
                 aj.get("limitar_zona", True), aj.get("suavizar_dibujo", True), OW, OH)
        if clave != getattr(self, "clave_rec_gpu", None):
            self.clave_rec_gpu = clave
            if aj["modo"] == "manos" and not aj.get("limitar_zona", True):
                self.rec_gpu = np.full((OH, OW), 255, np.uint8)
            else:
                self.rec_gpu = np.ascontiguousarray(np.clip(construir_mascara(aj) * 255.0 + 0.5, 0, 255).astype(np.uint8))
        return self.rec_gpu, clave

    def luts_piel(self, aj):
        """Las 3 tablas del tono de piel (R, G, B) o None si esta apagado."""
        if float(aj.get("tono_piel", 0.5)) <= 0.01:
            return None
        self._color(np.zeros((1, 1), np.uint8), aj)
        return self.luts_tono

    def _color(self, g, aj):
        """Tono de piel suave en lo claro (las manos no se ven blanco puro); lo oscuro queda igual. Solo 3 tablas: gratis."""
        t = float(aj.get("tono_piel", 0.5))
        if t <= 0.01:
            return (g, g, g)
        if getattr(self, "clave_tono", None) != round(t, 3):
            self.clave_tono = round(t, 3)
            v = np.arange(256) / 255.0
            t = float(np.clip(t, 0.0, 2.0))
            # hasta 1 como siempre; de 1 a 2, mas color todavia (2 = piel muy saturada)
            amp = min(1.0, 1.6 * t) if t <= 1.0 else 1.0 + 1.2 * (t - 1.0)
            w = amp * v ** 0.5                                    # mas tono cuanto mas claro (ya se nota en los medios)
            piel = (1.0, 0.76, 0.60)                              # tono de piel estandar (R, G, B relativos)
            self.luts_tono = [np.clip(255.0 * v * (1.0 - w * (1.0 - c)) + 0.5, 0, 255).astype(np.uint8) for c in piel]
        return tuple(cv2.LUT(g, l) for l in self.luts_tono)

    def componer(self, frame, aj, region=REGION_COMPLETA, M=None, mascara=None):
        """frame: gris 1280x480 (izquierda | derecha). Devuelve RGBA (alto x 2*ancho x 4) de la region pedida.
        mascara: [mascara cam0, mascara cam1] (modo camaras y volante) o None."""
        self.preparar(aj, region, M, mascara)
        x0r, x1r, y0r, y1r = region; wr = x1r - x0r
        half = frame.shape[1] // 2
        out = np.zeros((y1r - y0r, wr * 2, 4), np.uint8)
        cis = [i if aj["mono"] == 0 else aj["mono"] - 1 for i in (0, 1)]
        if cis[0] != cis[1]:                                # los dos ojos a la vez (OpenCV trabaja en paralelo)
            if not hasattr(self, "hilos"):
                from concurrent.futures import ThreadPoolExecutor
                self.hilos = ThreadPoolExecutor(max_workers=2)
            fut = [self.hilos.submit(self.ojo, frame[:, ci * half:(ci + 1) * half], ci, aj) for ci in cis]
            imgs = [f.result() for f in fut]
        else:
            g0 = self.ojo(frame[:, cis[0] * half:(cis[0] + 1) * half], cis[0], aj); imgs = [g0, g0]
        alfas = []
        cj = getattr(self, "caja", None) if M is not None else None
        for i in (0, 1):
            a = self.alfa[cis[i]]
            if mascara is not None:
                mk = mascara[cis[i]] if cj is None else mascara[cis[i]][cj[2]:cj[3], cj[0]:cj[1]]
                a = cv2.multiply(a, mk, scale=1.0 / 255.0)
            alfas.append(a)
        if len(getattr(self, "valido", [])) == 2:
            imgs = list(imgs)
            R = max(4.0, 10.0 * OW / 640.0)                  # px de transicion suave
            rell = cis[0] != cis[1] and aj.get("rellenar", True)
            for i in (0, 1):
                ci, co = cis[i], cis[1 - i]
                vi = self.valido[ci]; vo = self.valido[co]
                if rell and cv2.countNonZero(cv2.bitwise_and(cv2.bitwise_not(vi * 255), vo * 255)):
                    # lo que esta camara no ve lo completa la otra (mismo brillo y union suave): sin cortes rectos
                    ambas = cv2.bitwise_and(vi, vo)
                    m_i = cv2.mean(imgs[i][::4, ::4], ambas[::4, ::4])[0]; m_o = cv2.mean(imgs[1 - i][::4, ::4], ambas[::4, ::4])[0]
                    otra = imgs[1 - i]
                    if m_o > 5 and m_i > 5:
                        otra = cv2.convertScaleAbs(otra, alpha=float(np.clip(m_i / m_o, 0.6, 1.6)))
                    w8 = _rampa(vi, R)
                    w8[vo == 0] = 255
                    iw = cv2.subtract(255, w8)
                    imgs[i] = cv2.add(cv2.multiply(imgs[i], w8, scale=1.0 / 255.0), cv2.multiply(otra, iw, scale=1.0 / 255.0))
                    alfas[i] = cv2.add(cv2.multiply(alfas[i], w8, scale=1.0 / 255.0), cv2.multiply(alfas[1 - i], iw, scale=1.0 / 255.0))
                    base = cv2.bitwise_or(vi, vo)
                else:
                    base = vi
                # borde exterior difuminado (antes salia en escalera)
                alfas[i] = cv2.multiply(alfas[i], _rampa(base, R), scale=1.0 / 255.0)
        for i in (0, 1):
            ci = cis[i]
            g = imgs[i]; a = alfas[i]
            if i == 0:
                self.ref = g                        # imagen sin recorte, para dibujar encima (completa mientras se dibuja)
            x0 = (wr if aj["intercambiar"] else 0) if i == 0 else (0 if aj["intercambiar"] else wr)
            c = getattr(self, "caja", None) if M is not None else None
            if c is None:
                out[:, x0:x0 + wr] = cv2.merge(self._color(g, aj) + (a,))
            else:
                out[c[2]:c[3], x0 + c[0]:x0 + c[1]] = cv2.merge(self._color(g, aj) + (a,))
        return out

# ---------------------------------------------------------------- informacion en pantalla (dentro del visor)
def texto(img, x0, lineas, y=300, color=(120, 255, 120, 255)):
    f = OW / 640.0                                   # todo proporcional a la resolucion de la capa
    y = int(y * f); esc = 0.55 * f; gro = max(1, int(round(f)))
    for k, s in enumerate(lineas):
        (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, esc, gro)
        x = x0 + (OW - w) // 2
        yy = y + int(k * 24 * f)
        cv2.rectangle(img, (x - 6, yy - h - 5), (x + w + 6, yy + 6), (0, 0, 0, 215), -1)
        cv2.putText(img, s, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, esc, color, gro, cv2.LINE_AA)

def textos_hud(modo, aj_texto=None):
    """(titulo, lineas) del aviso que acompana a cada modo del HUD."""
    if modo == "inicio":
        return (tr("VR REAL HANDS - capa de camaras activa"),
                [tr("El circulo debe verse REDONDO (si no: teclas 1 / 2)"),
                 tr("Ctrl+Alt + flechas = mover   RePag/AvPag = tamano"),
                 tr("Ctrl+Alt + I J K L = mover recorte   Z X C V = tamano recorte"),
                 tr("D = FIJAR el volante aqui   T = mostrar/ocultar"),
                 tr("G = guardar   R = reset   U = estereo/mono")])
    if modo == "patron":
        return (tr("PATRON DE PRUEBA"), [tr("Ajusta 'Proporcion' hasta que el circulo sea redondo"), tr("y el cuadrado sea cuadrado")])
    return (tr("AJUSTES"), list(aj_texto or []))

def dibujar_hud(out, aj, modo, aj_texto=None, con_texto=True):
    """modo: 'ajuste' (valores + recuadro del recorte) o 'inicio' (patron de prueba + ayuda).
    con_texto=False: solo las guias; el texto va al panel de avisos."""
    for i in (0, 1):
        x0 = i * OW
        sub = out[:, x0:x0 + OW]
        if modo == "inicio":
            cv2.rectangle(sub, (2, 2), (OW - 3, OH - 3), (255, 255, 0, 255), 2)
            f = OW / 640.0
            cv2.circle(sub, (OW // 2, OH // 2), int(150 * f), (255, 255, 0, 255), 2)
            cv2.line(sub, (OW // 2 - int(20 * f), OH // 2), (OW // 2 + int(20 * f), OH // 2), (255, 255, 0, 255), 1)
            cv2.line(sub, (OW // 2, OH // 2 - int(20 * f)), (OW // 2, OH // 2 + int(20 * f)), (255, 255, 0, 255), 1)
            if con_texto: texto(sub, 0, [textos_hud(modo)[0]] + textos_hud(modo)[1], y=180)
        elif modo == "patron":
            cv2.rectangle(sub, (2, 2), (OW - 3, OH - 3), (255, 255, 0, 255), 2)
            r = int(120 * OW / 640.0)
            cv2.circle(sub, (OW // 2, OH // 2), r, (255, 255, 0, 255), 2)
            cv2.rectangle(sub, (OW // 2 - r, OH // 2 - r), (OW // 2 + r, OH // 2 + r), (255, 120, 0, 255), 2)
            if con_texto: texto(sub, 0, [textos_hud(modo)[0]] + textos_hud(modo)[1], y=100)
        elif modo == "ajuste":
            cx, cy, w, h = aj["crop_cx"], aj["crop_cy"], aj["crop_w"], aj["crop_h"]
            p0 = (int((cx - w / 2) * OW), int((cy - h / 2) * OH)); p1 = (int((cx + w / 2) * OW), int((cy + h / 2) * OH))
            if aj["forma"] == "dibujada" and aj.get("poligonos"):
                for z in aj["poligonos"]:
                    if len(z) >= 3:
                        P = suavizar_zona(z) if aj.get("suavizar_dibujo", True) else np.asarray(z, np.float64)
                        cv2.polylines(sub, [np.round(P * [OW, OH]).astype(np.int32)], True, (255, 255, 0, 255), 1, cv2.LINE_AA)
            elif aj["forma"] == "elipse":
                cv2.ellipse(sub, ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2), (max((p1[0] - p0[0]) // 2, 1), max((p1[1] - p0[1]) // 2, 1)),
                            0, 0, 360, (255, 255, 0, 255), 1, cv2.LINE_AA)
            else:
                cv2.rectangle(sub, p0, p1, (255, 255, 0, 255), 1)
            if con_texto: texto(sub, 0, aj_texto, y=70)

def resumen(aj):
    return [tr("dist %.2f m   tamano x%.2f   pos %+.2f / %+.2f m") % (aj["dist"], aj["escala"], aj["ox"], aj["oy"]),
            tr("recorte %d x %d %%  centro %d / %d   suave %d %%  %s") % (aj["crop_w"] * 100, aj["crop_h"] * 100, aj["crop_cx"] * 100, aj["crop_cy"] * 100, aj["suave"] * 100, aj["forma"]),
            tr("opac %d %%   brillo x%.2f %s   contraste %s   aspecto %.2f") % (aj["opac"] * 100, aj["gain"], "AUTO" if aj["auto"] else "manual", "si" if aj["clahe"] else "no", aj["aspecto"]),
            tr("modo: %s   ojos %s") % (["ESTEREO", tr("MONO izquierda"), tr("MONO derecha")][aj["mono"]], "intercambiados" if aj["intercambiar"] else "normal")]

# ---------------------------------------------------------------- teclas globales (Windows, sin necesidad de foco)
try:
    _U32 = ctypes.windll.user32
except Exception:
    _U32 = None

VK = dict(izq=0x25, arr=0x26, der=0x27, abj=0x28, pgup=0x21, pgdn=0x22, home=0x24, end=0x23,
          coma=0xBC, punto=0xBE, n1=0x31, n2=0x32)
for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    VK[c] = ord(c)

def pulsada(vk):
    return bool(_U32 and (_U32.GetAsyncKeyState(vk) & 0x8000))

_PROHIBIDAS = set(list(range(1, 8)) + [0x10, 0x11, 0x12, 0x5B, 0x5C] + list(range(0xA0, 0xA6)))

def nombre_tecla(vk):
    if 0x70 <= vk <= 0x87: return "F%d" % (vk - 0x6F)
    if 0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A: return chr(vk)
    if 0x60 <= vk <= 0x69: return "Num%d" % (vk - 0x60)
    return "codigo %d" % vk

def texto_boton(bf):
    if not bf: return "ninguno"
    t = bf.get("tipo")
    if t == "tecla": return "tecla " + nombre_tecla(bf["vk"])
    if t == "volante": return tr("boton %d de '%s'") % (bf["boton"] + 1, bf["nombre"])
    if t == "cruceta": return tr("cruceta %d (%s) de '%s'") % (bf["hat"], bf["dir"], bf["nombre"])
    return tr("boton %d del mando %d") % (bf["boton"] + 1, bf["id"])

class LectorVolante:
    """Lee el volante con pygame en un proceso aparte (lector_volante.py): ve hasta 128 botones y las crucetas.
    Si algo falla, el programa sigue funcionando (teclado y el metodo antiguo de 32 botones)."""
    def __init__(self):
        import threading, subprocess
        self.eventos = []; self.lock = threading.Lock(); self.proc = None
        self.ejes = {}                                   # nombre -> deque de (t, valor -1..1)
        if prueba.CONGELADO:                             # .exe: el mismo programa hace de lector con un argumento
            orden = [sys.executable, "--lector-volante"]
        else:
            ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lector_volante.py")
            if not os.path.exists(ruta):
                log("Lector del volante: no encuentro lector_volante.py (solo teclado y 32 botones)."); return
            orden = [sys.executable, "-u", ruta]
        try:
            self.proc = subprocess.Popen(orden, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            log("Lector del volante: no se pudo arrancar:", repr(e)); return
        threading.Thread(target=self._leer, daemon=True).start()

    def _leer(self):
        try:
            for linea in self.proc.stdout:
                p = linea.rstrip("\r\n").split("\t")
                if p[0] in ("BOTON", "CRUCETA"):
                    with self.lock: self.eventos.append(p)
                    self.n_rec = getattr(self, "n_rec", 0) + 1
                    if self.n_rec <= 20:                       # diagnostico: las 20 primeras pulsaciones
                        log("Lector del volante: recibido", " | ".join(p))
                elif p[0] == "EJE" and len(p) >= 3:
                    try:
                        v = float(p[2])
                    except ValueError:
                        continue
                    q = self.ejes.get(p[1])
                    if q is None:
                        from collections import deque
                        q = self.ejes[p[1]] = deque(maxlen=600)
                        log("Lector del volante: llega el giro (eje) de '%s'." % p[1])
                    q.append((time.time(), v))
                elif p[0] == "MANDO":
                    log("Lector del volante: conectado '%s' (%s botones, %s crucetas)" % tuple(p[1:4]))
                elif p[0] == "QUITADO":
                    log("Lector del volante: desconectado '%s'" % p[1])
                elif p[0] == "VIVO":
                    pass
                elif p[0] == "LOG":
                    log("Lector del volante:", " ".join(p[1:]))
                elif p[0]:
                    log("Lector del volante (mensaje):", linea.strip()[:300])
        except Exception as e:
            log("Lector del volante: lectura interrumpida:", repr(e))
        log("Lector del volante: terminado.")

    def eje(self, preferido=None):
        """Historial (deque de (t, valor)) del eje de giro: el del mando preferido o, si no, el que mas se haya movido."""
        if preferido and preferido in self.ejes:
            return self.ejes[preferido]
        mejor = None; rango = -1.0
        for q in list(self.ejes.values()):
            if q:
                vs = [v for _t, v in list(q)[-200:]]
                r = max(vs) - min(vs)
                if r > rango:
                    rango = r; mejor = q
        return mejor

    def sacar(self):
        """Devuelve y vacia la lista de pulsaciones recibidas desde la ultima llamada."""
        with self.lock:
            ev, self.eventos = self.eventos, []
        return ev

    def cerrar(self):
        if self.proc and self.proc.poll() is None:
            try: self.proc.terminate()
            except Exception: pass

def evento_a_boton(p):
    if p[0] == "BOTON": return {"tipo": "volante", "nombre": p[1], "boton": int(p[2])}
    return {"tipo": "cruceta", "nombre": p[1], "hat": int(p[2]), "dir": p[3]}

def coincide(bf, p):
    if bf.get("tipo") == "volante": return p[0] == "BOTON" and p[1] == bf["nombre"] and int(p[2]) == bf["boton"]
    if bf.get("tipo") == "cruceta": return p[0] == "CRUCETA" and p[1] == bf["nombre"] and int(p[2]) == bf["hat"] and p[3] == bf["dir"]
    return False

class BotonExterno:
    """Lee una tecla o un boton de un mando/volante (Windows, sin necesitar foco). Metodo antiguo: solo 32 botones."""
    class _JOY(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint32) for n in ("dwSize", "dwFlags", "dwXpos", "dwYpos", "dwZpos", "dwRpos", "dwUpos", "dwVpos",
                                                  "dwButtons", "dwButtonNumber", "dwPOV", "dwReserved1", "dwReserved2")]
    def __init__(self):
        try: self.winmm = ctypes.windll.winmm
        except Exception: self.winmm = None
    def botones_mando(self, i):
        if not self.winmm: return None
        j = self._JOY(); j.dwSize = ctypes.sizeof(j); j.dwFlags = 0xFF
        try:
            if self.winmm.joyGetPosEx(i, ctypes.byref(j)) != 0: return None
        except Exception:
            return None
        return int(j.dwButtons)
    def instantanea(self):
        teclas = {vk for vk in range(8, 255) if vk not in _PROHIBIDAS and pulsada(vk)}
        mandos = {}
        for i in range(16):
            b = self.botones_mando(i)
            if b is not None: mandos[i] = b
        return teclas, mandos
    def activo(self, bf):
        if bf["tipo"] == "tecla": return pulsada(bf["vk"])
        b = self.botones_mando(bf["id"])
        return b is not None and bool((b >> bf["boton"]) & 1)

class Teclas:
    def __init__(self):
        self.prev = {}
    def mod(self):
        return pulsada(0x11) and pulsada(0x12)          # Ctrl + Alt  (Alt Gr tambien vale)
    def mantenida(self, nombre):
        return self.mod() and pulsada(VK[nombre])
    def flanco(self, nombre):
        ahora = self.mantenida(nombre)
        antes = self.prev.get(nombre, False)
        self.prev[nombre] = ahora
        return ahora and not antes

def aplicar_teclas(aj, T, dt):
    """Devuelve (cambio_continuo, evento). evento: None | 'guardar' | 'reset' | 'salir'."""
    ev = None; cambio = False
    def mant(n): return T.mantenida(n)
    v = 0.15 * dt                                                       # metros / s
    if mant("izq"): aj["ox"] -= v; cambio = True
    if mant("der"): aj["ox"] += v; cambio = True
    if mant("arr"): aj["oy"] += v; cambio = True
    if mant("abj"): aj["oy"] -= v; cambio = True
    f = float(np.exp(0.6 * dt))
    if mant("pgup"): aj["escala"] *= f; cambio = True
    if mant("pgdn"): aj["escala"] /= f; cambio = True
    if mant("home"): aj["dist"] += 0.25 * dt; cambio = True
    if mant("end"): aj["dist"] -= 0.25 * dt; cambio = True
    c = 0.4 * dt
    if mant("J"): aj["crop_cx"] -= c; cambio = True
    if mant("L"): aj["crop_cx"] += c; cambio = True
    if mant("I"): aj["crop_cy"] -= c; cambio = True
    if mant("K"): aj["crop_cy"] += c; cambio = True
    if mant("Z"): aj["crop_w"] -= c; cambio = True
    if mant("X"): aj["crop_w"] += c; cambio = True
    if mant("C"): aj["crop_h"] -= c; cambio = True
    if mant("V"): aj["crop_h"] += c; cambio = True
    if mant("B"): aj["suave"] -= 0.3 * dt; cambio = True
    if mant("N"): aj["suave"] += 0.3 * dt; cambio = True
    if mant("O"): aj["opac"] -= 0.5 * dt; cambio = True
    if mant("P"): aj["opac"] += 0.5 * dt; cambio = True
    g = float(np.exp(0.8 * dt))
    if mant("coma"): aj["gain"] /= g; cambio = True
    if mant("punto"): aj["gain"] *= g; cambio = True
    if mant("n1"): aj["aspecto"] -= 0.4 * dt; cambio = True
    if mant("n2"): aj["aspecto"] += 0.4 * dt; cambio = True
    if T.flanco("M"):
        formas = ["elipse", "rectangulo"] + (["dibujada"] if aj.get("poligonos") else [])
        i = formas.index(aj["forma"]) if aj["forma"] in formas else 0
        aj["forma"] = formas[(i + 1) % len(formas)]; cambio = True
    if T.flanco("A"): aj["auto"] = not aj["auto"]; cambio = True
    if T.flanco("H"): aj["clahe"] = not aj["clahe"]; cambio = True
    if T.flanco("S"): aj["intercambiar"] = not aj["intercambiar"]; cambio = True
    if T.flanco("U"): aj["mono"] = (aj["mono"] + 1) % 3; cambio = True
    if T.flanco("F"): aj["patron"] = not aj["patron"]; cambio = True
    if T.flanco("E"): aj["modo"] = "manos" if aj["modo"] == "normal" else "normal"; cambio = True
    if T.flanco("Y"): aj["voltear"] = not aj["voltear"]; cambio = True
    if T.flanco("T"): aj["visible"] = not aj["visible"]; cambio = True
    if T.flanco("D"): ev = "fijar"
    if T.flanco("G"): ev = "guardar"
    if T.flanco("R"): ev = "reset"
    if T.flanco("Q"): ev = "salir"
    # limites
    aj["escala"] = float(np.clip(aj["escala"], 0.3, 3.0)); aj["dist"] = float(np.clip(aj["dist"], 0.25, 1.5))
    aj["ox"] = float(np.clip(aj["ox"], -1, 1)); aj["oy"] = float(np.clip(aj["oy"], -1, 1))
    aj["crop_cx"] = float(np.clip(aj["crop_cx"], 0, 1)); aj["crop_cy"] = float(np.clip(aj["crop_cy"], 0, 1))
    aj["crop_w"] = float(np.clip(aj["crop_w"], 0.05, 1.2)); aj["crop_h"] = float(np.clip(aj["crop_h"], 0.05, 1.2))
    aj["suave"] = float(np.clip(aj["suave"], 0.02, 1.0)); aj["opac"] = float(np.clip(aj["opac"], 0.05, 1.0))
    aj["gain"] = float(np.clip(aj["gain"], 0.2, 6.0)); aj["aspecto"] = float(np.clip(aj["aspecto"], 0.2, 4.0))
    return cambio, ev

# ---------------------------------------------------------------- capa de SteamVR
ENVIO_PREFERIDO = "d3d11"   # "d3d11" (nativo de SteamVR) o "opengl" (el anterior). Si Direct3D 11 falla, se usa OpenGL.

class ContextoGL:
    tipo = "OpenGL"
    """Textura de la grafica (OpenGL) que se actualiza en el sitio: no se crea una textura nueva por imagen."""
    def __init__(self):
        import glfw
        from OpenGL import GL as gl
        self.glfw = glfw; self.gl = gl
        if not glfw.init():
            raise RuntimeError("glfw.init ha fallado")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        self.win = glfw.create_window(64, 64, "vrrealhands", None, None)
        if not self.win:
            raise RuntimeError("no se pudo crear la ventana oculta de OpenGL")
        glfw.make_context_current(self.win)
        self.tex = int(gl.glGenTextures(1))
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        self.dim = None
        log("OpenGL listo. Textura:", self.tex, "version:", gl.glGetString(gl.GL_VERSION))

    def subir(self, rgba):
        gl = self.gl
        h, w = rgba.shape[:2]
        self.glfw.make_context_current(self.win)          # asegura que nuestro contexto sigue activo en este hilo
        try:
            gl.glGetError()                                # limpia errores antiguos que no son de esta llamada
        except Exception:
            pass
        try:
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex)
            if self.dim != (w, h):
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, rgba)
                self.dim = (w, h)
            else:
                gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, w, h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, rgba)
            gl.glFinish()
        except Exception:
            self.dim = None                                # la proxima vez se vuelve a crear el almacenamiento
            raise

    def cerrar(self):
        try:
            self.gl.glDeleteTextures([self.tex]); self.glfw.terminate()
        except Exception:
            pass

class ContextoD3D11:
    """Textura Direct3D 11 (el formato nativo de SteamVR): evita OpenGL por completo.
    Se crea en la misma tarjeta grafica que usa SteamVR y se actualiza en el sitio con UpdateSubresource."""
    tipo = "Direct3D 11"
    def __init__(self, vr):
        import ctypes as C
        from ctypes import wintypes as W
        self.C = C
        self.dev = C.c_void_p(); self.ctx = C.c_void_p(); self.tex_p = C.c_void_p(); self.adaptador = C.c_void_p()
        self.dim = None; self.tex = None
        # 1) tarjeta grafica que usa SteamVR
        indice = 0
        try:
            indice = int(vr.VRSystem().getDXGIOutputInfo())
        except Exception as e:
            log("D3D11: no se pudo preguntar a SteamVR la tarjeta grafica (%r); uso la principal." % (e,))
        class GUID(C.Structure):
            _fields_ = [("a", C.c_uint32), ("b", C.c_uint16), ("c", C.c_uint16), ("d", C.c_ubyte * 8)]
        iid_factory1 = GUID(0x770aae78, 0xf26f, 0x4dba, (C.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))
        dxgi = C.WinDLL("dxgi"); d3d11 = C.WinDLL("d3d11")
        fabrica = C.c_void_p()
        hr = dxgi.CreateDXGIFactory1(C.byref(iid_factory1), C.byref(fabrica))
        nombre = "?"
        if hr == 0 and fabrica.value:
            r = self._metodo(fabrica, 12, C.c_long, C.c_uint, C.POINTER(C.c_void_p))(fabrica, indice, C.byref(self.adaptador))   # EnumAdapters1
            if r != 0:
                self.adaptador = C.c_void_p()
            else:
                class DESC(C.Structure):
                    _fields_ = [("Description", C.c_wchar * 128), ("VendorId", C.c_uint), ("DeviceId", C.c_uint), ("SubSysId", C.c_uint),
                                ("Revision", C.c_uint), ("Ded", C.c_size_t), ("DedSys", C.c_size_t), ("Shared", C.c_size_t), ("Luid", C.c_ubyte * 8)]
                dsc = DESC()
                if self._metodo(self.adaptador, 8, C.c_long, C.POINTER(DESC))(self.adaptador, C.byref(dsc)) == 0:   # GetDesc
                    nombre = dsc.Description
            self._liberar(fabrica)
        # 2) dispositivo Direct3D 11
        nivel = C.c_uint(0)
        d3d11.D3D11CreateDevice.argtypes = [C.c_void_p, C.c_uint, C.c_void_p, C.c_uint, C.c_void_p, C.c_uint, C.c_uint,
                                           C.POINTER(C.c_void_p), C.POINTER(C.c_uint), C.POINTER(C.c_void_p)]
        d3d11.D3D11CreateDevice.restype = C.c_long
        tipo_driver = 0 if self.adaptador.value else 1          # UNKNOWN con adaptador concreto, HARDWARE si no
        hr = d3d11.D3D11CreateDevice(self.adaptador.value, tipo_driver, None, 0x20, None, 0, 7,
                                     C.byref(self.dev), C.byref(nivel), C.byref(self.ctx))
        if hr != 0 or not self.dev.value:
            raise RuntimeError("D3D11CreateDevice fallo (0x%08X)" % (hr & 0xFFFFFFFF))
        log("Direct3D 11 listo. Tarjeta: %s (adaptador %d) | nivel 0x%X" % (nombre, indice, nivel.value))

    def _metodo(self, obj, n, res, *args):
        C = self.C
        vt = C.cast(C.cast(obj, C.POINTER(C.c_void_p))[0], C.POINTER(C.c_void_p))
        return C.WINFUNCTYPE(res, C.c_void_p, *args)(vt[n])

    def _liberar(self, obj):
        try:
            if obj and obj.value:
                self._metodo(obj, 2, self.C.c_ulong)(obj)       # Release
        except Exception:
            pass

    def _crear_textura(self, w, h):
        C = self.C
        class DESC2D(C.Structure):
            _fields_ = [("Width", C.c_uint), ("Height", C.c_uint), ("MipLevels", C.c_uint), ("ArraySize", C.c_uint),
                        ("Format", C.c_uint), ("Count", C.c_uint), ("Quality", C.c_uint), ("Usage", C.c_uint),
                        ("BindFlags", C.c_uint), ("CPUAccessFlags", C.c_uint), ("MiscFlags", C.c_uint)]
        d = DESC2D(w, h, 1, 1, 28, 1, 0, 0, 0x8, 0, 0x2)          # RGBA8, uso normal, textura de sombreado, compartible con SteamVR
        if self.tex_p.value:
            self._liberar(self.tex_p); self.tex_p = C.c_void_p()
        hr = self._metodo(self.dev, 5, C.c_long, C.POINTER(DESC2D), C.c_void_p, C.POINTER(C.c_void_p))(
            self.dev, C.byref(d), None, C.byref(self.tex_p))      # CreateTexture2D
        if hr != 0 or not self.tex_p.value:
            raise RuntimeError("CreateTexture2D fallo (0x%08X)" % (hr & 0xFFFFFFFF))
        self.tex = self.tex_p.value; self.dim = (w, h)
        log("D3D11: textura de %dx%d creada." % (w, h))

    def subir(self, rgba):
        C = self.C
        h, w = rgba.shape[:2]
        if self.dim != (w, h):
            self._crear_textura(w, h)
        datos = np.ascontiguousarray(rgba)
        self._metodo(self.ctx, 48, None, C.c_void_p, C.c_uint, C.c_void_p, C.c_void_p, C.c_uint, C.c_uint)(
            self.ctx, self.tex_p, 0, None, datos.ctypes.data, w * 4, 0)     # UpdateSubresource
        self._metodo(self.ctx, 111, None)(self.ctx)                           # Flush

    def cerrar(self):
        for o in (self.tex_p, self.ctx, self.dev, self.adaptador):
            self._liberar(o)

class _DESC2D(ctypes.Structure):
    _fields_ = [("Width", ctypes.c_uint), ("Height", ctypes.c_uint), ("MipLevels", ctypes.c_uint), ("ArraySize", ctypes.c_uint),
                ("Format", ctypes.c_uint), ("Count", ctypes.c_uint), ("Quality", ctypes.c_uint), ("Usage", ctypes.c_uint),
                ("BindFlags", ctypes.c_uint), ("CPUAccessFlags", ctypes.c_uint), ("MiscFlags", ctypes.c_uint)]

class _MAPEO(ctypes.Structure):
    _fields_ = [("pData", ctypes.c_void_p), ("RowPitch", ctypes.c_uint), ("DepthPitch", ctypes.c_uint)]

class CamaraD3D(prueba.Camara):
    """Lectura de las camaras COMO RECTUS: la imagen se pide a SteamVR como textura de la grafica
    (GetVideoStreamTextureD3D11) y la copiamos nosotros a memoria con Direct3D, sin esperar (sin bloquear).
    Todo en un HILO APARTE que ademas guarda la posicion de la cabeza ~400 veces por segundo, para colocar
    cada imagen con la posicion que tenia la cabeza CUANDO SE TOMO (si no, la imagen "nada" al girar la cabeza)."""
    ESPERA_MIN = 0.020
    PAUSA_HILO = 0.002
    def __init__(self):
        super().__init__()
        import openvr, threading
        from collections import deque
        self.ovr = openvr
        self.ft = self.cam.function_table
        self.sistema = openvr.VRSystem()
        self.d3d = ContextoD3D11(openvr)
        self.staging = ctypes.c_void_p(); self.dim = None; self.formato = None
        self.pendiente = False; self.t_copia = 0.0; self.t_deteccion = 0.0
        self.t_nueva = 0.0
        self.n_consultas = 0; self.n_copias = 0; self.n_mapeos_fallidos = 0; self.n_saltadas = 0
        self.t_info = time.time(); self.aviso_tex = False
        self.poses = deque(maxlen=1500)               # (t, H 4x4) de la cabeza, ~400 por segundo
        self.cabeceras = deque(maxlen=200)            # (t_deteccion, R de la cabecera de la camara) para medir el retraso
        self.cab_valida = None
        self.lock = threading.Lock()
        self.ultimo = None; self.entregado = -1; self.t_imagen = None
        self.parar = False
        self.hilo = threading.Thread(target=self._bucle, daemon=True); self.hilo.start()
        log("Camara: lectura por textura Direct3D 11 en un hilo aparte, con historial de la posicion de la cabeza.")

    def _m(self, obj, n, res, *args):
        return self.d3d._metodo(obj, n, res, *args)

    def _cabecera(self):
        h = self.ovr.CameraVideoStreamFrameHeader_t()
        err = self.ft.getVideoStreamFrameBuffer(self.handle, self.tipo, None, 0, ctypes.byref(h), ctypes.sizeof(h))
        return h if err == 0 else None

    def _pose_ahora(self):
        vr = self.ovr
        poses = (vr.TrackedDevicePose_t * 1)()
        self.sistema.getDeviceToAbsoluteTrackingPose(vr.TrackingUniverseStanding, 0.0, poses)
        return Anclaje._de_pose(poses[0])

    def _leer_mapeo(self):
        C = ctypes
        mp = _MAPEO()
        hr = self._m(self.d3d.ctx, 14, C.c_long, C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.POINTER(_MAPEO))(
            self.d3d.ctx, self.staging, 0, 1, 0x100000, C.byref(mp))        # Map(READ, DO_NOT_WAIT)
        if hr != 0 or not mp.pData:
            return None                                                     # la copia aun no ha terminado
        try:
            w, h = self.dim
            crudo = (C.c_ubyte * (mp.RowPitch * h)).from_address(mp.pData)
            a = np.frombuffer(crudo, dtype=np.uint8).reshape(h, mp.RowPitch)[:, :w * 4].reshape(h, w, 4)
            gris = cv2.cvtColor(a, cv2.COLOR_BGRA2GRAY if self.formato in (87, 91) else cv2.COLOR_RGBA2GRAY)
        finally:
            self._m(self.d3d.ctx, 15, None, C.c_void_p, C.c_uint)(self.d3d.ctx, self.staging, 0)   # Unmap
        return gris

    def _bucle(self):
        while not self.parar:
            try:
                ahora = time.time()
                H = self._pose_ahora()
                if H is not None:
                    self.poses.append((ahora, H))
                self._paso_captura(ahora)
            except Exception as e:
                log("Camara (hilo): error %r" % (e,)); time.sleep(0.2)
            time.sleep(self.PAUSA_HILO)

    def _paso_captura(self, ahora):
        C = ctypes
        if self.pendiente:                                                  # copia en marcha: mirar si ya esta
            img = self._leer_mapeo()
            if img is not None:
                self.pendiente = False
                with self.lock:
                    self.ultimo = (img, self.header, self.ultima_secuencia, self.t_deteccion)
            elif ahora - self.t_copia > 0.5:
                self.pendiente = False; self.n_mapeos_fallidos += 1
            return
        if ahora - self.t_nueva < self.ESPERA_MIN:
            return
        self.n_consultas += 1
        h = self._cabecera()
        if h is None or h.nFrameSequence == self.ultima_secuencia:
            return
        srv = C.c_void_p(); h2 = self.ovr.CameraVideoStreamFrameHeader_t()
        err = self.ft.getVideoStreamTextureD3D11(self.handle, self.tipo, self.d3d.dev, C.byref(srv), C.byref(h2), C.sizeof(h2))
        if err != 0 or not srv.value:
            if not self.aviso_tex:
                self.aviso_tex = True; log("Camara: GetVideoStreamTextureD3D11 fallo (error %d)." % err)
            return
        if self.ultima_secuencia >= 0 and h2.nFrameSequence > self.ultima_secuencia + 1:
            self.n_saltadas += h2.nFrameSequence - self.ultima_secuencia - 1
        self.header = h2; self.ultima_secuencia = h2.nFrameSequence; self.t_nueva = ahora; self.t_deteccion = ahora
        Hc = Anclaje._de_pose(h2.trackedDevicePose)                         # posicion que trae la propia imagen
        if self.cab_valida is None:
            self.cab_valida = Hc is not None
            log("Camara: la imagen %s trae la posicion de las gafas." % ("SI" if Hc is not None else "NO"))
        if Hc is not None:
            self.cabeceras.append((ahora, Hc[:3, :3].copy()))
        recurso = C.c_void_p()
        self._m(srv, 7, None, C.POINTER(C.c_void_p))(srv, C.byref(recurso))        # ID3D11View::GetResource
        if not recurso.value:
            return
        try:
            d = _DESC2D()
            self._m(recurso, 10, None, C.POINTER(_DESC2D))(recurso, C.byref(d))     # ID3D11Texture2D::GetDesc
            if self.dim != (d.Width, d.Height) or self.formato != d.Format:
                self.d3d._liberar(self.staging); self.staging = C.c_void_p()
                st = _DESC2D(d.Width, d.Height, 1, 1, d.Format, 1, 0, 3, 0, 0x20000, 0)   # STAGING, lectura por CPU
                hr = self._m(self.d3d.dev, 5, C.c_long, C.POINTER(_DESC2D), C.c_void_p, C.POINTER(C.c_void_p))(
                    self.d3d.dev, C.byref(st), None, C.byref(self.staging))
                if hr != 0:
                    raise RuntimeError("no se pudo crear la textura de copia (0x%08X)" % (hr & 0xFFFFFFFF))
                self.dim = (d.Width, d.Height); self.formato = d.Format
                log("Camara: textura de SteamVR %dx%d, formato %d (array %d, mips %d)." % (d.Width, d.Height, d.Format, d.ArraySize, d.MipLevels))
            self._m(self.d3d.ctx, 47, None, C.c_void_p, C.c_void_p)(self.d3d.ctx, self.staging, recurso)   # CopyResource
            self._m(self.d3d.ctx, 111, None)(self.d3d.ctx)                                              # Flush
        finally:
            self.d3d._liberar(recurso)
        self.pendiente = True; self.t_copia = ahora; self.n_copias += 1
        if ahora - self.t_info > 60:
            log("Camara: %d imagenes copiadas, %d saltadas, %d copias perdidas en el ultimo minuto (%d consultas)."
                % (self.n_copias, self.n_saltadas, self.n_mapeos_fallidos, self.n_consultas))
            self.n_consultas = self.n_copias = self.n_mapeos_fallidos = self.n_saltadas = 0; self.t_info = ahora

    def leer(self):
        """Ultima imagen nueva (la prepara el hilo). (imagen, True) o (None, False)."""
        with self.lock:
            u = self.ultimo
        if u is None or u[2] == self.entregado:
            return None, False
        img, cab, seq, t_det = u
        self.entregado = seq; self.header = cab; self.t_imagen = t_det
        return img, True

    def pose_en(self, t):
        """Posicion de la cabeza (4x4) en el instante t, del historial (la muestra mas cercana). None si no hay."""
        ps = list(self.poses)        # copia de una vez: el hilo de las poses anade muestras mientras tanto (antes se
        if not ps:                   # cerraba la app con "deque mutated during iteration" tras un rato)
            return None
        if t <= ps[0][0] or t >= ps[-1][0]:
            return ps[0][1] if t <= ps[0][0] else ps[-1][1]
        ts = [p[0] for p in ps]
        import bisect
        k = bisect.bisect_left(ts, t)
        a, b = ps[k - 1], ps[k]
        return a[1] if (t - a[0]) <= (b[0] - t) else b[1]

    def pose_imagen(self, retraso_s):
        """Posicion de la cabeza cuando se tomo la ultima imagen entregada (deteccion - retraso)."""
        if self.t_imagen is None:
            return None
        return self.pose_en(self.t_imagen - retraso_s)

    def estimar_retraso(self):
        """Mide el retraso de la camara comparando el giro de la cabeza que trae cada imagen con el historial.
        Compara giros en el sistema de la propia cabeza (no depende del sistema de referencia de cada fuente).
        Devuelve (retraso_s, calidad) o None si no hay datos (la camara no da su posicion o la cabeza no se ha movido).
        calidad = error con el mejor retraso / error 40 ms a cada lado (cuanto mas bajo, mas fiable)."""
        cab = list(self.cabeceras); ps = list(self.poses)
        if len(cab) < 30 or len(ps) < 200:
            return None
        tp = np.array([p[0] for p in ps]); Rp = np.array([p[1][:3, :3] for p in ps])
        tc = np.array([c[0] for c in cab]); Rc = np.array([c[1] for c in cab])
        sep = 8                                                   # giro entre una imagen y la de 8 despues (~0,27 s): mas fiable con ruido
        def angulo(D):
            return np.arccos(np.clip((np.trace(D, axis1=1, axis2=2) - 1) / 2, -1, 1))
        Dc = np.einsum("nji,njk->nik", Rc[:-sep], Rc[sep:])
        mov = angulo(Dc) > np.radians(1.0)
        if mov.sum() < 10:
            return None
        def rot_en(t):                                            # interpolacion lineal + reortogonalizar
            k = np.clip(np.searchsorted(tp, t), 1, len(tp) - 1)
            a = np.clip((t - tp[k - 1]) / np.maximum(tp[k] - tp[k - 1], 1e-6), 0, 1)[:, None, None]
            R = (1 - a) * Rp[k - 1] + a * Rp[k]
            u, _, vt = np.linalg.svd(R)
            return u @ vt
        retrasos = np.arange(0.0, 0.2001, 0.002)
        errores = []
        for L in retrasos:
            Rb = rot_en(tc - L)
            Db = np.einsum("nji,njk->nik", Rb[:-sep], Rb[sep:])
            e = angulo(np.einsum("nji,njk->nik", Dc, Db))
            ok = mov & ((tc[:-sep] - L) > tp[0]) & ((tc[sep:] - L) < tp[-1])   # solo dentro del historial
            errores.append(np.mean(e[ok] ** 2) if np.any(ok) else np.inf)   # error cuadratico: minimo mas marcado
        errores = np.array(errores); k = int(np.argmin(errores))
        # calidad = lo marcado que es el minimo: error en el mejor retraso / error 40 ms a cada lado (el menor)
        vecinos = [errores[j] for j in (k - 20, k + 20) if 0 <= j < len(errores) and np.isfinite(errores[j])]
        if not np.isfinite(errores[k]) or not vecinos:
            return None
        calidad = float(errores[k] / max(min(vecinos), 1e-9))
        return float(retrasos[k]), calidad

    def cerrar(self):
        self.parar = True
        try:
            self.hilo.join(timeout=1.0)
        except Exception:
            pass
        try:
            super().cerrar()
        finally:
            try:
                self.d3d._liberar(self.staging); self.d3d.cerrar()
            except Exception:
                pass

def abrir_camara():
    try:
        return CamaraD3D()
    except Exception as e:
        log("AVISO: no se pudo leer la camara por textura Direct3D 11 (%r). Uso el metodo antiguo (copia de SteamVR), "
            "que puede provocar reinicios de la grafica." % (e,))
        return CamaraSuave()

class Capa:
    """Capa de SteamVR. Con OpenGL: una capa con una textura que se actualiza en el sitio.
    Sin OpenGL: dos capas superpuestas y envio por archivo PNG (mas pesado para la grafica)."""
    def __init__(self, usar_gl=True):
        import openvr
        self.vr = openvr
        self.ov = openvr.VROverlay()
        self.gl = None
        if usar_gl and ENVIO_PREFERIDO == "d3d11":
            try:
                self.gl = ContextoD3D11(openvr)
            except Exception as e:
                log("Direct3D 11 no disponible (%r). Pruebo con OpenGL." % (e,))
        if usar_gl and self.gl is None:
            try:
                self.gl = ContextoGL()
            except Exception as e:
                log("OpenGL no disponible (%r). Uso el envio por archivo, que es mas pesado." % (e,))
        self.hs = [self._crear(i) for i in range(1 if self.gl else 2)]
        self.textura = None
        self.ultimo = {}
        self.fallos = 0; self.total_fallos = 0; self.t0 = time.time()
        self.k = 0
        log("Capas creadas:", self.hs, "| modo de envio:", ("textura " + getattr(self.gl, "tipo", "OpenGL")) if self.gl else "archivo PNG")

    def _crear(self, i):
        h = self.ov.createOverlay("vrrealhands.camaras%d" % i, "VR Real Hands - camaras %d" % i)
        self.ov.setOverlayFlag(h, getattr(self.vr, "VROverlayFlags_SideBySide_Parallel"), True)
        self.ov.showOverlay(h)
        return h

    def geometria(self, aj, wref, region=REGION_COMPLETA, A=None):
        """Actualiza posicion/tamano/opacidad/proporcion solo si cambian."""
        clave = (round(aj["ox"], 4), round(aj["oy"], 4), round(aj["escala"], 4), round(aj["dist"], 4), round(aj["aspecto"], 3), round(aj["opac"], 3), region,
                 None if A is None else tuple(np.round(A[:3, :], 4).ravel()))
        if self.ultimo.get("g") == clave:
            return
        self.ultimo["g"] = clave
        ov, vr = self.ov, self.vr
        m = vr.HmdMatrix34_t()
        m.m[0][0] = 1; m.m[1][1] = 1; m.m[2][2] = 1
        x0, x1, y0, y1 = region
        ancho_total = wref * aj["escala"]                      # ancho de la capa completa (640 px por ojo)
        dx = ((x0 + x1) / 2.0 / OW - 0.5) * ancho_total         # la zona enviada no esta centrada: se desplaza la capa
        m.m[0][3] = aj["ox"] + dx; m.m[1][3] = aj["oy"] + centro_y(aj["dist"]); m.m[2][3] = -aj["dist"]
        if A is not None:                                      # fija en el mundo (sistema de seguimiento de SteamVR)
            for r in range(3):
                for c in range(4):
                    m.m[r][c] = float(A[r, c])
        if A is not None:
            log("Posicion de la capa enviada a SteamVR (ox %.3f oy %.3f dist %.2f escala %.2f)" % (aj["ox"], aj["oy"], aj["dist"], aj["escala"]))
        for h in self.hs:
            if A is not None:
                try:
                    ov.setOverlayTransformAbsolute(h, vr.TrackingUniverseStanding, m)
                except Exception as e:
                    if "abs" not in self.ultimo:
                        log("setOverlayTransformAbsolute fallo:", repr(e)); self.ultimo["abs"] = 1
            else:
                ov.setOverlayTransformTrackedDeviceRelative(h, vr.k_unTrackedDeviceIndex_Hmd, m)
            ov.setOverlayWidthInMeters(h, ancho_total * (x1 - x0) / OW)
            ov.setOverlayAlpha(h, aj["opac"])
            try:
                ov.setOverlayTexelAspect(h, aj["aspecto"])
            except Exception as e:
                if "ta" not in self.ultimo:
                    log("setOverlayTexelAspect no disponible:", repr(e)); self.ultimo["ta"] = 1

    def visible(self, v):
        if self.ultimo.get("v") == v:
            return
        self.ultimo["v"] = v
        for h in self.hs:
            (self.ov.showOverlay if v else self.ov.hideOverlay)(h)

    def enviar(self, rgba, voltear=True):
        """Devuelve True si SteamVR acepto la imagen. Si falla, no se detiene: lo anota y reintenta."""
        try:
            if self.gl:
                es_dx = isinstance(self.gl, ContextoD3D11)
                if es_dx:      # Direct3D empieza arriba, OpenGL abajo: "voltear" se mantiene con el mismo significado para el usuario
                    self.gl.subir(rgba if voltear else rgba[::-1])
                else:
                    self.gl.subir(np.ascontiguousarray(rgba[::-1] if voltear else rgba))
                if self.textura is None or self.textura.handle != self.gl.tex:
                    self.textura = self.vr.Texture_t()
                    self.textura.handle = self.gl.tex
                    self.textura.eType = self.vr.TextureType_DirectX if es_dx else self.vr.TextureType_OpenGL
                    self.textura.eColorSpace = self.vr.ColorSpace_Auto
                self.ov.setOverlayTexture(self.hs[0], self.textura)
            else:
                self.k += 1
                i = self.k % 2
                nuevo, viejo = self.hs[i], self.hs[1 - i]
                ruta = os.path.join(AQUI, "overlay_tmp_%d.png" % (self.k % 8))     # nombres rotativos
                cv2.imwrite(ruta, cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 0])
                self.ov.setOverlaySortOrder(nuevo, 2); self.ov.setOverlaySortOrder(viejo, 1)
                self.ov.setOverlayFromFile(nuevo, ruta)
            if self.fallos:
                log("Envio recuperado tras %d fallos seguidos (t=%.1f s)" % (self.fallos, time.time() - self.t0))
            self.fallos = 0
            return True
        except Exception as e:
            self.fallos += 1; self.total_fallos += 1
            if self.fallos <= 3 or self.fallos % 100 == 0:
                log("Envio de imagen fallo #%d (t=%.1f s): %r" % (self.fallos, time.time() - self.t0, e))
            if self.fallos == 30 and not self.gl:
                log("Recreando las capas...")
                self.recrear()
            return False

    def recrear(self):
        for h in self.hs:
            try:
                self.ov.destroyOverlay(h)
            except Exception:
                pass
        self.hs = [self._crear(i) for i in range(1 if self.gl else 2)]
        self.ultimo = {}

    def cerrar(self):
        for h in self.hs:
            try:
                self.ov.destroyOverlay(h)
            except Exception:
                pass
        if self.gl:
            self.gl.cerrar()

class HiloEnvio:
    """Envia la imagen a SteamVR desde un hilo propio: el bucle principal no espera al envio y ya puede preparar la
    siguiente imagen. Con 'fundido': nada mas llegar una imagen se envia la mezcla con la anterior y, medio periodo de
    la camara despues, la imagen entera. Asi las manos se mueven en 60 pasos por segundo aunque las camaras den 30,
    sea cual sea el tiempo de proceso (antes solo funcionaba si cada imagen se preparaba en menos de 15 ms)."""
    def __init__(self, capa, app):
        self.capa, self.app = capa, app
        self.cv = threading.Condition(); self.item = None; self.seq = 0; self.fin = False
        self.t_ult = None
        # solo Direct3D 11 se puede usar desde otro hilo; con OpenGL (atado al hilo principal) o por archivo, se envia
        # directamente, como antes, y sin fundido
        self.directo = not isinstance(capa.gl, ContextoD3D11)
        self.h = None
        if not self.directo:
            self.h = threading.Thread(target=self._bucle, name="envio", daemon=True); self.h.start()

    def poner(self, out, voltear, prev, periodo):
        if self.directo:
            self._mandar(out, voltear); return
        with self.cv:
            self.seq += 1; self.item = (self.seq, out, voltear, prev, periodo); self.cv.notify()

    def parar(self):
        with self.cv:
            self.fin = True; self.cv.notify()
        if self.h is not None:
            self.h.join(1.0)

    def _mandar(self, img, voltear):
        t = time.time()
        self.capa.enviar(img, voltear)
        te = time.time(); a = self.app
        a.tiempos["envio"] = a.tiempos.get("envio", 0.0) + te - t      # (estadistica: no hace falta cerrojo)
        if self.t_ult is not None:
            a.intervalos.append(te - self.t_ult)                  # regularidad de los envios
        self.t_ult = te

    def _bucle(self):
        hecho = 0
        while True:
            with self.cv:
                while not self.fin and (self.item is None or self.item[0] == hecho):
                    self.cv.wait()
                if self.fin:
                    return
                seq, out, voltear, prev, periodo = self.item; hecho = seq
            try:
                if prev is None:
                    self._mandar(out, voltear); continue
                t1 = time.time()
                self._mandar(cv2.addWeighted(prev, 0.5, out, 0.5, 0), voltear)
                with self.cv:                                   # medio periodo, salvo que llegue otra imagen antes
                    hasta = t1 + 0.5 * periodo
                    while not self.fin and self.item[0] == seq and time.time() < hasta:
                        self.cv.wait(max(0.0, hasta - time.time()))
                    nueva = self.item[0] != seq
                if not nueva:
                    self._mandar(out, voltear)
            except Exception as e:
                log("Hilo de envio: error (%r)" % (e,))
                time.sleep(0.01)

class AvisoVR:
    """Panel de avisos aparte de la imagen de las camaras: justo delante de ella, un poco por encima del centro de la vista,
    con letra de Windows y fondo oscuro. Solo se redibuja cuando cambia el mensaje (coste casi nulo)."""
    ANCHO_PX = 900
    def __init__(self, ov, vr, aj):
        from PIL import ImageFont
        self.ov, self.vr = ov, vr
        def fuente(nombres, tam):
            for n in nombres:
                try:
                    return ImageFont.truetype(n, tam)
                except Exception:
                    pass
            return ImageFont.load_default(tam)
        self.f_tit = fuente(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 38)
        self.f_txt = fuente(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 30)
        self.h = ov.createOverlay("vrrealhands.avisos", "VR Real Hands - avisos")
        ov.setOverlaySortOrder(self.h, 10)                   # siempre por encima de la imagen de las camaras
        m = vr.HmdMatrix34_t()
        m.m[0][0] = 1; m.m[1][1] = 1; m.m[2][2] = 1
        # SteamVR dibuja encima la capa mas cercana: el panel tiene que quedar justo por delante de la imagen de las
        # camaras (aunque se pida mas lejos). El tamano se escala con la distancia: siempre ocupa el mismo angulo.
        d = min(float(aj.get("aviso_dist", 1.2)), float(aj.get("dist", 0.48)) - 0.06)
        m.m[1][3] = float(aj.get("aviso_alto", 0.12)) * d / 1.2; m.m[2][3] = -d
        ov.setOverlayTransformTrackedDeviceRelative(self.h, vr.k_unTrackedDeviceIndex_Hmd, m)
        ov.setOverlayWidthInMeters(self.h, 0.50 * d / 1.2)  # ~24 grados de ancho, sea cual sea la distancia
        ov.hideOverlay(self.h)
        self.clave = None; self.buf = None
        from concurrent.futures import ThreadPoolExecutor
        self.hilo = ThreadPoolExecutor(max_workers=1); self.trabajo = None; self.error = None

    def _dibujar(self, titulo, lineas, color, prog):
        from PIL import Image, ImageDraw
        W = self.ANCHO_PX; pad = 34
        ims = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
        def ancho(t, f): return ims.textlength(t, font=f)
        def partir(t, f):                                  # corta lineas largas por palabras
            pal = t.split(); res = []; act = ""
            for w in pal:
                prueba = (act + " " + w).strip()
                if act and ancho(prueba, f) > W - 2 * pad - 14:
                    res.append(act); act = w
                else:
                    act = prueba
            return res + [act] if act else res
        filas = []
        if titulo: filas += [(t, self.f_tit, color) for t in partir(titulo, self.f_tit)]
        for l in lineas:
            l = re.sub(r" {2,}", "  ·  ", l.strip())           # separa los grupos con un punto
            filas += [(t, self.f_txt, (235, 235, 240, 255)) for t in partir(l, self.f_txt)]
        alto = pad * 2 + sum(52 if f is self.f_tit else 42 for _, f, _ in filas) + (34 if prog is not None else 0)
        img = Image.new("RGBA", (W, alto), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        dr.rounded_rectangle((0, 0, W - 1, alto - 1), radius=28, fill=(18, 20, 26, 205), outline=(255, 255, 255, 40), width=2)
        dr.rounded_rectangle((12, 18, 19, alto - 19), radius=4, fill=color)       # franja de color a la izquierda
        y = pad - 4
        for t, f, c in filas:
            dr.text((W / 2, y), t, font=f, fill=c, anchor="ma")
            y += 52 if f is self.f_tit else 42
        if prog is not None:
            x0, x1 = pad + 20, W - pad - 20; y += 10
            dr.rounded_rectangle((x0, y, x1, y + 12), radius=6, fill=(255, 255, 255, 45))
            if prog > 0:
                dr.rounded_rectangle((x0, y, x0 + max(12, int((x1 - x0) * min(1.0, prog))), y + 12), radius=6, fill=color)
        return np.array(img, np.uint8)                       # copia escribible (la necesita setOverlayRaw)

    def mostrar(self, titulo=None, lineas=(), color=(255, 205, 60, 255), prog=None):
        """titulo=None oculta el panel. Llamarlo en cada imagen: solo trabaja si el mensaje cambia."""
        clave = None if titulo is None else (titulo, tuple(lineas), tuple(color), None if prog is None else round(prog, 2))
        if clave == self.clave:
            return
        if self.error is not None:
            raise self.error
        if self.trabajo is not None and not self.trabajo.done():
            return                                            # aun dibujando el anterior: se reintenta en la siguiente imagen
        self.clave = clave
        if clave is None:
            self.ov.hideOverlay(self.h); return
        self.trabajo = self.hilo.submit(self._subir, titulo, list(lineas), tuple(color), prog)

    def _subir(self, titulo, lineas, color, prog):
        try:
            a = self._dibujar(titulo, lineas, color, prog)
            self.buf = a                                      # que no se libere mientras SteamVR lo copia
            self.ov.setOverlayRaw(self.h, ctypes.c_char.from_buffer(a), a.shape[1], a.shape[0], 4)
            if self.clave is not None:
                self.ov.showOverlay(self.h)
        except Exception as e:
            self.error = e

    def cerrar(self):
        try:
            self.hilo.shutdown(wait=True)
            self.ov.destroyOverlay(self.h)
        except Exception:
            pass

class Anclaje:
    """Lee donde estan las gafas en el espacio de SteamVR (de la propia imagen de la camara o, si no, de SteamVR)."""
    def __init__(self):
        import openvr
        self.vr = openvr; self.sys = openvr.VRSystem()
        self.H = None; self.t_mala = None; self.perdido = False; self.fuente = None

    @staticmethod
    def _de_pose(p):
        try:
            if not p.bPoseIsValid:
                return None
            a = np.eye(4)
            a[:3, :] = np.array([[p.mDeviceToAbsoluteTracking.m[r][c] for c in range(4)] for r in range(3)])
            if not np.all(np.isfinite(a)) or abs(np.linalg.det(a[:3, :3]) - 1) > 0.1:
                return None
            return a
        except Exception:
            return None

    def _sistema(self):
        vr = self.vr
        try:
            try:
                poses = (vr.TrackedDevicePose_t * vr.k_unMaxTrackedDeviceCount)()
                self.sys.getDeviceToAbsoluteTrackingPose(vr.TrackingUniverseStanding, 0.0, poses)
            except TypeError:
                poses = self.sys.getDeviceToAbsoluteTrackingPose(vr.TrackingUniverseStanding, 0.0)
            return self._de_pose(poses[vr.k_unTrackedDeviceIndex_Hmd])
        except Exception as e:
            if self.fuente != "error":
                log("No se pudo leer la posicion de las gafas desde SteamVR:", repr(e)); self.fuente = "error"
            return None

    def leer(self, header, ahora, H_externa=None):
        """Devuelve (matriz 4x4 de las gafas, es_valida, acaba_de_recuperarse).
        H_externa: posicion de la cabeza cuando se tomo la imagen (historial de la camara); si no hay, la actual."""
        H = H_externa; fuente = "historial (posicion al tomar la imagen)"
        if H is None:
            H = self._sistema(); fuente = "SteamVR (posicion actual)"
        if fuente != self.fuente and H is not None:
            self.fuente = fuente; log("Posicion de las gafas leida de:", fuente)
        if H is None:
            if self.t_mala is None:
                self.t_mala = ahora
            if ahora - self.t_mala > 1.0:
                self.perdido = True
            return self.H, False, False
        recup = self.perdido
        self.t_mala = None; self.perdido = False; self.H = H
        return H, True, recup

def inversa_rigida(H):
    I = np.eye(4); I[:3, :3] = H[:3, :3].T; I[:3, 3] = -H[:3, :3].T @ H[:3, 3]
    return I

def plano_en_cabeza(aj):
    """Posicion del centro de la capa respecto a las gafas en el momento de fijarla."""
    T = np.eye(4); T[0, 3] = aj["ox"]; T[1, 3] = aj["oy"] + centro_y(aj["dist"]); T[2, 3] = -aj["dist"]
    return T


def ancho_capa(D):
    return 2 * D * np.tan(np.radians(HFOV_REF / 2))

# ---------------------------------------------------------------- vigilante de la grafica (solo NVIDIA)
import subprocess
_GPU = {"ultimo": None, "hilo": False}

def _consultar_gpu():
    """Pregunta a nvidia-smi (sin ventana y sin esperar a la consola). (usada_MB, total_MB) o None."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        campos = [c.strip() for c in r.stdout.strip().splitlines()[0].split(",")]
        def num(x):
            try: return float(x)
            except Exception: return float("nan")
        return tuple(num(c) for c in campos)          # (usada MB, total MB, uso %, temperatura C, consumo W)
    except Exception:
        return None

def _vigilar_gpu():
    while True:
        _GPU["ultimo"] = _consultar_gpu()
        time.sleep(5)

def memoria_gpu():
    """(usada_MB, total_MB) o None. Una vez arrancado el vigilante, devuelve el ultimo dato sin esperar nunca
    (antes la consulta se hacia en el bucle principal y lo podia parar hasta 3 s)."""
    if _GPU["hilo"]:
        return _GPU["ultimo"]
    return _consultar_gpu()

def iniciar_vigilante_gpu():
    if not _GPU["hilo"]:
        import threading
        _GPU["ultimo"] = _consultar_gpu(); _GPU["hilo"] = True
        threading.Thread(target=_vigilar_gpu, daemon=True).start()

MAX_FPS = 20.0          # limite de envios por segundo (cada envio carga una textura en SteamVR)
LIMITE_SUBIDA_MB = 1200 # si la memoria de la grafica sube mas de esto desde el arranque, el programa se cierra solo

# ---------------------------------------------------------------- programa principal
# ---------------------------------------------------------------- ventana de controles (en el monitor, fuera del visor)
class Panel:
    """Ventana de controles (en el monitor, fuera del visor): todo a la vista en tres columnas, negro tipo carbono y verde."""
    NEGRO = "#0a0b0c"; PANEL = "#121416"; CAMPO = "#1c1f22"; LINEA = "#2a2e33"
    TEXTO = "#e8eaec"; TENUE = "#8b939b"; VERDE = "#2ee66b"; VERDE_OSC = "#1a7f3d"

    def __init__(self, aj, acciones):
        import tkinter as tk
        from tkinter import ttk
        self.tk = tk; self.aj = aj
        self.root = tk.Tk()
        self.root.title("VR Real Hands")
        self.root.configure(bg=self.NEGRO)
        try:
            alto = min(860, self.root.winfo_screenheight() - 80)
            self.root.geometry("1280x%d" % alto); self.root.minsize(1180, 700)
        except Exception:
            pass
        self.escalas = {}; self.vars = {}; self.radios = {}
        self._estilo(ttk)
        N, P, C, TX, TN, V = self.NEGRO, self.PANEL, self.CAMPO, self.TEXTO, self.TENUE, self.VERDE

        # ---- cabecera con textura de fibra de carbono
        cab = tk.Canvas(self.root, height=70, bg=N, highlightthickness=0); cab.pack(fill="x")
        self._carbono = self._textura_carbono(tk)
        if self._carbono is not None:
            for x in range(0, 2600, 256):
                cab.create_image(x, 0, image=self._carbono, anchor="nw")
        cab.create_rectangle(0, 66, 4000, 70, fill=V, outline="")
        cab.create_polygon(0, 0, 14, 0, 0, 66, fill=V, outline="")
        cab.create_text(30, 22, text="VR REAL HANDS", anchor="w", fill=V, font=("Segoe UI", 20, "bold italic"))
        cab.create_text(32, 50, text=tr("Tus manos y tu volante reales dentro del simulador"), anchor="w", fill=TN, font=("Segoe UI", 9))
        self.rend_txt = tk.StringVar(value="")
        self._cab = cab; self._id_rend = cab.create_text(1240, 34, text="", anchor="e", fill=TX, font=("Consolas", 11, "bold"))
        cab.bind("<Configure>", lambda e: cab.coords(self._id_rend, e.width - 20, 34))

        self.estado = tk.StringVar(value=tr("Arrancando..."))
        tk.Label(self.root, textvariable=self.estado, bg=N, fg=V, anchor="w", font=("Segoe UI", 10, "bold"),
                 padx=16, pady=6).pack(fill="x")

        # ---- barra de abajo
        barra = tk.Frame(self.root, bg=N, padx=14, pady=10); barra.pack(side="bottom", fill="x")
        ttk.Button(barra, text=tr("GUARDAR AJUSTES"), style="Verde.TButton", command=acciones["guardar"]).pack(side="left")
        ttk.Button(barra, text=tr("Restablecer"), command=acciones["reset"]).pack(side="left", padx=8)
        ttk.Button(barra, text=tr("Salir"), command=acciones["salir"]).pack(side="right")
        tk.Label(barra, text=tr("Ctrl+Alt + flechas / RePag / AvPag tambien mueven la imagen dentro del juego"),
                 bg=N, fg=TN, font=("Segoe UI", 8)).pack(side="right", padx=16)

        # cuerpo con barra de desplazamiento: si la pantalla es baja, nada queda escondido por abajo
        lienzo = tk.Canvas(self.root, bg=N, highlightthickness=0)
        barra_v = ttk.Scrollbar(self.root, orient="vertical", command=lienzo.yview)
        lienzo.configure(yscrollcommand=barra_v.set)
        barra_v.pack(side="right", fill="y"); lienzo.pack(fill="both", expand=True)
        cuerpo = tk.Frame(lienzo, bg=N, padx=8)
        id_cuerpo = lienzo.create_window(0, 0, window=cuerpo, anchor="nw")
        cuerpo.bind("<Configure>", lambda e: lienzo.configure(scrollregion=lienzo.bbox("all")))
        lienzo.bind("<Configure>", lambda e: lienzo.itemconfigure(id_cuerpo, width=e.width))

        def rueda(e):
            if cuerpo.winfo_height() > lienzo.winfo_height():
                lienzo.yview_scroll(int(-e.delta / 120) * 3, "units")
        self.root.bind_all("<MouseWheel>", rueda)
        cols = []
        for k in range(3):
            c = tk.Frame(cuerpo, bg=N); c.grid(row=0, column=k, sticky="nsew", padx=6)
            cuerpo.grid_columnconfigure(k, weight=1, uniform="col"); cols.append(c)
        cuerpo.grid_rowconfigure(0, weight=1)

        def seccion(col, titulo):
            marco = tk.Frame(cols[col], bg=P, padx=12, pady=8); marco.pack(fill="x", pady=(0, 10))
            cabeza = tk.Frame(marco, bg=P); cabeza.pack(fill="x")
            tk.Frame(cabeza, bg=V, width=4, height=16).pack(side="left", padx=(0, 8))
            tk.Label(cabeza, text=titulo.upper(), bg=P, fg=TX, font=("Segoe UI", 10, "bold")).pack(side="left")
            tk.Frame(marco, bg=self.LINEA, height=1).pack(fill="x", pady=(6, 6))
            return marco

        def nota(padre, texto):
            tk.Label(padre, text=texto, bg=P, fg=TN, font=("Segoe UI", 8), wraplength=370, justify="left").pack(anchor="w", pady=(2, 2))

        def deslizador(padre, texto, clave, a, b, paso):
            fila = tk.Frame(padre, bg=P); fila.pack(fill="x", pady=1)
            tk.Label(fila, text=texto, bg=P, fg=TX, font=("Segoe UI", 9), width=24, anchor="w").pack(side="left")
            dec = 0 if paso >= 1 else (1 if paso >= 0.1 else (2 if paso >= 0.01 else 3))
            valor = tk.StringVar(value=("%%.%df" % dec) % float(self.aj[clave]))
            tk.Label(fila, textvariable=valor, bg=P, fg=V, font=("Consolas", 9, "bold"), width=6, anchor="e").pack(side="right")
            var = tk.DoubleVar(value=float(self.aj[clave]))
            def mover(v, k=clave, p=paso, var=var, valor=valor, d=dec):
                x = round(float(v) / p) * p
                valor.set(("%%.%df" % d) % x)
                self._cambio(k, x, p)
            e = ttk.Scale(fila, from_=a, to=b, orient="horizontal", variable=var, command=mover, style="Verde.Horizontal.TScale")
            e.pack(side="left", fill="x", expand=True, padx=(4, 6))
            self.escalas[clave] = (var, paso, valor, dec)

        def casilla(padre, texto, clave):
            var = tk.BooleanVar(value=bool(self.aj[clave]))
            ttk.Checkbutton(padre, text=texto, variable=var, style="Verde.TCheckbutton",
                            command=lambda k=clave, v=var: self.aj.__setitem__(k, v.get())).pack(anchor="w", pady=1)
            self.vars[clave] = var

        def opciones(padre, texto, clave, valores, tipo=str):
            fila = tk.Frame(padre, bg=P); fila.pack(fill="x", pady=3)
            if texto:
                tk.Label(fila, text=texto, bg=P, fg=TX, font=("Segoe UI", 9), width=24, anchor="w").pack(side="left")
            var = (tk.IntVar if tipo is int else tk.DoubleVar if tipo is float else tk.StringVar)(value=tipo(self.aj[clave]))
            for v, t in valores:
                tk.Radiobutton(fila, text=t, value=v, variable=var, indicatoron=0, bg=C, fg=TX, selectcolor=self.VERDE_OSC,
                               activebackground=self.LINEA, activeforeground=TX, relief="flat", bd=0, padx=8, pady=2,
                               font=("Segoe UI", 9), command=lambda k=clave, x=var: self.aj.__setitem__(k, x.get())).pack(side="left", padx=(0, 4))
            self.radios[clave] = (var, tipo)

        # ======== columna 1: modo, fijar y boton, posicion
        g = seccion(0, tr("Modo"))
        var = tk.StringVar(value=self.aj["modo"]); self.radios["modo"] = (var, str)
        for v, t, d in (("normal", tr("CAMARA CON RECORTE"), tr("La imagen de las camaras dentro de la zona del recorte.")),
                        ("manos", tr("CAMARAS Y VOLANTE"), tr("Solo tus manos, antebrazos y el volante. Calibra el volante una vez."))):
            tk.Radiobutton(g, text=t, value=v, variable=var, indicatoron=0, bg=C, fg=TX, selectcolor=self.VERDE_OSC,
                           activebackground=self.LINEA, activeforeground=TX, relief="flat", bd=0, pady=7,
                           font=("Segoe UI", 10, "bold"), command=lambda x=var: self.aj.__setitem__("modo", x.get())).pack(fill="x", pady=(4, 0))
            nota(g, d)
        g = seccion(0, tr("Fijar y volante"))
        fila = tk.Frame(g, bg=P); fila.pack(fill="x", pady=(0, 4))
        ttk.Button(fila, text=tr("FIJAR IMAGEN AQUI"), style="Verde.TButton", command=acciones["fijar"]).pack(side="left")
        ttk.Button(fila, text=tr("Calibrar volante con las gafas"), command=acciones["cal_deslizar"]).pack(side="left", padx=8)
        fila = tk.Frame(g, bg=P); fila.pack(fill="x", pady=2)
        tk.Label(fila, text=tr("Boton:"), bg=P, fg=TX, font=("Segoe UI", 9)).pack(side="left")
        self.boton_txt = tk.StringVar(value=texto_boton(self.aj.get("boton_fijar")))
        tk.Label(fila, textvariable=self.boton_txt, bg=P, fg=V, font=("Segoe UI", 9, "bold")).pack(side="left", padx=6)
        ttk.Button(fila, text=tr("Quitar"), command=acciones["quitar_boton"]).pack(side="right")
        ttk.Button(fila, text=tr("Asignar..."), command=acciones["asignar"]).pack(side="right", padx=6)
        nota(g, tr("Usa el boton de centrar la vista del juego: cada pulsacion fija la imagen. 'Calibrar volante con las gafas': con el volante RECTO, apoya la muesca de la nariz de las gafas en el aro a las 9 y deslizala despacio por arriba hasta las 3 y vuelta (12 s). Pitido al empezar; dos pitidos = terminado. Mide la posicion, la inclinacion y el tamano del aro."))
        casilla(g, tr("Mostrar la imagen en el visor"), "visible")
        g = seccion(0, tr("Posicion"))
        deslizador(g, tr("Izquierda / derecha (m)"), "ox", -0.6, 0.6, 0.005)
        deslizador(g, tr("Abajo / arriba (m)"), "oy", -0.6, 0.6, 0.005)
        deslizador(g, tr("Tamano"), "escala", 0.3, 3.0, 0.01)
        deslizador(g, tr("Distancia (m)"), "dist", 0.25, 1.5, 0.01)
        deslizador(g, tr("Proporcion"), "aspecto", 0.2, 4.0, 0.01)
        casilla(g, tr("Patron de prueba (circulo y cuadrado)"), "patron")

        # ======== columna 2: recorte e imagen
        g = seccion(1, tr("Recorte"))
        opciones(g, tr("Forma"), "forma", (("elipse", tr("Elipse")), ("rectangulo", tr("Rectangulo")), ("dibujada", tr("Dibujada"))))
        deslizador(g, tr("Centro izquierda / derecha"), "crop_cx", 0.0, 1.0, 0.01)
        deslizador(g, tr("Centro arriba / abajo"), "crop_cy", 0.0, 1.0, 0.01)
        deslizador(g, tr("Ancho"), "crop_w", 0.05, 1.2, 0.01)
        deslizador(g, tr("Alto"), "crop_h", 0.05, 1.2, 0.01)
        deslizador(g, tr("Suavizado del borde"), "suave", 0.02, 1.0, 0.01)
        fila = tk.Frame(g, bg=P); fila.pack(fill="x", pady=(4, 0))
        ttk.Button(fila, text=tr("Dibujar recorte..."), command=acciones["dibujar"]).pack(side="left")
        ttk.Button(fila, text=tr("Borrar dibujo"), command=acciones["borrar_dibujo"]).pack(side="left", padx=8)
        casilla(g, tr("Suavizar el dibujo (curva natural)"), "suavizar_dibujo")
        casilla(g, tr("Camaras y volante: nada fuera de esta zona"), "limitar_zona")
        g = seccion(1, tr("Imagen"))
        deslizador(g, tr("Opacidad"), "opac", 0.05, 1.0, 0.01)
        deslizador(g, tr("Brillo automatico: nivel"), "brillo_obj", 30, 160, 1)
        deslizador(g, tr("Brillo manual"), "gain", 0.2, 6.0, 0.05)
        deslizador(g, tr("Nitidez"), "nitidez", 0.0, 2.0, 0.05)
        deslizador(g, tr("Blancos (menos: no deslumbra)"), "blancos", 0.55, 1.0, 0.01)
        deslizador(g, tr("Tono de piel en lo claro"), "tono_piel", 0.0, 2.0, 0.05)
        deslizador(g, tr("Limpieza de grano"), "ruido", 0.0, 0.85, 0.05)
        fila = tk.Frame(g, bg=P); fila.pack(fill="x")
        for clave, t in (("auto", tr("Brillo automatico")), ("clahe", tr("Contraste local"))):
            var = tk.BooleanVar(value=bool(self.aj[clave]))
            ttk.Checkbutton(fila, text=t, variable=var, style="Verde.TCheckbutton",
                            command=lambda k=clave, v=var: self.aj.__setitem__(k, v.get())).pack(side="left", padx=(0, 14))
            self.vars[clave] = var
        opciones(g, tr("Resolucion (al reabrir)"), "resolucion", ((1.0, tr("Normal")), (1.5, tr("Alta")), (2.0, tr("Muy alta"))), float)
        casilla(g, tr("Procesar la imagen con la tarjeta grafica (menos procesador)"), "gpu")

        # ======== columna 3: volante y avanzado
        g = seccion(2, tr("Volante  (modo camaras y volante)"))
        fila = tk.Frame(g, bg=P); fila.pack(fill="x", pady=(0, 4))
        ttk.Button(fila, text=tr("Calibrar con las gafas (3 puntos)"), command=acciones["cal_gafas"]).pack(side="left")
        ttk.Button(fila, text=tr("Solo arriba (1 punto)"), command=acciones["cal_gafas1"]).pack(side="left", padx=8)
        deslizador(g, tr("Diametro real (cinta metrica)"), "vol_diam_real", 0.0, 40.0, 0.5)
        deslizador(g, tr("Diametro del aro (cm)"), "vol_diam", 20, 40, 0.5)
        deslizador(g, tr("Giro de tope a tope (grados)"), "vol_grados", 180, 1080, 10)
        deslizador(g, tr("Inclinacion (+ = vertical)"), "vol_incl", -30, 30, 1)
        deslizador(g, tr("Mas cerca / lejos (cm)"), "vol_adelante", -10, 10, 0.5)
        deslizador(g, tr("Mas abajo / arriba (cm)"), "vol_altura", -10, 10, 0.5)
        casilla(g, tr("Invertir el sentido de giro"), "vol_invertir")
        casilla(g, tr("Bloquear inclinacion (calibrar solo mueve la posicion)"), "vol_bloq_incl")
        casilla(g, tr("Prueba de escala: cuadricula de 10 cm sobre el aro"), "ver_regla")
        casilla(g, tr("Ocultar lo que se ve por encima del aro (y el hueco de arriba)"), "ocultar_fondo")
        deslizador(g, tr("Ocultar desde (cm sobre el centro)"), "aro_desde", -10, 15, 0.5)
        deslizador(g, tr("Hueco por encima de (cm)"), "aro_radios", 0, 12, 0.5)
        deslizador(g, tr("Borde sobre el aro (cm)"), "aro_margen", -2.5, 4, 0.25)
        deslizador(g, tr("Borde dentro del aro (cm)"), "aro_margen_dentro", -2.5, 4, 0.25)
        opciones(g, tr("Deteccion de manos"), "deteccion", (("normal", tr("Normal")), ("ligera", tr("Ligera (PC justo)"))), str)
        casilla(g, tr("Guardar capturas para analizar (diagnostico)"), "capturas_diag")
        g = seccion(2, tr("Volante 3D escaneado"))
        casilla(g, tr("Usar mi volante 3D en lugar de la imagen del volante"), "vol_modelo")
        fila = tk.Frame(g, bg=P); fila.pack(fill="x", pady=2)
        ttk.Button(fila, text=tr("Elegir modelo (.glb)..."), command=acciones["modelo"]).pack(side="left")
        self.modelo_txt = tk.StringVar(value="")
        tk.Label(fila, textvariable=self.modelo_txt, bg=P, fg=V, font=("Segoe UI", 9, "bold")).pack(side="left", padx=8)
        deslizador(g, tr("Tamano del modelo"), "vol_modelo_escala", 0.6, 1.6, 0.01)
        deslizador(g, tr("Brillo del modelo"), "vol_modelo_brillo", 0.3, 5.0, 0.05)
        deslizador(g, tr("Camara <-> modelo"), "vol_modelo_mezcla", 0.0, 1.0, 0.05)
        deslizador(g, tr("Quitar por detras del aro (cm)"), "vol_modelo_corte", 0.0, 20.0, 0.5)
        deslizador(g, tr("Girar el modelo (grados)"), "vol_modelo_giro", -180, 180, 1)
        casilla(g, tr("Darle la vuelta (si se ve la parte de atras)"), "vol_modelo_voltear")
        nota(g, tr("Camara <-> modelo: 0 = la imagen de la camara, 1 = el modelo, 0,5 = el modelo con la luz y las sombras de la camara. "
                "Necesita el volante calibrado. Las manos de la camara se ven por encima del modelo, que gira con tu volante. "
                "Coloca el modelo con 'Mas cerca / lejos' y 'Mas abajo / arriba' de la seccion Volante."))
        g = seccion(1, tr("Avanzado"))
        deslizador(g, tr("Retraso de la camara (ms)"), "retraso", 0, 200, 1)
        casilla(g, tr("Medir el retraso automaticamente"), "retraso_auto")
        deslizador(g, tr("Imagenes por segundo"), "fps_envio", 3, 30, 1)
        casilla(g, tr("Imagen fija en el cockpit (si no, pegada a las gafas)"), "anclado")
        casilla(g, tr("Completar los bordes con la otra camara"), "rellenar")
        casilla(g, tr("Fundido suave entre imagenes (mas fluido)"), "fundido")
        casilla(g, tr("Voltear en vertical (si sale boca abajo)"), "voltear")
        casilla(g, tr("Intercambiar ojo izquierdo y derecho"), "intercambiar")
        opciones(g, "Idioma / Language", "idioma", (("auto", "Auto"), ("es", "Espanol"), ("en", "English")))
        opciones(g, tr("Camaras"), "mono", ((0, tr("Las dos")), (1, tr("Izquierda")), (2, tr("Derecha"))), int)

        self._nombre_modelo()
        self.root.protocol("WM_DELETE_WINDOW", acciones["salir"])

    def _textura_carbono(self, tk):
        """Fibra de carbono (sarga 2x2) generada al vuelo: 256x70 px, sin archivos de imagen."""
        try:
            import base64
            y, x = np.mgrid[0:70, 0:256]
            celda = 8
            cx = (x // celda); cy = (y // celda)
            dirx = ((cx + cy) // 2) % 2 == 0                  # trama y urdimbre alternas en diagonal
            fx = (x % celda) / celda; fy = (y % celda) / celda
            brillo = np.where(dirx, np.sin(np.pi * fy), np.sin(np.pi * fx))
            v = 16 + 22 * brillo ** 1.5 + 6 * np.where(dirx, np.sin(np.pi * fx), np.sin(np.pi * fy))
            img = np.clip(np.stack([v, v * 1.02, v * 1.05], -1), 0, 255).astype(np.uint8)
            ok, png = cv2.imencode(".png", img[:, :, ::-1])
            return tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode("ascii")) if ok else None
        except Exception:
            return None

    def _estilo(self, ttk):
        N, P, C, L, TX, TN, V, VO = self.NEGRO, self.PANEL, self.CAMPO, self.LINEA, self.TEXTO, self.TENUE, self.VERDE, self.VERDE_OSC
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure(".", background=P, foreground=TX, fieldbackground=C, bordercolor=L, lightcolor=P, darkcolor=P,
                     font=("Segoe UI", 9))
        st.configure("TButton", background=C, foreground=TX, padding=(12, 5), borderwidth=0, focusthickness=0)
        st.map("TButton", background=[("active", L)])
        st.configure("Verde.TButton", background=V, foreground="#06120a", font=("Segoe UI", 9, "bold"))
        st.map("Verde.TButton", background=[("active", "#5cf08c")])
        st.configure("Verde.TCheckbutton", background=P, foreground=TX, indicatorbackground=C, indicatorcolor=C,
                     indicatorrelief="flat", indicatormargin=(0, 0, 6, 0))
        st.map("Verde.TCheckbutton", background=[("active", P)], indicatorcolor=[("selected", V)],
               indicatorbackground=[("selected", V)])
        st.configure("Verde.Horizontal.TScale", background=V, troughcolor=C, bordercolor=P, lightcolor=V, darkcolor=VO,
                     sliderthickness=12, gripcount=0)
        st.map("Verde.Horizontal.TScale", background=[("active", "#5cf08c")])

    def _cambio(self, clave, v, paso):
        v = float(v)
        if abs(v - float(self.aj[clave])) > paso * 0.51:   # solo si lo ha movido la persona
            self.aj[clave] = v

    def rendimiento(self, fps, ms, fallos):
        t = tr("%.0f FPS   %.0f ms") % (fps, ms) + (tr("   %d fallos") % fallos if fallos else "")
        try:
            self._cab.itemconfigure(self._id_rend, text=t)
        except Exception:
            pass

    def refrescar(self):
        for clave, (var, paso, valor, dec) in self.escalas.items():
            if abs(float(var.get()) - float(self.aj[clave])) > paso * 0.51:
                var.set(float(self.aj[clave]))
                valor.set(("%%.%df" % dec) % float(self.aj[clave]))
        for clave, var in self.vars.items():
            if var.get() != bool(self.aj[clave]):
                var.set(bool(self.aj[clave]))
        for clave, (var, tipo) in self.radios.items():
            try:
                if var.get() != tipo(self.aj[clave]):
                    var.set(tipo(self.aj[clave]))
            except Exception:
                pass
        self.boton_txt.set(texto_boton(self.aj.get("boton_fijar")))
        self._nombre_modelo()

    def _nombre_modelo(self):
        import os as _os
        r = self.aj.get("vol_modelo_ruta") or ""
        self.modelo_txt.set(_os.path.basename(r)[:34] if r else tr("(el .glb que haya en la carpeta)"))


class App:
    def __init__(self):
        prueba.APP_TIPO = "VRApplication_Overlay"
        self.aj = cargar_ajustes(); self.aj["ver_regla"] = False
        # OpenCV reparte cada operacion entre todos los nucleos: con imagenes tan pequenas cuesta mas repartir que
        # calcular, y sus hilos se quedan girando y le quitan procesador al juego. Medido con capturas reales: el fondo
        # pasa de 17,2 a 15,5 ms. Las dos camaras ya van en paralelo por su cuenta. (Con la imagen en el procesador, sin
        # grafica, si compensa repartir: se vuelve a dejar como estaba si la grafica falla.)
        self.cv_hilos = cv2.getNumThreads()
        if self.aj.get("gpu", True):
            cv2.setNumThreads(1)
        self.fin = False
        log("=== VR Real Hands (ligera). Ajustes:", self.aj)
        self.cam = abrir_camara()
        antes = memoria_gpu()
        self.capa = Capa()
        try:
            self.aviso = AvisoVR(self.capa.ov, self.capa.vr, self.aj)
        except Exception as e:
            self.aviso = None
            log("Panel de avisos no disponible (%r): los avisos se pintan sobre la imagen." % (e,))
        self._aviso_frame = None
        self.rend = Render(); self.T = Teclas()
        self.m3d = None; self.r3d = None
        self.masc_prev = {}; self.V_mundo = None; self.vol3d_usado = None; self.intervalos = []
        self.envio = HiloEnvio(self.capa, self); self.out_prev = None; self.t_out_prev = 0.0; self.periodo_cam = 1.0 / 30.0; self.proc_ema = 0.0; self.tiempos = {}
        self.g0 = memoria_gpu(); log("Grafica al arrancar (usada MB, total MB, uso %, temperatura C, consumo W):", self.g0)
        iniciar_vigilante_gpu()
        if antes and self.g0:
            log("Memoria que ha ocupado la capa al crearse: %+.0f MB (antes %.0f, despues %.0f)" % (self.g0[0] - antes[0], antes[0], self.g0[0]))
        self.t_gpu = time.time(); self.t_envio = 0.0
        self.t_inicio = time.time(); self.hud_hasta = 0.0; self.t_prev = time.time()
        self.t_stat = time.time(); self.n = 0; self.acum = 0.0
        self.prev = dict(self.aj)
        self.region = REGION_COMPLETA
        self.anc = Anclaje(); self.H_fix = None; self.pedir_fijar = False
        self.boton = BotonExterno(); self.asignando = None; self.prev_boton = False
        self.volante = LectorVolante()
        self.panel = None
        try:
            self.panel = Panel(self.aj, dict(asignar=self.asignar_boton, quitar_boton=self.quitar_boton, dibujar=self.dibujar_recorte, borrar_dibujo=self.borrar_dibujo, fijar=self.pedir, guardar=self.guardar, reset=self.reset, salir=self.salir, modelo=self.elegir_modelo, cal_gafas=self.pedir_cal_gafas, cal_deslizar=self.pedir_cal_deslizar, cal_gafas1=self.pedir_cal_gafas1))
            self.panel.estado.set(tr("Listo. Ponte las gafas y pulsa 'Fijar la imagen aqui' (o tu boton) para colocar la imagen."))
        except Exception as e:
            log("No se pudo abrir la ventana de controles (solo funcionaran las teclas):", repr(e))

    def asignar_boton(self):
        self.asignando = dict(hasta=time.time() + 12, base=self.boton.instantanea())
        log("Asignacion de boton: pulsa ahora el boton del volante o una tecla (12 s).")
        if self.panel: self.panel.estado.set(tr("PULSA AHORA el boton del volante (o una tecla) durante 12 s..."))

    def quitar_boton(self):
        self.aj["boton_fijar"] = None; self.asignando = None
        log("Boton de fijar quitado.")
        if self.panel: self.panel.refrescar()

    def _pose_de_imagen(self, t0):
        cam = self.cam
        if not hasattr(cam, "pose_imagen"):
            return None
        aj = self.aj
        if aj.get("retraso_auto", True) and hasattr(cam, "estimar_retraso") and t0 - getattr(self, "t_est", 0.0) > 5.0:
            self.t_est = t0
            try:
                r = cam.estimar_retraso()
            except Exception as e:
                r = None; log("Retraso: no se pudo estimar (%r)" % (e,))
            if r is not None and r[1] < 0.75 and 0.0 < r[0] < 0.199:
                nuevo = 1000.0 * r[0]
                previo = getattr(self, "retraso_medido", None)
                self.medidas_retraso = (getattr(self, "medidas_retraso", []) + [nuevo])[-7:]
                self.retraso_medido = float(np.median(self.medidas_retraso))      # la mediana ignora las medidas sueltas raras
                if previo is None or abs(self.retraso_medido - getattr(self, "retraso_anotado", -99)) > 3:
                    self.retraso_anotado = self.retraso_medido
                    log("Retraso de la camara medido: %.0f ms (calidad %.2f; se usa %.0f ms)" % (nuevo, r[1], self.retraso_medido))
        ms = getattr(self, "retraso_medido", None) if aj.get("retraso_auto", True) else None
        if ms is None:
            ms = float(aj.get("retraso", 60.0))      # manual, o mientras no hay medida
        return cam.pose_imagen(ms / 1000.0)

    # ---------------- calibracion del volante apoyando las gafas en el aro (sin detectar manos)
    GAFAS_ABAJO = 0.045      # m: del centro de las gafas (entre los ojos) a la parte de abajo, donde va la nariz
    GAFAS_DELANTE = 0.030    # m: y hacia delante
    PASOS_GAFAS = [tr("Volante RECTO y sin girarlo; mueves solo las gafas. ARRIBA del aro (las 12): gafas encima, mirando hacia delante, con la muesca de la nariz tocando el aro"),
                   tr("LADO IZQUIERDO del aro (las 9), por fuera: gira las gafas y apoya la MISMA muesca de la nariz contra el aro"),
                   tr("LADO DERECHO del aro (las 3), por fuera: igual, la muesca de la nariz contra el aro")]

    def pedir_cal_gafas(self, espera=8.0, puntos=3):
        """Calibracion apoyando las gafas en el aro. 1 punto (arriba): centro y direccion. 3 puntos (12, 9 y 3):
        ademas la inclinacion real del volante y su tamano."""
        if self.H_fix is None:
            if self.panel: self.panel.estado.set(tr("Primero fija la imagen (boton FIJAR) con las gafas puestas."))
            return
        ahora = time.time()
        self.cal_gafas = {"puntos": puntos, "fase": 0, "ini": ahora + espera, "fin": ahora + espera + 25.0, "poses": [], "capt": []}
        log("Calibracion con las gafas en el aro (%d punto%s): pedida." % (puntos, "s" if puntos > 1 else ""))
        _pitido(880, 150)

    def pedir_cal_deslizar(self):
        """Calibracion deslizando la muesca de la nariz por el aro (de las 9 a las 3 por arriba): cientos de puntos y el
        aro que mejor encaja con todos. Mucho mas repetible que 3 puntos sueltos."""
        if self.H_fix is None:
            if self.panel: self.panel.estado.set(tr("Primero fija la imagen (boton FIJAR) con las gafas puestas."))
            return
        ahora = time.time()
        self.cal_gafas = {"deslizar": True, "ini": ahora + 8.0, "fin": ahora + 8.0 + self.T_DESLIZAR, "pts": []}
        log("Calibracion deslizando las gafas por el aro: pedida.")
        _pitido(880, 150)

    T_DESLIZAR = 15.0

    def _paso_deslizar(self, c, ahora):
        if ahora < c["ini"]:
            if self.panel:
                self.panel.estado.set(tr("En %.0f s: apoya la muesca de la nariz arriba del aro (las 12), sujeta las gafas y gira el volante despacio 90 grados a un lado, 90 al otro y vuelve al centro. Juego cerrado.") % (c["ini"] - ahora + 0.5))
            return
        if not c.get("empezo"):
            c["empezo"] = True; _pitido(1100, 120)
        H = self.anc._sistema()
        if H is not None:
            c["pts"].append((self._contacto(H), H, self._angulo_volante(self.aj)[0]))
        if ahora < c["fin"]:
            if self.panel:
                self.panel.estado.set(tr("Gira el volante despacio con las gafas encima... %.0f s") % (c["fin"] - ahora + 0.5))
            return
        self.cal_gafas = None
        datos = c["pts"]
        if len(datos) < 150:
            self._fallo_cal(tr("SteamVR no da la posicion con las gafas quitadas (tapa el sensor de proximidad con un dedo o cinta).")); return
        angs = np.array([d[2] for d in datos], float)
        giro = np.degrees(angs.max() - angs.min())
        girando = giro >= 90.0                  # gafas quietas sobre el aro y el volante girando: van juntos, sin temblor
        if 15.0 < giro < 90.0:
            self._fallo_cal(tr("el volante solo giro %.0f grados: giralo al menos 90 grados a cada lado con las gafas encima. Repite la calibracion.") % giro); return
        P = np.array([d[0] for d in datos])
        Vb = self.aj.get("vol3d_abs")
        n_fijo = np.asarray(Vb, float).reshape(4, 4)[:3, 2] if (self.aj.get("vol_bloq_incl") and Vb and len(Vb) == 16) else None
        r = ajustar_aro(P, n_fijo)
        if r is None:
            self._fallo_cal(tr("los puntos no encajan con un aro (radio %.0f cm). Repite la calibracion.") % 0); return
        C, n, R, err, arco, dentro = r
        log("Calibracion con las gafas en el aro: %d posiciones, %d validas, error %.1f mm, arco %.0f grados, radio %.1f cm."
            % (len(P), int(dentro.sum()), 1000 * err, arco, 100 * R))
        if not (0.09 < R < 0.22):
            self._fallo_cal(tr("los puntos no encajan con un aro (radio %.0f cm). Repite la calibracion.") % (100 * R)); return
        if arco < 100.0:
            self._fallo_cal(tr("recorre mas aro: de las 9 a las 3 pasando por arriba (solo %.0f grados).") % arco); return
        if err > 0.008:
            self._fallo_cal(tr("los puntos se separan %.0f mm del aro: desliza mas despacio y sin despegar la nariz.") % (1000 * err)); return
        idx = np.flatnonzero(dentro)
        if girando:
            # las 12: donde estaban las gafas con el volante recto (lo dice el lector del volante)
            k = idx[int(np.argmin(np.abs(angs[idx])))]
            self._comprobar_giro(P[idx], angs[idx], C, n, datos[k][1])
            como = "girando el volante %.0f grados, error %.1f mm" % (giro, 1000 * err)
        else:
            # las 12: el punto valido mas alto del aro; sus gafas dicen hacia donde esta el piloto
            k = idx[int(np.argmax(P[idx, 1]))]
            como = "deslizando, error %.1f mm" % (1000 * err)
        _pitido(1320, 120); _pitido(1320, 120)
        self._guardar_volante(C, n, R, P[k], datos[k][1], como)

    def _comprobar_giro(self, P, angs, C, n, H12):
        """Con el volante girando se puede comprobar el lector: angulo real (por la posicion de las gafas) frente al que
        da el volante. Solo se anota en el registro (si no cuadra: 'Giro de tope a tope' o 'Invertir el sentido')."""
        try:
            hacia = H12[:3, 2]
            nn = n if n @ hacia >= 0 else -n
            u = P[int(np.argmin(np.abs(angs)))] - C; u -= nn * (u @ nn); u /= np.linalg.norm(u)
            iz = np.cross(nn, u)                        # + = antihorario visto por el piloto (como el lector)
            q = P - C
            real = np.unwrap(np.arctan2(q @ iz, q @ u))
            k = float(np.polyfit(angs, real, 1)[0])
            log("Calibracion girando: el volante dice %.0f grados, las gafas %.0f grados (relacion %.2f%s)."
                % (np.degrees(np.ptp(angs)), np.degrees(np.ptp(real)), abs(k),
                   "; SENTIDO INVERTIDO" if k < 0 else ""))
        except Exception as e:
            log("Calibracion girando: no se pudo comparar el giro:", repr(e))

    def pedir_cal_gafas1(self):
        self.pedir_cal_gafas(puntos=1)

    def _contacto(self, H):
        """Punto de las gafas que toca el aro (la muesca de la nariz), en el mundo."""
        return H[:3, 3] - H[:3, 1] * float(self.aj.get("gafas_abajo", self.GAFAS_ABAJO)) - H[:3, 2] * self.GAFAS_DELANTE

    def _paso_cal_gafas(self, ahora):
        c = getattr(self, "cal_gafas", None)
        if not c:
            return
        if c.get("deslizar"):
            return self._paso_deslizar(c, ahora)
        paso = self.PASOS_GAFAS[c["fase"]]
        cab = (tr("Punto %d de %d: ") % (c["fase"] + 1, c["puntos"])) if c["puntos"] > 1 else ""
        if ahora < c["ini"]:
            if self.panel:
                self.panel.estado.set(tr("%sEn %.0f s: %s. Y no las muevas.") % (cab, c["ini"] - ahora + 0.5, paso))
            return
        H = self.anc._sistema()
        if H is not None:
            c["poses"].append((ahora, H))
        rec = [h for t, h in c["poses"] if ahora - t < 1.2]
        quieta = False
        if len(rec) >= 8 and ahora - c["ini"] > 1.2:
            P = np.array([h[:3, 3] for h in rec]); Z = np.array([h[:3, 2] for h in rec])
            quieta = (np.ptp(P, axis=0).max() < 0.004) and (np.ptp(Z, axis=0).max() < 0.01)
            if quieta and c["capt"]:                        # tiene que ser OTRO punto del aro, no el anterior
                p = np.mean([self._contacto(h) for h in rec], 0)
                quieta = min(np.linalg.norm(p - q) for q in c["capt"]) > 0.08
        if quieta:
            c["capt"].append(np.mean([self._contacto(h) for h in rec], 0))
            c.setdefault("ang", []).append(self._angulo_volante(self.aj)[0])   # el volante tiene que seguir recto
            c["H"] = rec[-1]
            if len(c["capt"]) == 1:
                c["H12"] = rec[-1]                          # arriba del aro, gafas mirando hacia delante: su espalda da al piloto
            if len(c["capt"]) >= c["puntos"]:
                self.cal_gafas = None
                if c["puntos"] == 1:
                    self._volante_desde_gafas(c["H"])
                else:
                    self._volante_desde_3_puntos(c["capt"], c["ang"], c.get("H12"))
                _pitido(1320, 120); _pitido(1320, 120)
            else:
                _pitido(1100, 150)
                c["fase"] += 1; c["poses"] = []; c["ini"] = ahora + 1.0; c["fin"] = ahora + 30.0
                log("Calibracion con las gafas: punto %d tomado." % len(c["capt"]))
            return
        if self.panel:
            self.panel.estado.set(tr("%s%s. Dejalas quietas...") % (cab, paso))
        if ahora > c["fin"]:
            self.cal_gafas = None
            n = len(c["poses"])
            log("Calibracion con las gafas: no se pudo en el punto %d (%d posiciones)." % (c["fase"] + 1, n))
            if self.panel:
                self.panel.estado.set(tr("No se pudo: ") + (tr("las gafas no se quedaron quietas. Prueba otra vez.") if n > 20 else
                                      tr("SteamVR no da la posicion con las gafas quitadas (tapa el sensor de proximidad con un dedo o cinta).")))
            _pitido(400, 400)

    def _volante_desde_3_puntos(self, pts, angulos=None, H12=None):
        """Aro que pasa por los 3 puntos tocados (12, 9 y 3): centro, inclinacion real y tamano."""
        aj = self.aj
        if angulos and len(angulos) >= 2:
            giro = np.degrees(max(angulos) - min(angulos))
            log("Calibracion con las gafas: giro del volante entre los puntos %.0f grados." % giro)
            if giro > 15.0:
                self._fallo_cal(tr("has girado el volante %.0f grados durante la calibracion. Dejalo RECTO y lleva las gafas "
                                "a cada punto (arriba, izquierda y derecha). Repite la calibracion.") % giro); return
        p12, p9, p3 = [np.asarray(p, float) for p in pts]
        a = p9 - p12; b = p3 - p12; axb = np.cross(a, b)
        den = 2.0 * float(axb @ axb)
        if den < 1e-8:
            self._fallo_cal(tr("los tres puntos estan en linea. Repite la calibracion.")); return
        C = p12 + (np.cross(axb, a) * float(b @ b) + np.cross(b, axb) * float(a @ a)) / den
        R = float(np.linalg.norm(p12 - C))
        if not (0.09 < R < 0.22):
            self._fallo_cal(tr("los puntos no encajan con un aro (radio %.0f cm). Repite la calibracion.") % (100 * R)); return
        n = axb / np.linalg.norm(axb)
        self._guardar_volante(C, n, R, p12, H12, "3 puntos")

    def _guardar_volante(self, C, n, R, p12, H12, como):
        aj = self.aj
        # el aro mira hacia el piloto. Se sabe por las gafas en el punto de arriba (miraban hacia delante: su parte de
        # atras da al piloto), NO por la cabeza al fijar: si se fijo con las gafas quitadas (en la mesa) salia al reves
        hacia_piloto = H12[:3, 2] if H12 is not None else self.H_fix[:3, 3] - C
        if n @ hacia_piloto < 0:
            n = -n
        u = p12 - C; u -= n * (u @ n); u /= np.linalg.norm(u)   # las 12
        Vb = aj.get("vol3d_abs")
        if aj.get("vol_bloq_incl") and Vb and len(Vb) == 16:    # inclinacion bloqueada: solo cambia la posicion
            Vb = np.asarray(Vb, float).reshape(4, 4); n = Vb[:3, 2].copy(); u = Vb[:3, 1].copy()
        r = np.cross(u, n)
        V = np.eye(4); V[:3, 0] = r; V[:3, 1] = u; V[:3, 2] = n; V[:3, 3] = C
        aj["vol3d"] = np.round(inversa_rigida(self.H_fix if self.H_fix is not None else np.eye(4)) @ V, 5).ravel().tolist()
        aj["vol3d_abs"] = np.round(V, 5).ravel().tolist()       # en el mundo de SteamVR: igual en la proxima sesion
        aj["vol_diam"] = round(2 * R * 100.0, 1)
        real = float(aj.get("vol_diam_real", 0.0))
        if real > 10.0:
            # los 3 puntos caen igual de 'hacia dentro' si la muesca de la nariz no esta donde se supone: el centro y la
            # inclinacion salen bien, solo el tamano no. Se usa el real y se aprende la diferencia (para la de 1 punto).
            d = real / 200.0 - R
            ga = float(np.clip(float(aj.get("gafas_abajo", self.GAFAS_ABAJO)) - d, 0.0, 0.09))
            log("Calibracion: medido %.1f cm, real %.1f cm -> muesca de la nariz a %.1f cm del centro de las gafas (antes %.1f)."
                % (aj["vol_diam"], real, 100 * ga, 100 * float(aj.get("gafas_abajo", self.GAFAS_ABAJO))))
            aj["gafas_abajo"] = round(ga, 4); aj["vol_diam"] = round(real, 1)
        aj["vol_incl"] = 0.0; aj["vol_adelante"] = 0.0; aj["vol_altura"] = 0.0     # la inclinacion ya es la medida
        _a, _f, v_eje = self._angulo_volante(aj)
        if v_eje is not None and abs(v_eje) < 0.03:
            aj["vol_centro"] = round(float(v_eje), 5)
        incl = np.degrees(np.arcsin(abs(float(n[1]))))
        log("Volante calibrado (%s): centro %s, diametro %.1f cm, inclinacion %.1f grados%s. Pulsa Guardar ajustes."
            % (como, np.round(C, 3).tolist(), aj["vol_diam"], incl, " (bloqueada)" if aj.get("vol_bloq_incl") else ""))
        if self.panel:
            self.panel.estado.set(tr("Volante calibrado: diametro %.1f cm, inclinacion %.0f grados. Ponte las gafas y pulsa 'Guardar ajustes'.")
                                  % (aj["vol_diam"], incl))
            self.panel.refrescar()

    def _fallo_cal(self, motivo):
        log("Calibracion con las gafas: " + motivo)
        if self.panel: self.panel.estado.set(tr("No se pudo: ") + motivo)
        _pitido(400, 400)

    def _volante_desde_gafas(self, H):
        aj = self.aj
        f = -H[:3, 2]
        contacto = self._contacto(H)                          # punto de las gafas que toca el aro (arriba)
        arriba = np.array([0.0, 1.0, 0.0])
        fh = f - arriba * (f @ arriba); fh /= max(np.linalg.norm(fh), 1e-6)
        n = -fh                                               # el aro mira hacia el piloto
        r = np.cross(arriba, n); r /= np.linalg.norm(r); u = np.cross(n, r)
        C = contacto - u * (float(aj["vol_diam"]) / 200.0)   # del borde de arriba del aro al centro
        V = np.eye(4); V[:3, 0] = r; V[:3, 1] = u; V[:3, 2] = n; V[:3, 3] = C
        aj["vol3d"] = np.round(inversa_rigida(self.H_fix if self.H_fix is not None else np.eye(4)) @ V, 5).ravel().tolist()
        aj["vol3d_abs"] = np.round(V, 5).ravel().tolist()
        aj["vol_adelante"] = 0.0; aj["vol_altura"] = 0.0
        _a, _f, v_eje = self._angulo_volante(aj)
        if v_eje is not None and abs(v_eje) < 0.03:
            aj["vol_centro"] = round(float(v_eje), 5)
        log("Volante calibrado con las gafas en el aro: centro %s (mundo). Pulsa Guardar ajustes." % np.round(C, 3).tolist())
        if self.panel:
            self.panel.estado.set(tr("Volante calibrado con las gafas. Ponte las gafas y pulsa 'Guardar ajustes'. "
                                  "Si no coincide del todo, ajusta 'Mas cerca / lejos' y 'Mas abajo / arriba'."))
            self.panel.refrescar()

    def _angulo_volante(self, aj):
        """(angulo ahora, funcion angulo(t)) del volante 3D en radianes (+ = antihorario visto por el piloto)."""
        pref = None
        bf = aj.get("boton_fijar")
        if isinstance(bf, dict) and bf.get("tipo") == "volante":
            pref = bf.get("nombre")
        q = self.volante.eje(pref)
        if not q:
            return 0.0, (lambda t: 0.0), None
        datos = list(q)
        ts = np.array([d[0] for d in datos]); vs = np.array([d[1] for d in datos])
        k = -np.radians(float(aj["vol_grados"]) / 2.0) * (-1.0 if aj["vol_invertir"] else 1.0)
        c = float(aj.get("vol_centro", 0.0))
        def ang_en(t):
            return float(np.interp(t, ts, vs) - c) * k
        return float(vs[-1] - c) * k, ang_en, float(vs[-1])

    def _iniciar_manos(self, aj):
        if self.m3d is None:
            try:
                import manos as modo3d
                self.modo3d = modo3d
                self.m3d = modo3d.Manos3D(); self.r3d = modo3d.Render3D()
            except Exception as e:
                log("Deteccion de manos: no se pudo iniciar (%r). Vuelvo a la camara con recorte." % (e,))
                aj["modo"] = "normal"; return False
        if getattr(self.m3d, "fallo", False):
            aj["modo"] = "normal"; return False
        return True

    def _t_imagen(self, aj, t0):
        ms = getattr(self, "retraso_medido", None) if aj.get("retraso_auto", True) else None
        return t0 - (float(aj.get("retraso", 60.0)) if ms is None else ms) / 1000.0

    def _ritmo_deteccion(self):
        """Con las dos manos agarrando el aro apenas hace falta detectar (los punos giran con el eje del volante):
        5 detecciones por segundo en vez de 20, y el procesador queda libre para el juego."""
        ag = self.r3d.agarres if self.r3d is not None else {}
        ambas = all(ag[h].activa for h in (0, 1)) if ag else False
        self.m3d.intervalo = 0.083 if not ambas else 0.20   # 12 por segundo (la prediccion cubre el resto)
        if self.aj.get("deteccion") == "ligera":            # PC justo: la mitad (la comparacion con el fondo completa la mano)
            self.m3d.intervalo *= 2.0
        if self.aj.get("modo") == "normal" and self.aj.get("ocultar_fondo") and self.aj.get("fondo_metodo", "aro") == "aro":
            self.m3d.intervalo = 0.10                        # ocultar "aro": se dibuja la mano real, sin puno que gire solo: 10/s

    def _volante_guardado(self, aj):
        """Volante en el mundo de SteamVR. Se usa la posicion ABSOLUTA guardada al calibrar (no depende de como tengas
        la cabeza al abrir el programa). Si no la hay (calibracion antigua) o no encaja con donde estas sentado
        (p. ej. se ha vuelto a configurar la sala de SteamVR), se coloca respecto a la cabeza al fijar, como antes."""
        rel = self.H_fix @ np.array(aj["vol3d"], float).reshape(4, 4)
        ab = aj.get("vol3d_abs")
        if not ab or len(ab) != 16:
            if not getattr(self, "aviso_vol_rel", False):
                self.aviso_vol_rel = True
                log("Volante: calibracion antigua (respecto a la cabeza al arrancar). Calibra otra vez con las gafas para que no se mueva entre sesiones.")
            return rel
        V = np.array(ab, float).reshape(4, 4)
        cab = self.H_fix[:3, 3]; d = float(np.linalg.norm(V[:3, 3] - cab))
        arriba = V[1, 3] > cab[1] + 0.05                      # el volante nunca esta por encima de los ojos: la sala ha cambiado
        if arriba:
            log("Volante: la posicion guardada queda %.0f cm POR ENCIMA de los ojos (la sala de SteamVR ha cambiado)." % ((V[1, 3] - cab[1]) * 100))
        if not arriba and 0.15 < d < 1.0 and float(V[:3, 2] @ (cab - V[:3, 3])) > 0:
            log("Volante: posicion guardada en el mundo (a %.0f cm de la cabeza)." % (d * 100))
            return V
        if not arriba and 0.15 < d < 1.0 and getattr(self, "gafas_en_uso", False):
            # bien colocado pero mirando hacia la pantalla: se calibro con la imagen fijada con las gafas quitadas.
            # Se le da la vuelta (girarlo media vuelta sobre su eje vertical) y se guarda asi.
            V[:3, 0] = -V[:3, 0]; V[:3, 2] = -V[:3, 2]
            aj["vol3d_abs"] = np.round(V, 5).ravel().tolist()
            aj["vol3d"] = np.round(inversa_rigida(self.H_fix if self.H_fix is not None else np.eye(4)) @ V, 5).ravel().tolist()
            self.vol3d_usado = tuple(aj["vol3d"])
            log("Volante: la posicion guardada estaba del reves (mirando a la pantalla). Corregido (a %.0f cm de la cabeza). "
                "Pulsa 'Guardar ajustes'." % (d * 100))
            if self.panel: self.panel.estado.set(tr("El volante guardado estaba del reves: corregido. Pulsa 'Guardar ajustes'."))
            return V
        log("Volante: la posicion guardada no encaja (a %.0f cm de la cabeza o mirando al otro lado; se ha movido la sala de SteamVR?). "
            "Uso la de la cabeza al fijar: calibra otra vez." % (d * 100))
        if self.panel: self.panel.estado.set(tr("El volante guardado no encaja con donde estas: calibralo otra vez con las gafas."))
        return rel

    def _volante_mundo(self, aj):
        if aj.get("vol3d") and self.H_fix is not None:
            # el volante real no se mueve: se coloca UNA vez (al primer "fijar" o al calibrar) y queda quieto en el mundo.
            # Volver a fijar la imagen (p. ej. al centrar la vista en el juego) ya no lo desplaza.
            clave = tuple(aj["vol3d"])
            if self.V_mundo is None or self.vol3d_usado != clave:
                self.V_mundo = self._volante_guardado(aj); self.vol3d_usado = clave
            V = self.V_mundo.copy()
            inc = np.radians(float(aj.get("vol_incl", 0.0)))
            if abs(inc) > 1e-4:                               # menos inclinado (mas vertical) girando sobre su eje izquierda-derecha
                Rg = self.modo3d.rot_eje(V[:3, 0], inc)
                V[:3, 1] = Rg @ V[:3, 1]; V[:3, 2] = Rg @ V[:3, 2]
            V[:3, 3] += -V[:3, 2] * float(aj.get("vol_adelante", 0.0)) / 100.0 + V[:3, 1] * float(aj.get("vol_altura", 0.0)) / 100.0
            return V
        return None


    REGLA_DELANTE = 0.015                                   # la cinta metrica apoyada en el aro queda ~1,5 cm por delante

    def _dibujar_regla(self, out, aj, A, H_img):
        """Prueba de escala: cuadricula de 10 cm (marcas cada 1 cm en los ejes) apoyada delante del aro, y el aro con el
        diametro configurado. Una cinta metrica real encima debe coincidir con las marcas si la escala es 1:1."""
        V = self._volante_mundo(aj)
        if V is None or A is None or H_img is None or out.shape[:2] != (OH, 2 * OW):
            return
        C = V[:3, 3] + V[:3, 2] * self.REGLA_DELANTE; r = V[:3, 0]; u = V[:3, 1]
        Wp = ancho_capa(aj["dist"]) * aj["escala"]; Hp = Wp * OH / OW
        lin = []                                              # (punto a, punto b, color)
        for k in range(-3, 4):                                # 60 x 40 cm, lineas cada 10 cm
            lin.append((C + r * k * 0.1 - u * 0.2, C + r * k * 0.1 + u * 0.2, (255, 230, 60, 255)))
        for k in range(-2, 3):
            lin.append((C - r * 0.3 + u * k * 0.1, C + r * 0.3 + u * k * 0.1, (255, 230, 60, 255)))
        for k in range(-30, 31):                              # marcas de 1 cm en los dos ejes (mas largas cada 5)
            if k % 10:
                l = 0.012 if k % 5 == 0 else 0.006
                lin.append((C + r * k * 0.01 - u * l, C + r * k * 0.01 + u * l, (255, 255, 255, 255)))
                if abs(k) <= 20:
                    lin.append((C + u * k * 0.01 - r * l, C + u * k * 0.01 + r * l, (255, 255, 255, 255)))
        R = float(aj["vol_diam"]) / 200.0; ang = np.linspace(0, 2 * np.pi, 73)
        circ = [C + R * (np.cos(a) * r + np.sin(a) * u) for a in ang]
        lin += [(circ[i], circ[i + 1], (80, 200, 255, 255)) for i in range(72)]
        A_ = np.array([a for a, b, c in lin]); B_ = np.array([b for a, b, c in lin])
        for i in (0, 1):
            ci = i if aj["mono"] == 0 else aj["mono"] - 1
            x0 = (OW if aj["intercambiar"] else 0) if i == 0 else (0 if aj["intercambiar"] else OW)
            sub = out[:, x0:x0 + OW]
            centro = H_img[:3, :3] @ EXTR[ci][1] + H_img[:3, 3]
            proy = self.r3d._proyector(A, Wp, Hp, centro, OW, OH)
            ua, va, _k, _p, oka = proy(A_); ub, vb, _k, _p, okb = proy(B_)
            for j, (_a, _b, col) in enumerate(lin):
                if oka[j] and okb[j]:
                    cv2.line(sub, (int(ua[j]), int(va[j])), (int(ub[j]), int(vb[j])), col, 1, cv2.LINE_AA)
        self._avisar(None, tr("PRUEBA DE ESCALA (cuadros de 10 cm)"),
                     [tr("Apoya una cinta metrica en el aro, cruzando el centro"),
                      tr("Si sus marcas coinciden con las blancas, la escala es 1:1"),
                      tr("Circulo azul = diametro configurado (%.1f cm)") % float(aj["vol_diam"])], (255, 230, 60, 255))

    def _avisar(self, out, titulo, lineas, color, prog=None):
        """Manda el aviso al panel lejano. Sin panel, lo pinta sobre la imagen (out) como antes. True si va al panel."""
        if getattr(self, "aviso", None) is not None:
            if getattr(self, "_aviso_frame", None) is None:
                self._aviso_frame = (titulo, list(lineas), color, prog)
            return True
        if out is not None:
            for i in (0, 1):
                texto(out[:, i * OW:(i + 1) * OW], 0, [titulo] + list(lineas), y=90, color=color)
        return False

    def _corte(self, aj, V):
        """(punto, normal) del limite: el plano del aro desplazado 'Se ve hasta' cm hacia atras."""
        if V is None:
            return None
        return (V[:3, 3] - V[:3, 2] * float(aj.get("fondo_cm", 10.0)) / 100.0, V[:3, 2])

    def _gafas_puestas(self):
        """True si SteamVR dice que las gafas estan en uso (puestas). Si no se puede saber, True."""
        try:
            import openvr
            return openvr.VRSystem().getTrackedDeviceActivityLevel(openvr.k_unTrackedDeviceIndex_Hmd) == openvr.k_EDeviceActivityLevel_UserInteraction
        except Exception:
            return True

    def _estado_gafas(self, H, t0):
        """Todo el mundo se quita las gafas y las deja en la mesa, en el aro o en la base. Con las gafas asi, lo que
        ven las camaras (y a veces su seguimiento) no vale: no hay que aprender fondo, ni 'corregir saltos', ni fijar
        la imagen, y tampoco merece la pena gastar procesador en ellas. Se sabe por:
          - el sensor de las gafas (si SteamVR/Oasis lo da),
          - 8 s totalmente quietas (2 mm y 0,3 grados: con ellas puestas la cabeza siempre se mueve algo),
          - una posicion imposible (debajo del volante, pegadas a el o muy inclinadas) y 3 s totalmente quietas.
        Coste: unos microsegundos (se calcula 4 veces por segundo). Pone self.gafas_fuera (pausa total) y
        self.gafas_en_uso (se puede medir y aprender)."""
        if getattr(self, "cal_gafas", None):                  # calibrando: las gafas van apoyadas en el aro a proposito
            self.gafas_fuera = False; self.gafas_en_uso = False; self.gafas_para_fijar = False; self._hist_gafas = None
            return
        from collections import deque
        b = getattr(self, "_hist_gafas", None)
        if b is None:
            b = self._hist_gafas = deque(maxlen=600)
        if H is not None:
            b.append((t0, H[:3, 3].copy(), H[:3, 2].copy()))
        while b and t0 - b[0][0] > 8.0:
            b.popleft()
        if t0 - getattr(self, "_t_estado_gafas", 0.0) < 0.25:
            return
        self._t_estado_gafas = t0

        def quieta(seg, mm, grados):
            r = [x for x in b if t0 - x[0] <= seg]
            if len(r) < 8 or t0 - r[0][0] < seg - 0.5:
                return False
            P = np.array([x[1] for x in r]); F = np.array([x[2] for x in r])
            return (float(np.ptp(P, axis=0).max()) < mm / 1000.0
                    and float(np.degrees(np.arccos(np.clip(F @ F[-1], -1.0, 1.0))).max()) < grados)
        motivo = None
        if not self._gafas_puestas():
            motivo = tr("el sensor de las gafas dice que no estan puestas")
        elif quieta(8.0, 2.0, 0.3):
            motivo = tr("llevan 8 s sin moverse nada")
        elif H is not None:
            raro = None
            V = getattr(self, "V_mundo", None)
            if V is not None:
                d = H[:3, 3] - V[:3, 3]
                if np.linalg.norm(d) < 0.18:
                    raro = tr("estan pegadas al volante")
                elif d[1] < -0.05:
                    raro = tr("estan por debajo del volante")
            if raro is None and H[1, 1] < 0.5:                 # el 'arriba' de las gafas inclinado mas de 60 grados
                raro = tr("estan muy inclinadas")
            # 3 s totalmente quietas: con 1,5 s y 5 mm saltaba conduciendo con la cabeza quieta (prueba 05/12 13:19)
            if raro and quieta(3.0, 2.0, 0.3):
                motivo = raro
        fuera = motivo is not None
        if fuera != getattr(self, "gafas_fuera", False):
            if fuera:
                log("Gafas: quitadas (%s). Pausa: no se aprende el fondo ni se corrige el seguimiento, y no se gasta procesador en ellas." % motivo)
            else:
                log("Gafas: puestas otra vez.")
                self.t_gafas_vuelta = t0
                self._salto_prev = None                       # lo de antes de quitarselas no cuenta
                self.t_ultima_aprende = t0 - 0.5              # medida pronto: si el mundo ha saltado mientras, se corrige
                self._aprende_pronto = True
        self.gafas_fuera = fuera
        self.gafas_en_uso = (not fuera) and t0 - getattr(self, "t_gafas_vuelta", -9.0) > 2.0
        # para fijar la imagen (y con ella saber donde esta el piloto) hace falta ademas verlas moverse un poco: al
        # arrancar con las gafas en la mesa, el sensor puede no decir nada y aun no hay 8 s para saber que estan quietas
        self.gafas_para_fijar = self.gafas_en_uso and len(b) >= 8 and t0 - b[0][0] > 1.4 and not quieta(1.5, 5.0, 1.0)


    # distancias que se prueban (m respecto al aro, + = mas lejos); "cerca" = hasta CERCA_ROJO por detras del aro
    PROF_ROJO = (-0.12, -0.06, 0.0, 0.05, 0.12, 0.22, 0.38, 0.60)
    CERCA_ROJO = 0.08

    CARPETA_DIAG = os.path.join(AQUI, "capturas_diagnostico")
    MAX_DIAG = 60

    def _captura_diag(self, frame, H_img, A, masc, t0, exigir_manos=True):
        """Casilla 'Guardar capturas para analizar': cada 2 s (con manos a la vista) se guarda la imagen de las camaras,
        la posicion de la cabeza, del volante y de las manos, y lo que se mostro. Como mucho 60 por sesion; se guarda
        en un hilo de prioridad baja (unos 15 ms de procesador cada 2 s). Sirve para probar mejoras sin las gafas."""
        if t0 - getattr(self, "t_diag", 0.0) < 2.0 or getattr(self, "n_diag", 0) >= self.MAX_DIAG or H_img is None:
            return
        manos = self.m3d.manos() if getattr(self, "m3d", None) is not None else {}
        if exigir_manos and not any(t0 - r[0] < 0.5 for r in manos.values()):
            return                                            # (modo normal: sin detector de manos, se guarda siempre)
        self.t_diag = t0; self.n_diag = getattr(self, "n_diag", 0) + 1
        if getattr(self, "hilo_diag", None) is None:
            from concurrent.futures import ThreadPoolExecutor
            from manos import prioridad_baja
            self.hilo_diag = ThreadPoolExecutor(max_workers=1, initializer=prioridad_baja)
            os.makedirs(self.CARPETA_DIAG, exist_ok=True)
        V = self._volante_mundo(self.aj)
        datos = dict(frame=frame.copy(), H_img=H_img.copy(), A=(np.eye(4) if A is None else A.copy()),
                     V=(np.eye(4) * np.nan if V is None else V.copy()), t0=np.array([t0]),
                     t_img=np.array([self._t_imagen(self.aj, t0)]),
                     ajustes=np.array(json.dumps({k: self.aj.get(k) for k in ("dist", "escala", "vol_diam", "fondo_cm", "modo",
                                                                          "intercambiar", "mono", "resolucion")}, default=str)))
        for h, (t_d, P, _e) in manos.items():
            datos["mano%d" % h] = P.copy(); datos["t_mano%d" % h] = np.array([t_d])
        if masc is not None:
            datos["masc0"] = masc[0]; datos["masc1"] = masc[1]
        ruta = os.path.join(self.CARPETA_DIAG, time.strftime("diag_%Y%m%d_%H%M%S_") + "%02d.npz" % self.n_diag)
        def guardar():
            try:
                np.savez_compressed(ruta, **datos)
            except Exception as e:
                log("Capturas de diagnostico: no se pudo guardar (%r)." % (e,))
        self.hilo_diag.submit(guardar)
        if self.n_diag == 1:
            log("Capturas de diagnostico: guardando en %s (como mucho %d)." % (self.CARPETA_DIAG, self.MAX_DIAG))

    def _mascaras_aro(self, frame, aj, H_img, t0, A):
        """Metodo simple (ocultar_aro.py): se oculta solo lo que se ve por encima del aro y el hueco de arriba de
        dentro (gira con el volante). Ahi solo se siguen viendo tus manos (detector de manos). Sin medir ni aprender
        el fondo."""
        import ocultar_aro as oa
        V = self._volante_mundo(aj)
        if H_img is None or A is None or V is None or not self._iniciar_manos(aj):
            return None
        t_img = self._t_imagen(aj, t0)
        self._ritmo_deteccion()
        self.m3d.fondo = None
        self.m3d.enviar(frame, H_img, t_img)
        _a, ang_en, _v = self._angulo_volante(aj)
        ang = float(ang_en(t_img))
        manos = self.m3d.manos(); vel = self.m3d.velocidades()
        diam = float(aj["vol_diam"])
        Z = oa.zona(diam, ang, float(aj.get("aro_desde", 0.0)), float(aj.get("aro_radios", 4.0)),
                    margen_cm=float(aj.get("aro_margen", 0.3)), dentro_cm=float(aj.get("aro_margen_dentro", 0.5)))
        ocul = cv2.GaussianBlur((Z * 255).astype(np.uint8), (0, 0), 0.8)   # dentro de la zona solo se ven las manos (detector)
        Wp = ancho_capa(aj["dist"]) * aj["escala"]; Hp = Wp * OH / OW
        self.manos_solas = None; self.r3d.cabeza = H_img
        res = []
        for ci in (0, 1):
            centro = H_img[:3, :3] @ EXTR[ci][1] + H_img[:3, 3]
            uu, vv, _k, _p, ok = self.r3d._proyector(A, Wp, Hp, centro, OW, OH)(oa.PUNTOS(V))
            if ok.sum() < 6:                                 # (no pasa en la practica) sin geometria: se ve todo
                res.append(np.full((OH, OW), 255, np.uint8)); continue
            Hm, _ = cv2.findHomography(oa.PUNTOS_REJ[ok], np.float32(np.stack([uu, vv], 1))[ok])
            if Hm is None:
                res.append(np.full((OH, OW), 255, np.uint8)); continue
            vis = 255 - cv2.warpPerspective(ocul, Hm, (OW, OH), flags=cv2.INTER_LINEAR)
            if manos:
                _m, nuc = self.r3d.mascara(manos, V, diam / 200.0, ang, ang_en, A, Wp, Hp, centro, OW, OH, t0, vel, t_img,
                                           con_volante=False, con_nucleo=True, corte=self._corte(aj, V), solo_nucleo=True,
                                           mantener=0.0, libre=0.35)   # solo la mano real reciente: sin "puno" que se queda en el aro
                if nuc is not None:
                    vis = cv2.max(vis, nuc)
            res.append(vis)
        return res

    def _mascaras_manos(self, frame, aj, H_img, t0, A):
        """Modo hibrido: mascara por camara con solo manos, antebrazos y volante (o None si aun no hay datos)."""
        if not self._iniciar_manos(aj) or H_img is None or A is None:
            return None
        t_img = self._t_imagen(aj, t0)
        self._ritmo_deteccion()
        self.m3d.enviar(frame, H_img, t_img)
        ang, ang_en, v_eje = self._angulo_volante(aj)
        manos = self.m3d.manos(); vel = self.m3d.velocidades()
        self.m3d.fondo = None
        V = self._volante_mundo(aj)
        Wp = ancho_capa(aj["dist"]) * aj["escala"]; Hp = Wp * OH / OW
        res = []
        modelo = self._modelo_listo(aj)
        mezclar = modelo and float(aj.get("vol_modelo_mezcla", 1.0)) < 0.995   # se necesita tambien el volante de la camara
        self.manos_solas = [None, None] if mezclar else None
        for ci in (0, 1):
            centro = H_img[:3, :3] @ EXTR[ci][1] + H_img[:3, 3]
            self.r3d.cabeza = H_img                          # para los hombros (direccion de los antebrazos)
            m = self.r3d.mascara(manos, V, float(aj["vol_diam"]) / 200.0, ang_en(t_img), ang_en, A, Wp, Hp, centro, OW, OH, t0,
                                 vel, t_img, con_volante=(not modelo) or mezclar, solo_manos=mezclar)
            hm = self.r3d.solo_manos if mezclar else None
            if mezclar:
                self.manos_solas[ci] = hm
            prev = self.masc_prev.get(ci)
            if prev is not None and prev.shape == m.shape:   # lo que deja de verse se apaga en unas imagenes en vez de de golpe
                m = cv2.max(m, cv2.convertScaleAbs(prev, alpha=0.55))
            self.masc_prev[ci] = m
            res.append(m)
        return res

    def _ojos(self):
        """Posicion de cada ojo respecto a la cabeza (de SteamVR; si no, 6,4 cm de separacion)."""
        if getattr(self, "ojos_cabeza", None) is None:
            self.ojos_cabeza = [np.array([-0.032, 0.0, 0.0]), np.array([0.032, 0.0, 0.0])]
            try:
                import openvr
                s_ = openvr.VRSystem(); r = []
                for ojo in (openvr.Eye_Left, openvr.Eye_Right):
                    m = s_.getEyeToHeadTransform(ojo)
                    r.append(np.array([m.m[0][3], m.m[1][3], m.m[2][3]], float))
                if 0.04 < np.linalg.norm(r[1] - r[0]) < 0.09:
                    self.ojos_cabeza = r
            except Exception as e:
                log("Volante 3D: no se pudo leer la posicion de los ojos (%r); uso 6,4 cm." % (e,))
        return self.ojos_cabeza

    def elegir_modelo(self):
        try:
            from tkinter import filedialog
            ruta = filedialog.askopenfilename(title="Elige el modelo 3D de tu volante (.glb)",
                                              filetypes=[("Modelo 3D glTF binario", "*.glb")])
        except Exception as e:
            log("No se pudo abrir el selector de archivos:", repr(e)); return
        if ruta:
            self.aj["vol_modelo_ruta"] = ruta; self.aj["vol_modelo"] = True; self.vol_obj = None
            log("Volante 3D: modelo elegido:", ruta)
            if self.panel: self.panel.refrescar(); self.panel.estado.set(tr("Cargando el volante 3D..."))

    def _modelo_listo(self, aj):
        """True si el volante 3D esta cargado en la grafica y se puede dibujar."""
        if not aj.get("vol_modelo") or not aj.get("vol3d"):
            return False
        if getattr(self, "gl_fallo", False):
            return False
        ruta = aj.get("vol_modelo_ruta") or ""
        if not ruta or not os.path.exists(ruta):
            import volante3d
            ruta = volante3d.buscar_modelo([AQUI, os.path.dirname(AQUI)])
            if not ruta:
                if not getattr(self, "aviso_sin_modelo", False):
                    self.aviso_sin_modelo = True
                    log("Volante 3D: no hay ningun .glb en la carpeta. Usa 'Elegir modelo...'.")
                    if self.panel: self.panel.estado.set(tr("No encuentro ningun modelo .glb: pulsa 'Elegir modelo...'."))
                return False
        obj = getattr(self, "vol_obj", None)
        if obj is None or obj.ruta != ruta:
            import volante3d
            self.vol_obj = obj = volante3d.Volante3D(ruta)
        if obj.error:
            return False
        if not obj.subido and obj.datos is not None:
            try:
                obj.subir(self._gl())
                if self.panel: self.panel.estado.set(tr("Volante 3D listo."))
            except Exception as e:
                self.gl_fallo = True
                log("Volante 3D: la tarjeta grafica no pudo dibujarlo (%r). Sigo con la imagen del volante." % (e,))
                return False
        return obj.subido

    def _capa_modelo(self, aj, A, t_img):
        t_d = time.time()
        try:
            return self._capa_modelo_(aj, A, t_img)
        finally:
            self.t_dibujo3d = getattr(self, "t_dibujo3d", 0.0) + time.time() - t_d; self.n3d = getattr(self, "n3d", 0) + 1

    def _capa_modelo_(self, aj, A, t_img):
        """Imagen RGBA (OH x 2*OW) del volante 3D en el sitio del volante real, girado como el real."""
        V = self._volante_mundo(aj)
        H_now = self.anc._sistema()
        if V is None or H_now is None or A is None:
            return None
        _ang, ang_en, _v = self._angulo_volante(aj)
        M = self.vol_obj.matriz(V, ang_en(t_img), float(aj["vol_diam"]), float(aj.get("vol_modelo_escala", 1.0)),
                                float(aj.get("vol_modelo_giro", 0.0)), bool(aj.get("vol_modelo_voltear", False)))
        ojos = [H_now[:3, :3] @ e + H_now[:3, 3] for e in self._ojos()]
        Wp = ancho_capa(aj["dist"]) * aj["escala"]; Hp = Wp * OH / OW
        corte = self.vol_obj.unidades(float(aj.get("vol_modelo_corte", 2.0)), float(aj["vol_diam"]), float(aj.get("vol_modelo_escala", 1.0)))
        if aj.get("vol_modelo_corte", 2.0) >= 19.5:
            corte = 1e9                                       # al maximo: sin recortar
        if aj.get("vol_modelo_voltear", False):
            corte = -corte                                    # dado la vuelta: la base queda al otro lado
        capa = self.gl.dibujar(None, A, Wp, Hp, ojos, OW, OH, modelos=[("volante", M)], brillo=float(aj.get("vol_modelo_brillo", 2.0)),
                               corte=corte)
        if aj["intercambiar"]:
            capa = np.ascontiguousarray(np.concatenate([capa[:, OW:], capa[:, :OW]], 1))
        return capa

    def _gl(self):
        """Un solo contexto OpenGL para todo (volante 3D e imagen), en el hilo principal."""
        if getattr(self, "gl", None) is None:
            import gl3d
            self.gl = gl3d.RenderGL()
        return self.gl

    def _componer(self, frame, aj, M, masc):
        """Imagen de la capa: en la tarjeta grafica si se puede (libera el procesador para el juego); si no, como antes."""
        usar = (aj.get("gpu", True) and not getattr(self, "gpu_fallo", False) and not aj.get("clahe")
                and not getattr(self, "dibujando", False) and self.region == REGION_COMPLETA and frame.shape == (480, 1280))
        if usar:
            try:
                if getattr(self, "img_gl", None) is None:
                    import gpu_imagen
                    self.img_gl = gpu_imagen.ImagenGL(self._gl())
                if M is not None:
                    Mx, W = M, ancho_capa(aj["dist"]) * aj["escala"]
                else:                                         # capa pegada a las gafas: el plano fijo delante de la cabeza
                    Mx = np.eye(4); Mx[1, 3] = centro_y(aj["dist"]); Mx[2, 3] = -aj["dist"]; W = ancho_capa(aj["dist"])
                m_u8, clave = self.rend.recorte(aj)
                out = self.img_gl.componer(frame, aj, Mx, W, OW, OH, masc, m_u8, clave, curva_tonos, self.rend.luts_piel(aj), OBJETIVO_MEDIA)
                ig = self.img_gl
                if time.time() - getattr(self, "t_log_tarde", 0.0) > 30.0 and ig.n_total >= 100:
                    self.t_log_tarde = time.time()
                    log("Imagen en la grafica: %d de %d imagenes recogidas una vuelta despues (grafica ocupada, sin esperar parado)."
                        % (ig.n_tarde, ig.n_total))
                    ig.n_tarde = 0; ig.n_total = 0
                if not getattr(self, "aviso_gpu", False):
                    self.aviso_gpu = True; log("Imagen: se procesa en la tarjeta grafica.")
                return out
            except Exception:
                self.gpu_fallo = True
                cv2.setNumThreads(getattr(self, "cv_hilos", cv2.getNumThreads()))
                log("Imagen: la tarjeta grafica fallo; sigo con el procesador:", traceback.format_exc().replace("\n", " | ")[:1500])
                if self.panel: self.panel.estado.set(tr("La tarjeta grafica no pudo procesar la imagen: sigo con el procesador."))
        return self.rend.componer(frame, aj, self.region, M, masc)

    def _tiempo(self, clave, t_ini):
        self.tiempos[clave] = self.tiempos.get(clave, 0.0) + time.time() - t_ini

    def _vigilar_boton(self, t0):
        eventos_volante = self.volante.sacar()
        if self.asignando:
            a = self.asignando
            teclas, mandos = self.boton.instantanea()
            nuevo = None
            if eventos_volante:                                     # el volante (128 botones) tiene preferencia
                nuevo = evento_a_boton(eventos_volante[0])
            for vk in sorted(teclas - a["base"][0]):
                if nuevo is not None: break
                nuevo = {"tipo": "tecla", "vk": vk}; break
            if nuevo is None:
                for i, b in mandos.items():
                    cambio = b & ~a["base"][1].get(i, b)
                    if cambio:
                        nuevo = {"tipo": "mando", "id": i, "boton": (cambio & -cambio).bit_length() - 1}; break
            a["base"] = (teclas, mandos)
            if nuevo:
                self.aj["boton_fijar"] = nuevo; self.asignando = None; self.prev_boton = True
                log("Boton de fijar asignado:", texto_boton(nuevo))
                if self.panel: self.panel.refrescar()
            elif t0 > a["hasta"]:
                self.asignando = None; log("Asignacion de boton cancelada (no se detecto ninguna pulsacion).")
            return
        bf = self.aj.get("boton_fijar")
        if not bf:
            self.prev_boton = False; return
        if bf.get("tipo") in ("volante", "cruceta"):
            if any(coincide(bf, p) for p in eventos_volante):
                self._pulsacion_fijar(t0, bf)
            return
        activo = self.boton.activo(bf)
        if activo and not self.prev_boton:
            self._pulsacion_fijar(t0, bf)
        self.prev_boton = activo

    def _pulsacion_fijar(self, t0, bf):
        """Cada pulsacion fija la capa (el volante calibrado no se mueve)."""
        self.pedir_fijar = True; log("Boton de fijar pulsado:", texto_boton(bf))

    def borrar_dibujo(self):
        self.aj["poligonos"] = []
        if self.aj["forma"] == "dibujada":
            self.aj["forma"] = "rectangulo"
        if self.panel: self.panel.refrescar()
        log("Recorte dibujado borrado.")

    def dibujar_recorte(self):
        """Ventana para dibujar con el raton las zonas que se quieren ver (queda fijo sobre la imagen)."""
        if getattr(self, "dibujando", False):
            return
        self.dibujando = True; self.rend.completa = True
        nombre = tr("Dibujar recorte"); E = 960.0 / OW
        zonas = [[tuple(p) for p in z] for z in self.aj.get("poligonos", [])]
        actual = []; raton = {"p": None}
        def cb(ev, x, y, fl, par):
            if ev == cv2.EVENT_LBUTTONDOWN: actual.append((x / E / OW, y / E / OH))
            elif ev == cv2.EVENT_RBUTTONDOWN and actual: actual.pop()
            elif ev == cv2.EVENT_MOUSEMOVE: raton["p"] = (x, y)
        guardar = False
        try:
            cv2.namedWindow(nombre, cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback(nombre, cb)
            log("Dibujo de recorte: abierto.")
            while not self.fin:
                self.paso()
                ref = self.rend.ref
                base = cv2.resize(ref if ref is not None else np.zeros((OH, OW), np.uint8), (int(OW * E), int(OH * E)))
                img = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
                cap = img.copy()
                suave = self.aj.get("suavizar_dibujo", True)
                curvas = [np.round((suavizar_zona(z) if suave else np.asarray(z, np.float64)) * [OW * E, OH * E]).astype(np.int32) for z in zonas]
                for c_ in curvas:
                    cv2.fillPoly(cap, [c_], (60, 220, 60))
                img = cv2.addWeighted(cap, 0.35, img, 0.65, 0)
                for c_ in curvas:
                    cv2.polylines(img, [c_], True, (60, 255, 60), 2, cv2.LINE_AA)
                pts = [(int(x * OW * E), int(y * OH * E)) for x, y in actual]
                if raton["p"] is not None and pts:
                    cv2.line(img, pts[-1], raton["p"], (0, 200, 255), 1, cv2.LINE_AA)
                if len(pts) > 1:
                    cv2.polylines(img, [np.array(pts, np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
                for q in pts: cv2.circle(img, q, 4, (0, 255, 255), -1)
                for k, t in enumerate(["Clic izq = anadir punto   Clic der = deshacer punto",
                                       "Intro = cerrar esta zona   B = borrar ultima zona   C = borrar todo",
                                       "G = guardar y salir   Esc = cancelar"]):
                    cv2.putText(img, t, (8, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, t, (8, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(nombre, img)
                k = cv2.waitKey(15) & 0xFF
                if k == 13 and len(actual) >= 3:
                    zonas.append(list(actual)); actual.clear()
                elif k in (ord("b"), ord("B"), 8) and zonas:
                    zonas.pop()
                elif k in (ord("c"), ord("C")):
                    zonas.clear(); actual.clear()
                elif k in (ord("g"), ord("G")):
                    if len(actual) >= 3: zonas.append(list(actual)); actual.clear()
                    guardar = True; break
                elif k == 27:
                    break
                try:
                    if cv2.getWindowProperty(nombre, cv2.WND_PROP_VISIBLE) < 1: break
                except Exception:
                    break
        except Exception:
            log("ERROR en el dibujo del recorte:", traceback.format_exc())
        finally:
            try: cv2.destroyWindow(nombre)
            except Exception: pass
            self.dibujando = False; self.rend.completa = False
        if guardar:
            self.aj["poligonos"] = [[[round(float(x), 4), round(float(y), 4)] for x, y in z] for z in zonas if len(z) >= 3]
            self.aj["forma"] = "dibujada" if self.aj["poligonos"] else self.aj["forma"]
            self.hud_hasta = time.time() + 2.5
            if self.panel: self.panel.refrescar()
            log("Recorte dibujado guardado: %d zonas." % len(self.aj["poligonos"]))
        else:
            log("Dibujo de recorte cancelado.")

    def pedir(self):
        self.pedir_fijar = True

    def guardar(self):
        log("Ajustes guardados:", guardar_ajustes(self.aj)); self.hud_hasta = time.time() + 2.5
        if self.panel: self.panel.estado.set(tr("Ajustes guardados."))

    def reset(self):
        self.aj.clear(); self.aj.update(DEFECTO); self.hud_hasta = time.time() + 2.5
        if self.panel: self.panel.refrescar()

    def salir(self):
        self.fin = True
        if getattr(self, "m3d", None) is not None:
            try: self.m3d.cerrar()
            except Exception: pass
        if getattr(self, "gl", None) is not None:
            try: self.gl.cerrar()
            except Exception: pass
        try: self.volante.cerrar()
        except Exception: pass
        if self.panel:
            try: self.panel.root.quit()
            except Exception: pass

    def paso(self):
        """Una vuelta: lee camara, aplica teclas, dibuja y envia. Devuelve False si hay que parar."""
        aj = self.aj
        ahora = time.time()
        self._vigilar_boton(ahora)                    # el boton se atiende siempre, aunque no llegue imagen nueva
        self._paso_cal_gafas(ahora)                   # con las gafas quitadas puede que no lleguen imagenes de las camaras
        frame, nueva = self.cam.leer()
        if frame is None or not nueva:
            if ahora - self.t_prev > 3.0 and not getattr(self, "aviso_sin_imagen", False):
                self.aviso_sin_imagen = True
                log("AVISO: no llega imagen nueva de las camaras desde hace %.0f s (gafas en reposo o puestas boca abajo?)" % (ahora - self.t_prev))
            return None
        if getattr(self, "aviso_sin_imagen", False):
            self.aviso_sin_imagen = False
            log("Vuelve a llegar imagen de las camaras.")
        t0 = time.time()
        if t0 - self.t_prev > 1.0:
            log("PARON: el programa estuvo %.1f s sin recibir imagen de las camaras (t=%.0f s)" % (t0 - self.t_prev, t0 - self.t_inicio))
        dt = min(t0 - self.t_prev, 0.1)
        self.periodo_cam = 0.9 * self.periodo_cam + 0.1 * float(np.clip(t0 - self.t_prev, 0.02, 0.05))
        self.t_prev = t0
        _cambio, ev = aplicar_teclas(aj, self.T, dt)
        if ev == "salir": self.salir(); return False
        if ev == "fijar": self.pedir_fijar = True
        if ev == "guardar": self.guardar()
        if ev == "reset": self.reset()
        if aj != self.prev:
            if aj.get("vol_modelo_mezcla") != self.prev.get("vol_modelo_mezcla") and not aj.get("vol_modelo") \
                    and float(aj.get("vol_modelo_mezcla", 0.0)) > 0.02:
                aj["vol_modelo"] = True                       # mover "Camara <-> modelo" ya quiere decir usar el modelo
            if bool(aj.get("vol_modelo")) != bool(self.prev.get("vol_modelo")):
                log("Volante 3D: %s." % ("activado" if aj.get("vol_modelo") else "desactivado"))
                if aj.get("vol_modelo") and self.panel:
                    self.panel.estado.set(tr("Cargando el volante 3D (unos segundos)..."))
            self.hud_hasta = t0 + 2.5; self.prev = dict(aj)
            if self.panel: self.panel.refrescar()
        M = A = None; H_img = None
        if aj["anclado"]:
            H, ok, recup = self.anc.leer(self.cam.header, t0, self._pose_de_imagen(t0))
            H_img = H if ok else None
            self._estado_gafas(H_img, t0)
            if (recup or getattr(self, "fijar_al_volver", False)) and self.H_fix is not None and not self.pedir_fijar:
                if not getattr(self, "gafas_para_fijar", True):
                    recup = False                            # gafas en la mesa: se fija cuando te las pongas
                    if not getattr(self, "fijar_al_volver", False):
                        self.fijar_al_volver = True
                        log("Seguimiento recuperado con las gafas quitadas: la imagen se fijara cuando te las pongas.")
                elif getattr(self, "fijar_al_volver", False):
                    recup = True; self.fijar_al_volver = False
            if self.pedir_fijar and self.H_fix is not None and t0 - getattr(self, "t_fijado", 0) < 0.5:
                log("Fijar ignorado: se pidio otra vez demasiado pronto (%.1f s)." % (t0 - self.t_fijado))
                self.pedir_fijar = False
            if ok and self.H_fix is None and not self.pedir_fijar and not getattr(self, "gafas_para_fijar", False):
                if not getattr(self, "aviso_fijar_espera", False):
                    self.aviso_fijar_espera = True
                    log("Fijar: espero a que te pongas las gafas (si se fija con ellas en la mesa, todo sale descolocado).")
                    if self.panel: self.panel.estado.set(tr("Ponte las gafas: la imagen se fija al ponertelas."))
            elif ok and (self.H_fix is None or recup or self.pedir_fijar):
                self.t_fijado = t0
                if recup:
                    self.V_mundo = None                      # tras perder el seguimiento el mundo puede haber cambiado
                self.H_fix = H.copy()
                log("Volante FIJADO en el cockpit (%s)." % ("tras perder el seguimiento" if recup else "a peticion" if self.pedir_fijar else "al arrancar"))
                if self.panel and self.pedir_fijar: self.panel.estado.set(tr("Imagen fijada en el cockpit."))
                self.hud_hasta = t0 + 2.5
            self.pedir_fijar = False
            if self.H_fix is not None and H is not None:
                A = self.H_fix @ plano_en_cabeza(aj)
                M = inversa_rigida(H) @ A
            self.region = REGION_COMPLETA
        else:
            self._estado_gafas(self._pose_de_imagen(t0), t0)
        fuera = getattr(self, "gafas_fuera", False)
        self.capa.visible(aj["visible"] and not (aj["anclado"] and self.anc.perdido) and not fuera)
        if fuera:
            return None                                       # gafas quitadas: no se gasta nada (ni procesador ni grafica)
        # limite de envios por segundo con margen (si no, por milisegundos de diferencia se saltaba alguna imagen de la camara)
        if aj["visible"] and (t0 - self.t_envio) >= 0.8 / max(1.0, float(aj["fps_envio"]) if self.capa.gl else min(15.0, float(aj["fps_envio"]))):
            self.t_envio = t0
            hud = "patron" if aj["patron"] else ("inicio" if t0 - self.t_inicio < 12 else ("ajuste" if t0 < self.hud_hasta else None))
            self.region = REGION_COMPLETA if (hud or self.capa.gl or aj["anclado"] or getattr(self, "dibujando", False)) else region_envio(aj)   # con OpenGL la textura tiene siempre el mismo tamano
            masc = None
            self._geo_ref = (A, H_img, t0)
            if aj["modo"] == "normal" and aj.get("ocultar_fondo") and A is not None and not getattr(self, "dibujando", False):
                Hi = H_img if H_img is not None else self._pose_de_imagen(t0); A3 = A
                t_e = time.time()
                masc = self._mascaras_aro(frame, aj, Hi, t0, A)       # solo encima del aro y el hueco de arriba
                self._tiempo("fondo", t_e)
                if aj.get("capturas_diag"):
                    self._captura_diag(frame, Hi, A, masc, t0, exigir_manos=False)
            if aj["modo"] == "manos" and not getattr(self, "dibujando", False):
                A3 = A
                if A3 is None:                                # capa pegada a las gafas: su sitio en el mundo es el de ahora
                    Hn = self.anc._sistema()
                    A3 = None if Hn is None else Hn @ plano_en_cabeza(aj)
                Hi = H_img if H_img is not None else self._pose_de_imagen(t0)
                t_e = time.time()
                masc = self._mascaras_manos(frame, aj, Hi, t0, A3)
                self._tiempo("manos", t_e)
                if aj.get("capturas_diag"):
                    self._captura_diag(frame, Hi, A3, masc, t0)
                if masc is None:
                    masc = [np.zeros((OH, OW), np.uint8)] * 2        # hasta que haya manos o volante: nada
            t_e = time.time()
            out = self._componer(frame, aj, M, masc)
            self._tiempo("imagen", t_e)
            if aj["modo"] == "normal" and self._modelo_listo(aj) and A is not None and out.shape[:2] == (OH, 2 * OW) \
                    and not getattr(self, "dibujando", False):
                # camara con recorte: el volante 3D encima de la imagen, tus manos encima del volante
                try:
                    capa = self._capa_modelo(aj, A, self._t_imagen(aj, t0))
                except Exception as e:
                    capa = None; self.gl_fallo = True
                    log("Volante 3D: error dibujando (%r). Se desactiva." % (e,))
                if capa is not None:
                    t_m = time.time()
                    ms = getattr(self, "manos_solas", None) if masc is not None else None
                    cis = [i if aj["mono"] == 0 else aj["mono"] - 1 for i in (0, 1)]
                    orden = [cis[1], cis[0]] if aj["intercambiar"] else cis
                    out = volante_en_recorte(out, capa, [ms[orden[0]], ms[orden[1]]] if ms is not None else [None, None])
                    self.t_mezcla = getattr(self, "t_mezcla", 0.0) + time.time() - t_m
            if aj["modo"] == "manos" and masc is not None and self._modelo_listo(aj) and out.shape[:2] == (OH, 2 * OW):
                try:
                    capa = self._capa_modelo(aj, A3, self._t_imagen(aj, t0))
                except Exception as e:
                    capa = None; self.gl_fallo = True
                    log("Volante 3D: error dibujando (%r). Se desactiva." % (e,))
                if capa is not None:                         # las manos (camara) por encima del volante 3D
                    t_m = time.time()
                    ms = getattr(self, "manos_solas", None)
                    if ms is not None and ms[0] is not None and ms[1] is not None:
                        cis = [i if aj["mono"] == 0 else aj["mono"] - 1 for i in (0, 1)]
                        orden = [cis[1], cis[0]] if aj["intercambiar"] else cis      # que camara hay en cada mitad
                        out = mezclar_volante(out, capa, [ms[orden[0]], ms[orden[1]]], float(aj.get("vol_modelo_mezcla", 1.0)))
                    else:
                        out = sobre(out, capa)
                    self.t_mezcla = getattr(self, "t_mezcla", 0.0) + time.time() - t_m
            if aj.get("ver_regla") and A is not None:
                try:
                    self._dibujar_regla(out, aj, A, H_img if H_img is not None else self._pose_de_imagen(t0))
                except Exception as e:
                    log("No se pudo dibujar la regla:", repr(e)); aj["ver_regla"] = False
            if hud:
                at = resumen(aj) if hud == "ajuste" else None
                dibujar_hud(out, aj, hud, at, con_texto=getattr(self, "aviso", None) is None)
                if self._aviso_frame is None:
                    ti, li = textos_hud(hud, at)
                    self._avisar(None, ti, li, (90, 200, 255, 255))
            if getattr(self, "aviso", None):
                try:
                    self.aviso.mostrar(*(self._aviso_frame or (None,)))
                except Exception as e:
                    log("Panel de avisos: error (%r). Vuelvo a pintarlos sobre la imagen." % (e,)); self.aviso.cerrar(); self.aviso = None
            self._aviso_frame = None
            prev = self.out_prev
            fundir = (aj.get("fundido", True) and prev is not None and prev.shape == out.shape and t0 - self.t_out_prev < 0.1)
            self.envio.poner(out, aj["voltear"], prev if fundir else None, self.periodo_cam)
            self.out_prev = out; self.t_out_prev = t0
        self.capa.geometria(aj, ancho_capa(aj["dist"]), self.region, A)
        self.acum += time.time() - t0; self.n += 1
        self.proc_ema = 0.9 * self.proc_ema + 0.1 * (time.time() - t0)
        if self.g0 and time.time() - self.t_gpu > 5:
            self.t_gpu = time.time(); g = memoria_gpu()
            if g:
                extra = (" | uso %.0f %% | %.0f C | %.0f W" % (g[2], g[3], g[4])) if len(g) >= 5 else ""
                log("Grafica: usada %.0f MB de %.0f (desde el arranque %+.0f MB)%s" % (g[0], g[1], g[0] - self.g0[0], extra))
                if g[0] > 0.97 * g[1] and not getattr(self, "avisado_vram", False):
                    self.avisado_vram = True
                    log("AVISO: la memoria de la grafica esta casi llena (%.0f de %.0f MB). Puede ir lento o inestable." % (g[0], g[1]))
                if g[0] - self.g0[0] > LIMITE_SUBIDA_MB and not getattr(self, "avisado_subida", False):
                    self.avisado_subida = True
                    log("AVISO: la memoria de la grafica ha subido %+.0f MB desde el arranque (puede ser iRacing cargando). No se cierra nada." % (g[0] - self.g0[0]))
        if time.time() - self.t_stat > 5:
            fps = self.n / (time.time() - self.t_stat); ms = 1000 * self.acum / max(self.n, 1)
            log("Capa: %.1f imagenes/s, %.1f ms de proceso por imagen, fallos de envio: %d" % (fps, ms, self.capa.total_fallos))
            if self.panel: self.panel.rendimiento(fps, ms, self.capa.total_fallos)
            if self.tiempos:
                n_ = max(self.n, 1)
                log("Tiempo por imagen: " + ", ".join("%s %.1f ms" % (k, 1000 * v / n_) for k, v in self.tiempos.items()))
                self.tiempos = {}
            if len(self.intervalos) > 10:
                iv = np.array(self.intervalos) * 1000.0
                log("Ritmo de envio: cada %.1f ms de media, irregularidad %.1f ms, %d saltos de mas de 45 ms."
                    % (iv.mean(), iv.std(), int((iv > 45).sum())))
            self.intervalos = []
            if getattr(self, "n3d", 0):
                log("Volante 3D: dibujo %.1f ms, mezcla %.1f ms por imagen." % (1000 * self.t_dibujo3d / self.n3d, 1000 * getattr(self, "t_mezcla", 0.0) / self.n3d))
                self.n3d = 0; self.t_dibujo3d = 0.0; self.t_mezcla = 0.0
            self.t_stat = time.time(); self.n = 0; self.acum = 0.0
        return True

    def bucle_tk(self):
        if self.fin:
            return
        try:
            r = self.paso()
        except Exception:
            log("ERROR:", traceback.format_exc()); self.salir(); return
        if r is False:
            return
        self.panel.root.after(2 if r is None else 1, self.bucle_tk)

    def correr(self):
        try:
            if self.panel:
                self.panel.root.after(10, self.bucle_tk)
                self.panel.root.mainloop()
            else:
                while not self.fin:
                    r = self.paso()
                    if r is False: break
                    if r is None: time.sleep(0.004)
        except KeyboardInterrupt:
            pass
        except Exception:
            log("ERROR:", traceback.format_exc())
        finally:
            guardar_ajustes(self.aj)
            if getattr(self, "aviso", None): self.aviso.cerrar()
            self.envio.parar()
            self.capa.cerrar(); self.cam.cerrar()
            if self.panel:
                try: self.panel.root.destroy()
                except Exception: pass
            log("Overlay cerrado. Ajustes guardados.")

def sobre(a, b):
    """Imagen RGBA 'a' (manos de la camara) por encima de 'b' (volante 3D). Solo se trabaja en el recuadro del volante
    de cada ojo (antes un solo recuadro para los dos ojos: abarcaba casi toda la imagen)."""
    res = None; W = b.shape[1] // 2
    for e in (0, 1):
        sb = b[:, e * W:(e + 1) * W]
        x, y, w, h = cv2.boundingRect(cv2.resize(np.ascontiguousarray(sb[..., 3]), (W // 8, b.shape[0] // 8), interpolation=cv2.INTER_AREA))
        if w == 0 or h == 0:
            continue
        x0, y0 = max(0, x * 8 - 8) + e * W, max(0, y * 8 - 8)
        x1, y1 = min(W, (x + w) * 8 + 8) + e * W, min(b.shape[0], (y + h) * 8 + 8)
        if res is None:
            res = a.copy()
        res[y0:y1, x0:x1] = _sobre(np.ascontiguousarray(a[y0:y1, x0:x1]), np.ascontiguousarray(b[y0:y1, x0:x1]))
    return a if res is None else res

def volante_en_recorte(a, b, manos):
    """Modo camara con recorte: el volante 3D (b, RGBA) POR ENCIMA de la imagen de la camara (a), salvo donde estan
    tus manos (manos: mascara de cada mitad, izquierda y derecha), que quedan por encima del modelo.
    Solo se trabaja en el recuadro del volante de cada ojo."""
    res = None; W = b.shape[1] // 2
    for e in (0, 1):
        sb = b[:, e * W:(e + 1) * W]
        x, y, w, h = cv2.boundingRect(cv2.resize(np.ascontiguousarray(sb[..., 3]), (W // 8, b.shape[0] // 8), interpolation=cv2.INTER_AREA))
        if w == 0 or h == 0:
            continue
        x0, y0 = max(0, x * 8 - 8), max(0, y * 8 - 8)
        x1, y1 = min(W, (x + w) * 8 + 8), min(b.shape[0], (y + h) * 8 + 8)
        if res is None:
            res = a.copy()
        ra = np.ascontiguousarray(a[y0:y1, e * W + x0:e * W + x1]); rb = np.ascontiguousarray(b[y0:y1, e * W + x0:e * W + x1])
        mh = manos[e]
        wb = rb[..., 3] if mh is None or mh.shape != (b.shape[0], W) else \
            cv2.multiply(rb[..., 3], cv2.subtract(255, np.ascontiguousarray(mh[y0:y1, x0:x1])), scale=1.0 / 255.0)
        res[y0:y1, e * W + x0:e * W + x1] = _encima(ra, rb, wb)
    return a if res is None else res

def _encima(a, b, w):
    """b encima de a con opacidad w (8 bits)."""
    inv = cv2.subtract(255, w)
    w3 = cv2.merge((w, w, w)); i3 = cv2.merge((inv, inv, inv))
    rgb = cv2.add(cv2.multiply(a[..., :3], i3, scale=1.0 / 255.0), cv2.multiply(b[..., :3], w3, scale=1.0 / 255.0))
    return np.dstack([rgb, cv2.max(np.ascontiguousarray(a[..., 3]), w)])

def _sobre(a, b):
    aa = a[..., 3]; ab = b[..., 3]
    inv = cv2.subtract(255, aa)
    wb = cv2.multiply(ab, inv, scale=1.0 / 255.0)                 # cuanto se ve del volante 3D
    alfa = cv2.add(aa, wb)
    a3 = cv2.merge((aa, aa, aa)); w3 = cv2.merge((wb, wb, wb))
    rgb = cv2.add(cv2.multiply(a[..., :3], a3, scale=1.0 / 255.0), cv2.multiply(b[..., :3], w3, scale=1.0 / 255.0))
    # normalizar donde la suma de pesos no llega a 255 (bordes suaves)
    al3 = cv2.merge((alfa, alfa, alfa))
    rgb = cv2.divide(rgb, al3, scale=255.0)
    return cv2.merge((rgb[..., 0], rgb[..., 1], rgb[..., 2], alfa))

def mezclar_volante(a, b, manos, s):
    """Volante 3D 'a medias' con la camara. a: imagen de la camara (manos + volante), b: volante 3D (RGBA),
    manos: mascara de solo las manos de cada mitad (izquierda, derecha), s: 0 = camara ... 1 = modelo.
    s = 0,5: el modelo con la luz y las sombras de la camara (el detalle -bordes, botones- es del modelo).
    Las manos de la camara siempre por encima. Solo se trabaja en el recuadro del volante."""
    s = float(np.clip(s, 0.0, 1.0))
    W = a.shape[1] // 2
    if manos[0].shape != (a.shape[0], W) or manos[1].shape != (a.shape[0], W):
        return sobre(a, b)
    res = a.copy()
    for e in (0, 1):                                                # cada ojo con su propio recuadro (mucho menos trabajo)
        sa = a[:, e * W:(e + 1) * W]; sb = b[:, e * W:(e + 1) * W]; mh = manos[e]
        solo_vol = cv2.max(sb[..., 3], cv2.subtract(np.ascontiguousarray(sa[..., 3]), mh))   # donde hay volante
        x, y, w, h = cv2.boundingRect(cv2.resize(solo_vol, (W // 8, sb.shape[0] // 8), interpolation=cv2.INTER_AREA))
        if w == 0 or h == 0:
            continue
        x0, y0 = max(0, x * 8 - 8), max(0, y * 8 - 8); x1, y1 = min(W, (x + w) * 8 + 8), min(sb.shape[0], (y + h) * 8 + 8)
        res[y0:y1, e * W + x0:e * W + x1] = _mezclar_recuadro(sa[y0:y1, x0:x1], sb[y0:y1, x0:x1], mh[y0:y1, x0:x1], s)
    return res

def _mezclar_recuadro(a8, b8, h8, s):
    """Todo en enteros de 8 bits con OpenCV (rapido); solo el mapa de luz, a 1/4 de resolucion, en decimales.
    Los colores se llevan 'premultiplicados' por su opacidad hasta el final (una sola division)."""
    k = 1.0 / 255.0
    C8 = cv2.cvtColor(a8, cv2.COLOR_RGBA2RGB); M8 = cv2.cvtColor(b8, cv2.COLOR_RGBA2RGB)
    Ca = np.ascontiguousarray(a8[..., 3]); Ma = np.ascontiguousarray(b8[..., 3])
    Ha = cv2.min(Ca, h8)                                            # manos (encima de todo)
    cam = cv2.subtract(Ca, Ha)                                      # volante de la camara (sin las manos)    tres = lambda z: cv2.merge((z, z, z))
    h, w = Ca.shape
    if s < 0.999:
        # la luz es lo "lento" de la imagen: se calcula a 1/4 de resolucion (casi gratis) y se amplia
        pq = (max(1, w // 4), max(1, h // 4))
        peq = lambda z: cv2.resize(z, pq, interpolation=cv2.INTER_AREA).astype(np.float32)
        sig = max(0.75, 1.5 * OW / 640.0)
        bl = lambda z: cv2.GaussianBlur(z, (0, 0), sig)
        Lc = peq(cv2.cvtColor(a8, cv2.COLOR_RGBA2GRAY)); Lm = peq(cv2.cvtColor(b8, cv2.COLOR_RGBA2GRAY))
        ca = peq(cam); ma = peq(Ma)
        bca = bl(ca); bma = bl(ma)
        luz_c = bl(Lc * ca) / np.maximum(bca, 1.0); luz_m = bl(Lm * ma) / np.maximum(bma, 1.0)
        gan = np.where(bca > 50.0, np.clip(luz_c / np.maximum(luz_m, 5.0), 0.25, 3.98), 1.0)
        gan8 = cv2.resize(cv2.convertScaleAbs(gan, alpha=64.0), (w, h), interpolation=cv2.INTER_LINEAR)   # 64 = x1
        relit = cv2.multiply(M8, tres(gan8), scale=1.0 / 64.0)
    else:
        relit = M8
    if s <= 0.5:
        t = 2.0 * s
        p1 = cv2.convertScaleAbs(cam, alpha=1.0 - t); p2 = cv2.convertScaleAbs(Ma, alpha=t)
        aw = cv2.add(p1, p2)
        prem = cv2.add(cv2.multiply(C8, tres(p1), scale=k), cv2.multiply(relit, tres(p2), scale=k))
    else:
        t = 2.0 * s - 1.0
        aw = Ma
        prem = cv2.multiply(cv2.addWeighted(relit, 1.0 - t, M8, t, 0.0), tres(Ma), scale=k)
    resto = cv2.subtract(255, Ha)
    af = cv2.add(Ha, cv2.multiply(resto, aw, scale=k))
    prem = cv2.add(cv2.multiply(C8, tres(Ha), scale=k), cv2.multiply(prem, tres(resto), scale=k))
    rgb = cv2.divide(prem, tres(af), scale=255.0)
    return cv2.merge((rgb[..., 0], rgb[..., 1], rgb[..., 2], af))

def _pitido(frec=1000, dur=150):
    if os.environ.get("VRHANDS_SIN_SONIDO"):              # pruebas automaticas: sin pitidos
        return
    try:
        import winsound
        winsound.Beep(int(frec), int(dur))
    except Exception:
        pass

def aviso(texto):
    """Ventana de aviso de Windows (el programa se abre sin consola, asi el usuario ve los errores)."""
    try:
        ctypes.windll.user32.MessageBoxW(None, texto, "VR Real Hands", 0x30)
    except Exception:
        pass

def ejecutar():
    try:
        # Windows por defecto "despierta" los programas cada 15,6 ms: con eso las imagenes salen a golpes irregulares.
        # Con 1 ms cada imagen de la camara se procesa y envia en cuanto llega, a ritmo constante.
        ctypes.windll.winmm.timeBeginPeriod(1)
        log("Temporizador de Windows a 1 ms (ritmo de imagenes constante).")
    except Exception:
        pass
    try:
        # Windows 11 frena los programas que NO estan en primer plano (modo de ahorro "EcoQoS") y les ignora el
        # temporizador de 1 ms: con el juego delante la imagen iba a tirones. Se le dice que a este no lo frene.
        # Solo cambia como reparte Windows el procesador: no gasta mas.
        from ctypes import wintypes as _W
        class _FRENO(ctypes.Structure):
            _fields_ = [("Version", _W.ULONG), ("ControlMask", _W.ULONG), ("StateMask", _W.ULONG)]
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = _W.HANDLE
        k32.SetProcessInformation.argtypes = [_W.HANDLE, ctypes.c_int, ctypes.c_void_p, _W.DWORD]
        k32.SetProcessInformation.restype = _W.BOOL
        fr = _FRENO(1, 0x1 | 0x4, 0)                 # velocidad + temporizador; estado 0 = sin freno
        ok1 = bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(fr), ctypes.sizeof(fr)))
        log("Segundo plano: freno de ahorro de Windows quitado: %s." % ok1)
    except Exception as e:
        log("Segundo plano: no se pudo quitar el freno de Windows (%r)." % (e,))
    try:
        f = aplicar_resolucion(float(cargar_ajustes().get("resolucion", 1.0)))
        log("Resolucion de la capa: %dx%d por ojo (x%.1f)" % (OW, OH, f))
    except Exception as e:
        log("No se pudo aplicar la resolucion (%r); uso 640x480." % (e,)); aplicar_resolucion(1.0)
    try:
        app = App()
    except Exception as e:
        log("ERROR abriendo las camaras / SteamVR:", repr(e))
        log("Comprueba que SteamVR esta abierto, que Rectus esta cerrado y que las camaras estan activadas en SteamVR.")
        aviso(tr("No se pudo arrancar VR Real Hands.\n\nComprueba que SteamVR esta abierto, que Rectus esta cerrado "
              "y que las camaras estan activadas en SteamVR.\n\nDetalle: %r") % (e,))
        return
    try:
        app.correr()
    except Exception:
        log("ERROR:", traceback.format_exc())
        aviso(tr("VR Real Hands se ha cerrado por un error. Los detalles estan en diagnostico.txt."))

def lector_volante_aqui():
    """Modo lector del volante (lo usa el .exe: se lanza a si mismo con --lector-volante)."""
    if sys.stdout is None:                                  # .exe sin consola: la salida va al tubo del programa principal
        import msvcrt
        h = ctypes.windll.kernel32.GetStdHandle(-11)
        sys.stdout = open(msvcrt.open_osfhandle(h, 0), "w", encoding="utf-8", buffering=1)
    import lector_volante
    try:
        lector_volante.main()
    except Exception:
        lector_volante.salida("LOG", tr("ERROR en el lector del volante: ") + traceback.format_exc().replace("\n", " | "))

def comprobar():
    """--comprobar: carga todas las piezas (sin abrir SteamVR) y lo apunta en diagnostico.txt. Codigo 0 = todo bien."""
    fallos = []
    def paso(nombre, f):
        try:
            t = time.time(); r = f(); log("Comprobar: %s OK (%.0f ms)%s" % (nombre, 1000 * (time.time() - t), "" if r is None else " " + str(r)))
        except Exception as e:
            fallos.append(nombre); log("Comprobar: %s FALLA: %r" % (nombre, e))
    def mp_():
        import manos
        import mediapipe as mp
        with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1) as h:
            h.process(np.zeros((480, 640, 3), np.uint8))
    def gl_():
        import glfw
        if not glfw.init(): raise RuntimeError("glfw.init")
        glfw.terminate()
    paso(tr("OpenCV"), lambda: cv2.__version__)
    paso(tr("MediaPipe (deteccion de manos)"), mp_)
    paso(tr("OpenVR"), lambda: __import__("openvr") and None)
    paso(tr("OpenGL (volante 3D)"), gl_)
    paso(tr("Volante 3D"), lambda: __import__("volante3d") and __import__("gl3d") and None)
    log("Comprobar: %s" % ("TODO BIEN" if not fallos else "FALLAN: " + ", ".join(fallos)))
    return 0 if not fallos else 1

if __name__ == "__main__":
    if "--lector-volante" in sys.argv:
        lector_volante_aqui()
    elif "--comprobar" in sys.argv:
        sys.exit(comprobar())
    else:
        ejecutar()
