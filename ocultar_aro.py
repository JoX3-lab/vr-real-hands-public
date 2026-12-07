# VR Real Hands - Ocultar solo lo que estorba: lo que se ve POR ENCIMA del aro y el HUECO de arriba de dentro del aro.
#
# Idea (mucho mas simple y barata que medir y aprender todo el fondo):
#  - La zona a ocultar se calcula con la calibracion del volante (no se detecta en cada imagen: el borde del aro no
#    baila). Por fuera: desde 1 cm fuera del aro hacia arriba. Por dentro: el hueco de arriba, por encima de los
#    radios, y gira con el volante (angulo del MOZA).
#  - Dentro de esa zona solo se ven tus manos (detector de manos). Comparar las dos camaras se probo y daba por
#    "cerca" trozos de fondo: se quito.
#  - Todo en una rejilla pequena sobre el plano del volante (4 mm por celda), solo donde hace falta.
import numpy as np
import cv2

PASO = 0.004                       # m por celda de la rejilla
X0, X1 = -0.42, 0.42               # zona de la rejilla en el plano del volante (m; x a la derecha, y hacia arriba)
Y0, Y1 = -0.20, 0.38
NX = int(round((X1 - X0) / PASO)); NY = int(round((Y1 - Y0) / PASO))
_xs = X0 + (np.arange(NX) + 0.5) * PASO
_ys = Y1 - (np.arange(NY) + 0.5) * PASO          # fila 0 = arriba
GX, GY = np.meshgrid(_xs, _ys)
GR = np.hypot(GX, GY)


def zona(diam_cm, ang, desde_cm=0.0, radios_cm=4.0, tubo_cm=3.0, margen_cm=0.3, suave_cm=2.5, suave_aro_cm=0.8, dentro_cm=0.5):
    """Celdas a ocultar (bool NY x NX): por fuera del aro (desde 'margen' fuera del borde, por encima de 'desde' cm
    sobre el centro) y el hueco de dentro por encima de los radios ('radios' cm sobre el centro, girando con el
    volante; ang en radianes, + = antihorario visto por el piloto)."""
    Ro = diam_cm / 200.0; Ri = Ro - tubo_cm / 100.0
    # por fuera: borde difuminado hacia FUERA del aro (empieza a 'margen' del aro: el aro no se emborrona) y hacia
    # arriba desde la altura 'desde'; devuelve 0..1 (1 = oculto)
    sv = max(suave_cm, 0.1) / 100.0
    sa_ = max(suave_aro_cm, 0.1) / 100.0       # junto al aro, poco: si no se ve una franja de fondo pegada
    fuera = np.clip((GR - Ro - margen_cm / 100.0) / sa_, 0, 1) * np.clip((GY - desde_cm / 100.0) / sv, 0, 1)
    ca, sa = np.cos(-ang), np.sin(-ang)            # al sistema del volante girado
    yr = sa * GX + ca * GY
    hueco = (GR < Ri - dentro_cm / 100.0) & (yr > radios_cm / 100.0)   # dentro_cm: separacion del borde de dentro del aro
    return np.maximum(fuera, hueco.astype(np.float32)).astype(np.float32)


def esquinas(V):
    """Esquinas (mundo) de la rejilla: arriba-izquierda, arriba-derecha, abajo-derecha, abajo-izquierda."""
    C = V[:3, 3]; r = V[:3, 0]; u = V[:3, 1]
    return np.array([C + X0 * r + Y1 * u, C + X1 * r + Y1 * u, C + X1 * r + Y0 * u, C + X0 * r + Y0 * u])

RECT = np.float32([[0, 0], [NX, 0], [NX, NY], [0, NY]])


# puntos (5 x 5) de la rejilla para la perspectiva: si alguna esquina no se puede proyectar se usan los demas
_fx, _fy = np.meshgrid(np.linspace(0, 1, 5), np.linspace(0, 1, 5))
PUNTOS_REJ = np.float32(np.stack([_fx.ravel() * NX, _fy.ravel() * NY], 1))


def PUNTOS(V):
    C = V[:3, 3]; r = V[:3, 0]; u = V[:3, 1]
    x = X0 + _fx.ravel() * (X1 - X0); y = Y1 - _fy.ravel() * (Y1 - Y0)
    return C[None, :] + x[:, None] * r[None, :] + y[:, None] * u[None, :]
