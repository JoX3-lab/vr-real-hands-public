# VR Real Hands

*[Read in English](README.en.md)*

**⬇️ [Descargar la última versión (Windows, .zip)](https://github.com/JoX3-lab/vr-real-hands-public/releases/latest)**

Ve tus manos y tu volante reales dentro de la realidad virtual en simuladores de carreras, usando las cámaras frontales de tu visor Funciona con visores con cámaras en blanco y negro, incluidos los Windows Mixed Reality antiguos (con el driver Oasis), y con cualquier otro cuyas cámaras se vean en SteamVR.

La app está en **español e inglés** (sigue el idioma de Windows; se cambia en *Avanzado > Idioma / Language* y se aplica al reabrir).

🎬 **[Míralo funcionando (clip)](https://kick.com/jox3/clips/clip_01M970MY0M5E143N4V51PCEC7C)**

**Estado:** v2.0, la mejor versión hasta ahora. Sigue en desarrollo: puede tener fallos.

## Qué hace

- Muestra la imagen de las cámaras del visor como una capa de SteamVR, fija en el cockpit.
- Dos modos:
  - **Cámara con recorte:** la imagen dentro de una zona que eliges (elipse, rectángulo o dibujada a mano).
  - **Cámaras y volante:** solo tus manos y el volante, detectados automáticamente.
- Calibración del volante apoyando las gafas en el aro (3 puntos).
- **Ocultar lo que estorba (cámara con recorte):** se oculta lo que se ve por encima del aro y el hueco de arriba de dentro del aro (gira con el volante), para ver el salpicadero del juego. Tus manos se siguen viendo (detector de manos). Sin medir ni aprender el fondo: unos 3-4 ms por imagen.
- Opción de usar un modelo 3D propio del volante (`.glb`), con un deslizador entre la imagen de la cámara y el modelo.

## Uso (versión empaquetada)

1. Descomprime la carpeta `VRRealHands` donde quieras.
2. Abre SteamVR (con la cámara del visor activada) y cierra cualquier otro programa que use las cámaras (por ejemplo, Rectus).
3. Abre `VRRealHands.exe`, ponte las gafas y pulsa **FIJAR IMAGEN AQUÍ**.

Más detalles y avisos de seguridad en [LEEME.txt](LEEME.txt). Si algo falla, el registro está en `diagnostico.txt`.
`VRRealHands.exe --comprobar` carga todas las piezas sin abrir SteamVR y escribe el resultado en `diagnostico.txt`.

## Desarrollo

- Python 3.11 con: `numpy<2`, `mediapipe==0.10.14`, `opencv-contrib-python`, `openvr`, `glfw`, `PyOpenGL` (y `pyinstaller` para empaquetar).
- Ejecutar desde el código: `ABRIR_VR_REAL_HANDS.bat` (usa `..\venv`).
- Empaquetar: `EMPAQUETAR.bat` → `dist\VRRealHands\VRRealHands.exe`.

| Archivo | Qué hace |
|---|---|
| `vrhands.py` | Programa principal: cámara, reproyección, recorte, ventana, botón, volante 3D, envío a SteamVR. |
| `manos.py` | Detección de manos (MediaPipe) en 3D y máscaras de manos y volante. |
| `ocultar_aro.py` | Zona a ocultar: por encima del aro y el hueco de arriba. |
| `gpu_imagen.py` | Procesado de la imagen con la tarjeta gráfica. |
| `idioma.py` | Textos en inglés (la app se escribe en español y se traduce aquí). |
| `base.py` | Registro, lectura de la cámara y geometría de las cámaras. |
| `gl3d.py`, `volante3d.py` | Dibujo del volante 3D (`.glb`) con OpenGL. |
| `lector_volante.py` | Lectura de botones y eje del volante (Raw Input, solo escucha). |

## Archivos que no se suben

Los ajustes, la calibración y el registro son de cada PC (ver `.gitignore`). Los modelos 3D de terceros no se incluyen.

## Directos

Hago pruebas de la app en directo mientras corro en simuladores. Si quieres verla funcionando, preguntar o dar ideas, pásate:

📺 [Twitch](https://www.twitch.tv/jox3) · [YouTube](https://www.youtube.com/channel/UCfFFCDoodHKFVwoSWy1ccnA) · [Kick](https://kick.com/jox3)

## Licencia

© 2026 JoX3-lab. Publicado con la licencia [PolyForm Noncommercial 1.0.0](LICENSE.md): puedes usarlo, probarlo y modificarlo **sin fines comerciales**. Cualquier uso comercial (venderlo, incluirlo en un producto o servicio de pago, etc.) necesita permiso por escrito del autor.
