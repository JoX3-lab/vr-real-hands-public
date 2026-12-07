# -*- mode: python ; coding: utf-8 -*-
# Empaquetado de VR Real Hands en una carpeta con VRRealHands.exe (PyInstaller).
# Se crea con EMPAQUETAR.bat. Resultado: dist\VRRealHands\ (se comprime en un .zip para la alfa).
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

datos = collect_data_files("mediapipe", includes=["**/*.tflite", "**/*.binarypb", "**/*.txt"])
datos += [("LEEME.txt", "."), ("README.en.md", "."), ("LICENSE.md", ".")]
binarios = collect_dynamic_libs("mediapipe") + collect_dynamic_libs("openvr") + collect_dynamic_libs("glfw")

a = Analysis(
    ["vrhands.py"],
    pathex=[],
    binaries=binarios,
    datas=datos,
    hiddenimports=["idioma", "manos", "ocultar_aro", "gl3d", "gpu_imagen", "volante3d", "lector_volante",
                   "OpenGL.platform.win32", "OpenGL.arrays.numpymodule", "OpenGL.arrays.ctypesarrays"],
    excludes=["jax", "jaxlib", "pygame", "torch", "tensorflow", "IPython", "notebook", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="VRRealHands",
    console=False,               # sin ventana negra; los errores van a diagnostico.txt y a un aviso de Windows
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="VRRealHands")
