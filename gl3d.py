# -*- coding: utf-8 -*-
"""Dibujo del modo 3D con la TARJETA GRAFICA (OpenGL), en vez de con el procesador.

- Contexto OpenGL propio e invisible (glfw en Windows; EGL en Linux para las pruebas).
- Las mallas (modelo3d.py) se suben cada imagen y se dibujan con luz por pixel y antialiasing (MSAA 4x).
- Cada ojo se dibuja con una proyeccion "fuera de eje" sobre el plano de la capa (estereo correcto), los dos en una
  sola imagen de 2*OW x OH, que se lee de vuelta y se envia a SteamVR como hasta ahora.
Solo funciones de OpenGL 3.3 llamadas con ctypes (no hace falta instalar nada).
"""
import ctypes, sys
import numpy as np
from base import log

GL_FLOAT, GL_UNSIGNED_INT, GL_UNSIGNED_BYTE, GL_TRIANGLES = 0x1406, 0x1405, 0x1401, 0x0004
GL_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER, GL_STREAM_DRAW = 0x8892, 0x8893, 0x88E0
GL_VERTEX_SHADER, GL_FRAGMENT_SHADER, GL_COMPILE_STATUS, GL_LINK_STATUS = 0x8B31, 0x8B30, 0x8B81, 0x8B82
GL_FRAMEBUFFER, GL_READ_FRAMEBUFFER, GL_DRAW_FRAMEBUFFER, GL_RENDERBUFFER = 0x8D40, 0x8CA8, 0x8CA9, 0x8D41
GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT, GL_RGBA8, GL_DEPTH_COMPONENT24 = 0x8CE0, 0x8D00, 0x8058, 0x81A6
GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_DEPTH_TEST, GL_RGBA, GL_NEAREST = 0x4000, 0x0100, 0x0B71, 0x1908, 0x2600
GL_FRAMEBUFFER_COMPLETE, GL_MULTISAMPLE, GL_CULL_FACE = 0x8CD5, 0x809D, 0x0B44

VS = b"""#version 330
layout(location=0) in vec3 pos; layout(location=1) in vec3 nrm; layout(location=2) in vec3 col;
uniform mat4 MVP; uniform mat4 M;
out vec3 vpos; out vec3 vnrm; out vec3 vcol;
void main(){ vec4 w = M*vec4(pos,1.0); vpos=w.xyz; vnrm=nrm; vcol=col; gl_Position = MVP*vec4(pos,1.0); }
"""
FS = b"""#version 330
in vec3 vpos; in vec3 vnrm; in vec3 vcol;
uniform vec3 ojo; uniform vec3 luz;
out vec4 frag;
void main(){
  vec3 n = normalize(vnrm); vec3 v = normalize(ojo - vpos);
  if (dot(n, v) < 0.0) n = -n;
  float dif = max(dot(n, luz), 0.0);
  float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
  vec3 h = normalize(luz + v); float esp = pow(max(dot(n, h), 0.0), 32.0);
  vec3 c = vcol * (0.30 + 0.80*dif) + 0.16*rim + 0.25*esp;
  frag = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

VS_TEX = b"""#version 330
layout(location=0) in vec3 pos; layout(location=1) in vec3 nrm; layout(location=2) in vec2 uv;
uniform mat4 MVP; uniform mat4 M;
out vec3 vpos; out vec3 vnrm; out vec2 vuv; out float vz;
void main(){ vec4 w = M*vec4(pos,1.0); vpos=w.xyz; vnrm=mat3(M)*nrm; vuv=uv; vz=pos.z; gl_Position = MVP*vec4(pos,1.0); }
"""
FS_TEX = b"""#version 330
in vec3 vpos; in vec3 vnrm; in vec2 vuv; in float vz;
uniform vec3 ojo; uniform vec3 luz; uniform sampler2D tex; uniform float brillo; uniform float corte; uniform float lado;
out vec4 frag;
void main(){
  if (vz * lado < -corte) discard;      // lo que esta mas alla de 'corte' por detras del aro (base, anclaje) no se dibuja
  vec3 n = normalize(vnrm); vec3 v = normalize(ojo - vpos);
  if (dot(n, v) < 0.0) n = -n;
  float dif = max(dot(n, luz), 0.0);
  vec3 h = normalize(luz + v); float esp = pow(max(dot(n, h), 0.0), 40.0);
  vec3 base = texture(tex, vuv).rgb * brillo;
  vec3 c = base * (0.45 + 0.75*dif) + 0.12*esp;
  frag = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""
GL_TEXTURE_2D, GL_TEXTURE0, GL_RGB, GL_LINEAR, GL_LINEAR_MIPMAP_LINEAR = 0x0DE1, 0x84C0, 0x1907, 0x2601, 0x2703
GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER, GL_STATIC_DRAW, GL_UNPACK_ALIGNMENT = 0x2801, 0x2800, 0x88E4, 0x0CF5
GL_PIXEL_PACK_BUFFER, GL_STREAM_READ, GL_MAP_READ_BIT = 0x88EB, 0x88E1, 0x0001

class _GL:
    """Carga las funciones de OpenGL que hacen falta con la funcion de busqueda del sistema."""
    FUNCS = {
        "glViewport": (None, [ctypes.c_int] * 4), "glClearColor": (None, [ctypes.c_float] * 4),
        "glClear": (None, [ctypes.c_uint]), "glEnable": (None, [ctypes.c_uint]), "glDisable": (None, [ctypes.c_uint]),
        "glReadPixels": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]),
        "glDrawElements": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p]),
        "glGetError": (ctypes.c_uint, []), "glFinish": (None, []),
        "glGenFramebuffers": (None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
        "glBindFramebuffer": (None, [ctypes.c_uint, ctypes.c_uint]),
        "glGenRenderbuffers": (None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
        "glBindRenderbuffer": (None, [ctypes.c_uint, ctypes.c_uint]),
        "glRenderbufferStorageMultisample": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_int]),
        "glRenderbufferStorage": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_int]),
        "glFramebufferRenderbuffer": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]),
        "glCheckFramebufferStatus": (ctypes.c_uint, [ctypes.c_uint]),
        "glBlitFramebuffer": (None, [ctypes.c_int] * 8 + [ctypes.c_uint, ctypes.c_uint]),
        "glDeleteFramebuffers": (None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
        "glDeleteRenderbuffers": (None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
        "glCreateShader": (ctypes.c_uint, [ctypes.c_uint]),
        "glShaderSource": (None, [ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p]),
        "glCompileShader": (None, [ctypes.c_uint]),
        "glGetShaderiv": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]),
        "glGetShaderInfoLog": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p]),
        "glCreateProgram": (ctypes.c_uint, []), "glAttachShader": (None, [ctypes.c_uint, ctypes.c_uint]),
        "glLinkProgram": (None, [ctypes.c_uint]), "glUseProgram": (None, [ctypes.c_uint]),
        "glGetProgramiv": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]),
        "glGetProgramInfoLog": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p]),
        "glGetUniformLocation": (ctypes.c_int, [ctypes.c_uint, ctypes.c_char_p]),
        "glUniformMatrix4fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_ubyte, ctypes.c_void_p]),
        "glUniform3f": (None, [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float]),
        "glGenBuffers": (None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
        "glBindBuffer": (None, [ctypes.c_uint, ctypes.c_uint]),
        "glBufferData": (None, [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint]),
        "glGenVertexArrays": (None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
        "glBindVertexArray": (None, [ctypes.c_uint]),
        "glVertexAttribPointer": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_ubyte, ctypes.c_int, ctypes.c_void_p]),
        "glEnableVertexAttribArray": (None, [ctypes.c_uint]),
        "glGenTextures": (None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
        "glBindTexture": (None, [ctypes.c_uint, ctypes.c_uint]),
        "glTexImage2D": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]),
        "glTexParameteri": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_int]),
        "glGenerateMipmap": (None, [ctypes.c_uint]),
        "glActiveTexture": (None, [ctypes.c_uint]),
        "glPixelStorei": (None, [ctypes.c_uint, ctypes.c_int]),
        "glUniform1i": (None, [ctypes.c_int, ctypes.c_int]),
        "glUniform1f": (None, [ctypes.c_int, ctypes.c_float]),
        "glMapBufferRange": (ctypes.c_void_p, [ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_ssize_t, ctypes.c_uint]),
        "glUnmapBuffer": (ctypes.c_ubyte, [ctypes.c_uint]),
        "glFlush": (None, []),
        # lectura sin esperas (la grafica avisa cuando ha terminado)
        "glFenceSync": (ctypes.c_void_p, [ctypes.c_uint, ctypes.c_uint]),
        "glClientWaitSync": (ctypes.c_uint, [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64]),
        "glDeleteSync": (None, [ctypes.c_void_p]),
        # para el procesado de la imagen en la grafica (gpu_imagen.py)
        "glTexSubImage2D": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]),
        "glFramebufferTexture2D": (None, [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_int]),
        "glUniform2f": (None, [ctypes.c_int, ctypes.c_float, ctypes.c_float]),
        "glUniformMatrix3fv": (None, [ctypes.c_int, ctypes.c_int, ctypes.c_ubyte, ctypes.c_void_p]),
        "glDrawArrays": (None, [ctypes.c_uint, ctypes.c_int, ctypes.c_int]),
        "glDeleteTextures": (None, [ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]),
    }

    def __init__(self, buscar):
        for nombre, (res, args) in self.FUNCS.items():
            p = buscar(nombre)
            if not p:
                raise RuntimeError("OpenGL: falta la funcion %s" % nombre)
            f = ctypes.CFUNCTYPE(res, *args)(p) if sys.platform != "win32" else ctypes.WINFUNCTYPE(res, *args)(p)
            setattr(self, nombre, f)

def _contexto():
    """Crea un contexto OpenGL invisible. Devuelve (funcion de busqueda, objeto que hay que conservar, descripcion)."""
    if sys.platform == "win32":
        import glfw
        if not glfw.init():
            raise RuntimeError("glfw no arranca")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3); glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        ventana = glfw.create_window(16, 16, "VR Real Hands 3D", None, None)
        if not ventana:
            raise RuntimeError("glfw no pudo crear el contexto OpenGL 3.3")
        glfw.make_context_current(ventana)
        def buscar(n):
            return glfw.get_proc_address(n)
        return buscar, (glfw, ventana), "glfw"
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetPlatformDisplay.restype = ctypes.c_void_p; egl.eglGetPlatformDisplay.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    dpy = egl.eglGetPlatformDisplay(0x31DD, None, None)
    egl.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; egl.eglInitialize(dpy, None, None)
    egl.eglBindAPI(0x30A2)
    attrs = (ctypes.c_int * 3)(0x3040, 0x0008, 0x3038); cfg = ctypes.c_void_p(); n = ctypes.c_int()
    egl.eglChooseConfig.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    egl.eglChooseConfig(dpy, attrs, ctypes.byref(cfg), 1, ctypes.byref(n))
    ca = (ctypes.c_int * 5)(0x3098, 3, 0x30FB, 3, 0x3038)                  # version 3.3
    egl.eglCreateContext.restype = ctypes.c_void_p; egl.eglCreateContext.argtypes = [ctypes.c_void_p] * 4
    ctx = egl.eglCreateContext(dpy, cfg, None, ca)
    egl.eglMakeCurrent.argtypes = [ctypes.c_void_p] * 4; egl.eglMakeCurrent(dpy, None, None, ctx)
    egl.eglGetProcAddress.restype = ctypes.c_void_p; egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    return (lambda nm: egl.eglGetProcAddress(nm.encode())), (egl, dpy, ctx), "EGL"

def _frustum(l, r, b, t, n, f):
    return np.array([[2 * n / (r - l), 0, (r + l) / (r - l), 0], [0, 2 * n / (t - b), (t + b) / (t - b), 0],
                     [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]], np.float32)

class RenderGL:
    def __init__(self, muestras=4):
        self.buscar, self._ctx, tipo = _contexto()
        g = self.gl = _GL(self.buscar)
        self.muestras = muestras; self.dim = None
        self.prog = self._programa(VS, FS)
        self.u_mvp = g.glGetUniformLocation(self.prog, b"MVP"); self.u_m = g.glGetUniformLocation(self.prog, b"M")
        self.u_ojo = g.glGetUniformLocation(self.prog, b"ojo"); self.u_luz = g.glGetUniformLocation(self.prog, b"luz")
        v = ctypes.c_uint(); g.glGenVertexArrays(1, ctypes.byref(v)); self.vao = v.value
        b = (ctypes.c_uint * 2)(); g.glGenBuffers(2, b); self.vbo, self.ibo = b[0], b[1]
        g.glBindVertexArray(self.vao)
        g.glBindBuffer(GL_ARRAY_BUFFER, self.vbo); g.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ibo)
        for i in range(3):
            g.glEnableVertexAttribArray(i)
            g.glVertexAttribPointer(i, 3, GL_FLOAT, 0, 36, ctypes.c_void_p(12 * i))
        self.prog_tex = self._programa(VS_TEX, FS_TEX)
        self.ut = {k: g.glGetUniformLocation(self.prog_tex, k.encode()) for k in ("MVP", "M", "ojo", "luz", "tex", "brillo", "corte", "lado")}
        self.texturizadas = {}                               # nombre -> (vao, n_indices, textura)
        log("Modo 3D: dibujo con la tarjeta grafica (OpenGL via %s, antialiasing %dx)." % (tipo, muestras))

    def subir_modelo(self, nombre, V, N, UV, F, imagen_rgb):
        """Sube UNA VEZ a la grafica un modelo con textura (p. ej. un escaneo). Despues dibujarlo cuesta casi nada."""
        g = self.gl
        datos = np.ascontiguousarray(np.hstack([V, N, UV]).astype(np.float32))
        idx = np.ascontiguousarray(F.astype(np.uint32).ravel())
        va = ctypes.c_uint(); g.glGenVertexArrays(1, ctypes.byref(va)); g.glBindVertexArray(va.value)
        b = (ctypes.c_uint * 2)(); g.glGenBuffers(2, b)
        g.glBindBuffer(GL_ARRAY_BUFFER, b[0]); g.glBufferData(GL_ARRAY_BUFFER, datos.nbytes, datos.ctypes.data, GL_STATIC_DRAW)
        g.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]); g.glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx.ctypes.data, GL_STATIC_DRAW)
        for i, (n_, off) in enumerate(((3, 0), (3, 12), (2, 24))):
            g.glEnableVertexAttribArray(i); g.glVertexAttribPointer(i, n_, GL_FLOAT, 0, 32, ctypes.c_void_p(off))
        t = ctypes.c_uint(); g.glGenTextures(1, ctypes.byref(t)); g.glBindTexture(GL_TEXTURE_2D, t.value)
        img = np.ascontiguousarray(imagen_rgb[..., :3].astype(np.uint8))
        g.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        g.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, img.shape[1], img.shape[0], 0, GL_RGB, GL_UNSIGNED_BYTE, img.ctypes.data)
        g.glGenerateMipmap(GL_TEXTURE_2D)
        g.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); g.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        g.glBindVertexArray(self.vao)
        self.texturizadas[nombre] = (va.value, idx.size, t.value)
        log("Modelo '%s' subido a la grafica: %d triangulos, textura %dx%d." % (nombre, len(F), img.shape[1], img.shape[0]))

    def _programa(self, vs, fs):
        g = self.gl
        def compilar(tipo, src):
            s = g.glCreateShader(tipo); arr = (ctypes.c_char_p * 1)(src)
            g.glShaderSource(s, 1, arr, None); g.glCompileShader(s)
            ok = ctypes.c_int(); g.glGetShaderiv(s, GL_COMPILE_STATUS, ctypes.byref(ok))
            if not ok.value:
                buf = ctypes.create_string_buffer(2000); g.glGetShaderInfoLog(s, 2000, None, buf)
                raise RuntimeError("shader: " + buf.value.decode(errors="replace"))
            return s
        p = g.glCreateProgram()
        g.glAttachShader(p, compilar(GL_VERTEX_SHADER, vs)); g.glAttachShader(p, compilar(GL_FRAGMENT_SHADER, fs))
        g.glLinkProgram(p)
        ok = ctypes.c_int(); g.glGetProgramiv(p, GL_LINK_STATUS, ctypes.byref(ok))
        if not ok.value:
            buf = ctypes.create_string_buffer(2000); g.glGetProgramInfoLog(p, 2000, None, buf)
            raise RuntimeError("programa: " + buf.value.decode(errors="replace"))
        return p

    def _destinos(self, W, H):
        if self.dim == (W, H):
            return
        g = self.gl
        if self.dim is not None:
            g.glDeleteFramebuffers(2, (ctypes.c_uint * 2)(self.fbo_ms, self.fbo))
            g.glDeleteRenderbuffers(3, (ctypes.c_uint * 3)(*self.rbs))
        f = (ctypes.c_uint * 2)(); g.glGenFramebuffers(2, f); self.fbo_ms, self.fbo = f[0], f[1]
        r = (ctypes.c_uint * 3)(); g.glGenRenderbuffers(3, r); self.rbs = list(r)
        g.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo_ms)
        g.glBindRenderbuffer(GL_RENDERBUFFER, r[0]); g.glRenderbufferStorageMultisample(GL_RENDERBUFFER, self.muestras, GL_RGBA8, W, H)
        g.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r[0])
        g.glBindRenderbuffer(GL_RENDERBUFFER, r[1]); g.glRenderbufferStorageMultisample(GL_RENDERBUFFER, self.muestras, GL_DEPTH_COMPONENT24, W, H)
        g.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, r[1])
        if g.glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("OpenGL: no se pudo preparar la imagen con antialiasing")
        g.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        g.glBindRenderbuffer(GL_RENDERBUFFER, r[2]); g.glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, W, H)
        g.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r[2])
        self.dim = (W, H); self.buf = np.empty((H, W, 4), np.uint8)
        # dos buffers para leer la imagen SIN esperar a la grafica: se lee la imagen de la vuelta anterior
        pb = (ctypes.c_uint * 2)(); g.glGenBuffers(2, pb); self.pbos = [pb[0], pb[1]]
        for b_ in self.pbos:
            g.glBindBuffer(GL_PIXEL_PACK_BUFFER, b_); g.glBufferData(GL_PIXEL_PACK_BUFFER, W * H * 4, None, GL_STREAM_READ)
        g.glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
        self.pbo_k = 0; self.pbo_lleno = False

    def dibujar(self, malla, A, Wp, Hp, ojos, OW, OH, luz=(0.25, 0.75, 0.6), modelos=(), brillo=1.0, corte=1e9):
        """malla: (V, N, F, C) en el mundo; A: plano de la capa (4x4); ojos: [E_izq, E_der]. Devuelve RGBA (OH, 2*OW, 4).
        modelos: [(nombre, M 4x4 del modelo al mundo)] de los modelos con textura subidos con subir_modelo.
        corte: no se dibuja lo que este mas de 'corte' (unidades del modelo) por detras del aro."""
        g = self.gl
        W, H = 2 * OW, OH
        self._destinos(W, H)
        g.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo_ms)
        g.glViewport(0, 0, W, H); g.glClearColor(0, 0, 0, 0); g.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        mvps = []
        Ai_ = np.linalg.inv(A)
        for i, E in enumerate(ojos):
            e = Ai_[:3, :3] @ np.asarray(E, float) + Ai_[:3, 3]
            k = 0.03 / max(e[2], 1e-3)
            P = _frustum((-Wp / 2 - e[0]) * k, (Wp / 2 - e[0]) * k, (-Hp / 2 - e[1]) * k, (Hp / 2 - e[1]) * k, 0.03, 5.0)
            T = np.eye(4); T[:3, 3] = -e
            mvps.append(P @ (T @ Ai_))
        if modelos:
            Lm = np.asarray(luz, float); Lm = Lm / np.linalg.norm(Lm)
            g.glEnable(GL_DEPTH_TEST); g.glEnable(GL_MULTISAMPLE)
            g.glUseProgram(self.prog_tex)
            g.glUniform3f(self.ut["luz"], *[float(x) for x in Lm]); g.glUniform1i(self.ut["tex"], 0); g.glUniform1f(self.ut["brillo"], float(brillo))
            g.glUniform1f(self.ut["corte"], float(abs(corte)))
            g.glUniform1f(self.ut["lado"], -1.0 if corte < 0 else 1.0)     # corte negativo = modelo dado la vuelta
            g.glActiveTexture(GL_TEXTURE0)
            for nombre, Mm in modelos:
                if nombre not in self.texturizadas:
                    continue
                va, n_idx, t = self.texturizadas[nombre]
                g.glBindVertexArray(va); g.glBindTexture(GL_TEXTURE_2D, t)
                Mf = np.ascontiguousarray(np.asarray(Mm, float).astype(np.float32))
                g.glUniformMatrix4fv(self.ut["M"], 1, 1, Mf.ctypes.data)
                for i, E in enumerate(ojos):
                    MVP = np.ascontiguousarray((mvps[i] @ Mm).astype(np.float32))
                    g.glUniformMatrix4fv(self.ut["MVP"], 1, 1, MVP.ctypes.data)
                    g.glUniform3f(self.ut["ojo"], *[float(x) for x in E])
                    g.glViewport(i * OW, 0, OW, OH)
                    g.glDrawElements(GL_TRIANGLES, n_idx, GL_UNSIGNED_INT, None)
            g.glBindVertexArray(self.vao)
        if malla is not None and len(malla[2]):
            V, N, F, C = malla
            # el color va por cara: cada triangulo lleva sus 3 vertices propios
            Vt = V[F].reshape(-1, 3); Nt = N[F].reshape(-1, 3); Ct = np.repeat(C / 255.0, 3, 0)
            datos = np.ascontiguousarray(np.hstack([Vt, Nt, Ct]).astype(np.float32))
            idx = np.arange(len(Vt), dtype=np.uint32)
            g.glBindVertexArray(self.vao)
            g.glBindBuffer(GL_ARRAY_BUFFER, self.vbo); g.glBufferData(GL_ARRAY_BUFFER, datos.nbytes, datos.ctypes.data, GL_STREAM_DRAW)
            g.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ibo); g.glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx.ctypes.data, GL_STREAM_DRAW)
            g.glEnable(GL_DEPTH_TEST); g.glEnable(GL_MULTISAMPLE)
            g.glUseProgram(self.prog)
            L = np.asarray(luz, float); L = L / np.linalg.norm(L)
            g.glUniform3f(self.u_luz, *[float(x) for x in L])
            Ai = np.linalg.inv(A)
            ident = np.eye(4, dtype=np.float32)
            g.glUniformMatrix4fv(self.u_m, 1, 1, ident.ctypes.data)
            for i, E in enumerate(ojos):
                e = Ai[:3, :3] @ np.asarray(E, float) + Ai[:3, 3]           # el ojo en el sistema del plano
                cerca, lejos = 0.03, 5.0
                k = cerca / max(e[2], 1e-3)
                P = _frustum((-Wp / 2 - e[0]) * k, (Wp / 2 - e[0]) * k, (-Hp / 2 - e[1]) * k, (Hp / 2 - e[1]) * k, cerca, lejos)
                T = np.eye(4); T[:3, 3] = -e
                MVP = (P @ (T @ Ai)).astype(np.float32)
                MVP = np.ascontiguousarray(MVP)
                g.glUniformMatrix4fv(self.u_mvp, 1, 1, MVP.ctypes.data)            # 1 = traspuesta (numpy es por filas)
                g.glUniform3f(self.u_ojo, *[float(x) for x in E])
                g.glViewport(i * OW, 0, OW, OH)
                g.glDrawElements(GL_TRIANGLES, idx.size, GL_UNSIGNED_INT, None)
        # quitar el multimuestreo y leer
        g.glBindFramebuffer(GL_READ_FRAMEBUFFER, self.fbo_ms); g.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, self.fbo)
        g.glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST)
        g.glBindFramebuffer(GL_READ_FRAMEBUFFER, self.fbo)
        if not getattr(self, "asincrono", True) or not self.pbo_lleno:
            g.glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, self.buf.ctypes.data)
            if getattr(self, "asincrono", True):              # y deja preparada la lectura sin espera para la proxima vez
                g.glBindBuffer(GL_PIXEL_PACK_BUFFER, self.pbos[self.pbo_k])
                g.glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, None)
                g.glBindBuffer(GL_PIXEL_PACK_BUFFER, 0); g.glFlush()
                self.pbo_k ^= 1; self.pbo_lleno = True
            return np.ascontiguousarray(self.buf[::-1])       # OpenGL empieza abajo
        # copia de esta imagen a un buffer (la grafica lo hace sola) y se recoge la de la vuelta anterior (ya lista)
        g.glBindBuffer(GL_PIXEL_PACK_BUFFER, self.pbos[self.pbo_k])
        g.glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, None)
        g.glBindBuffer(GL_PIXEL_PACK_BUFFER, self.pbos[self.pbo_k ^ 1])
        ptr = g.glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, W * H * 4, GL_MAP_READ_BIT)
        if ptr:
            ctypes.memmove(self.buf.ctypes.data, ptr, W * H * 4)
            g.glUnmapBuffer(GL_PIXEL_PACK_BUFFER)
        g.glBindBuffer(GL_PIXEL_PACK_BUFFER, 0); g.glFlush()
        self.pbo_k ^= 1
        return np.ascontiguousarray(self.buf[::-1])

    def cerrar(self):
        try:
            if sys.platform == "win32":
                glfw, ventana = self._ctx; glfw.destroy_window(ventana)
        except Exception:
            pass
