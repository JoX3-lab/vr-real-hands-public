# -*- coding: utf-8 -*-
"""Procesado de la imagen de las camaras en la TARJETA GRAFICA (OpenGL 3.3), en vez de con el procesador.

Hace lo mismo que Render.componer (vrhands.py) y devuelve la misma imagen RGBA (OH x 2*OW), asi todo lo demas
(texto en las gafas, volante 3D, fundido, envio a SteamVR) sigue igual:
  1. limpieza de grano en el tiempo (solo en lo que esta quieto)            -> 'previo' de cada camara
  2. mediana 3x3 + curva de brillo (tabla) de cada camara                    -> 'limpia' de cada camara
  3. paso al plano de la capa con el modelo de lente (exacto en cada pixel), relleno con la otra camara,
     recorte, mascaras de manos/fondo y bordes difuminados                   -> 'inter' (gris, opacidad)
  4. nitidez (solo bordes claros) + tono de piel                             -> RGBA final, que se lee de vuelta
Lo que la grafica no hace (contraste local CLAHE, dibujar el recorte a mano) lo sigue haciendo el procesador.
Las filas de todas las texturas van en el orden de numpy (fila 0 = arriba): no hace falta dar la vuelta a nada.
"""
import ctypes
import numpy as np
from base import log, EXTR, F_EQ, CX, CY
import gl3d
from gl3d import GL_TEXTURE_2D, GL_TEXTURE0, GL_UNSIGNED_BYTE, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_COMPLETE
from gl3d import GL_RGBA, GL_RGBA8, GL_LINEAR, GL_NEAREST, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER, GL_UNPACK_ALIGNMENT
from gl3d import GL_TRIANGLES, GL_DEPTH_TEST, GL_MULTISAMPLE, GL_PIXEL_PACK_BUFFER

GL_R8, GL_RED, GL_RG8, GL_RG, GL_RGB8, GL_RGB = 0x8229, 0x1903, 0x822B, 0x8227, 0x8051, 0x1907
GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE, GL_PACK_ALIGNMENT, GL_BLEND = 0x2802, 0x2803, 0x812F, 0x0D05, 0x0BE2

VS = b"""#version 330
void main(){ vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0); gl_Position = vec4(p, 0.0, 1.0); }
"""

# 1. limpieza de grano en el tiempo (igual que Render.ojo: peso = (1 - |g-p|*255/24) * w)
FS_TIEMPO = b"""#version 330
uniform sampler2D cam; uniform sampler2D prev; uniform int ci; uniform float w; uniform int primero;
out vec4 frag;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  float g = texelFetch(cam, ivec2(p.x + ci * 640, p.y), 0).r;
  if (primero == 0 && w > 0.01) {
    float q = texelFetch(prev, p, 0).r;
    float mov = clamp(abs(g - q) * 255.0 / 24.0, 0.0, 1.0);
    float peso = (1.0 - mov) * w;
    g = q * peso + g * (1.0 - peso);
  }
  frag = vec4(g, 0.0, 0.0, 1.0);
}
"""

# 2. mediana 3x3 (como cv2.medianBlur, borde repetido) + tabla de brillo de esta camara
FS_LIMPIA = b"""#version 330
uniform sampler2D src; uniform sampler2D lut; uniform int ci; uniform float w;
out vec4 frag;
#define S(a, b) { float t = min(a, b); b = max(a, b); a = t; }
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  float g;
  if (w > 0.01) {
    float v[9]; int k = 0;
    for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++)
      v[k++] = texelFetch(src, clamp(p + ivec2(dx, dy), ivec2(0), ivec2(639, 479)), 0).r;
    // red de ordenacion para la mediana de 9
    S(v[1], v[2]); S(v[4], v[5]); S(v[7], v[8]); S(v[0], v[1]); S(v[3], v[4]); S(v[6], v[7]);
    S(v[1], v[2]); S(v[4], v[5]); S(v[7], v[8]); S(v[0], v[3]); S(v[5], v[8]); S(v[4], v[7]);
    S(v[3], v[6]); S(v[1], v[4]); S(v[2], v[5]); S(v[4], v[7]); S(v[4], v[2]); S(v[6], v[4]); S(v[4], v[2]);
    g = v[4];
  } else {
    g = texelFetch(src, p, 0).r;
  }
  int i = int(g * 255.0 + 0.5);
  frag = vec4(texelFetch(lut, ivec2(i, ci), 0).r, 0.0, 0.0, 1.0);
}
"""

# 3. del plano de la capa a cada camara (ojo de pez r = f*theta), relleno con la otra camara y opacidad
FS_CAPA = b"""#version 330
uniform sampler2D lim0; uniform sampler2D lim1; uniform sampler2D masc0; uniform sampler2D masc1; uniform sampler2D recorte;
uniform mat4 M; uniform mat3 Rc[2]; uniform vec3 tc[2];
uniform float W, H, OW, OH, x0, F, CX, CY, R, ratio;
uniform int ci, co, rell, cubica;
out vec4 frag;

float cub(float x) { x = abs(x); float a = -0.75;      // como cv2.INTER_CUBIC
  return x <= 1.0 ? ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0 : (x < 2.0 ? ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a : 0.0); }
float muestra(int c, vec2 uv) {
  if (cubica == 0) {
    vec2 t = (uv + 0.5) / vec2(640.0, 480.0);
    return c == 0 ? texture(lim0, t).r : texture(lim1, t).r;
  }
  vec2 b = floor(uv); vec2 f = uv - b; float s = 0.0;
  for (int j = -1; j <= 2; j++) { float wy = cub(float(j) - f.y);
    for (int i = -1; i <= 2; i++) { float wx = cub(float(i) - f.x);
      ivec2 q = clamp(ivec2(b) + ivec2(i, j), ivec2(0), ivec2(639, 479));
      s += wx * wy * (c == 0 ? texelFetch(lim0, q, 0).r : texelFetch(lim1, q, 0).r); } }
  return clamp(s, 0.0, 1.0);
}
// devuelve (u, v, valido, rampa 0..1 hacia dentro de la zona que ve la camara)
vec4 proyectar(int c, vec3 Ph) {
  vec3 d = transpose(Rc[c]) * (Ph - tc[c]);
  float rxy = length(d.xy); float th = atan(rxy, -d.z);
  float k = rxy > 1e-9 ? F * th / rxy : F;
  float u = CX + d.x * k, v = CY - d.y * k;
  float ok = (u >= 0.0 && u <= 639.0 && v >= 0.0 && v <= 479.0 && th < 1.4 && d.z < 0.0) ? 1.0 : 0.0;
  float dc = min(min(u, 639.0 - u), min(v, 479.0 - v)); dc = min(dc, (1.4 - th) * F);
  float J = max(length(vec2(dFdx(u), dFdx(v))), length(vec2(dFdy(u), dFdy(v))));    // px de camara por px de capa
  float ramp = clamp(dc / max(J, 1e-4) / R, 0.0, 1.0) * ok;
  return vec4(u, v, ok, ramp);
}
void main(){
  float px = gl_FragCoord.x - x0, py = gl_FragCoord.y;
  vec3 P = vec3((px / OW - 0.5) * W, (0.5 - py / OH) * H, 0.0);
  vec3 Ph = (M * vec4(P, 1.0)).xyz;
  vec2 lt = vec2(px / OW, py / OH);
  float rec = texture(recorte, lt).r;
  vec4 a = proyectar(ci, Ph);
  float g = muestra(ci, a.xy);
  float al = rec * (ci == 0 ? texture(masc0, lt).r : texture(masc1, lt).r) * a.z;
  float base = a.w;
  if (rell == 1 && co != ci) {
    vec4 b = proyectar(co, Ph);
    if (b.z > 0.5) {
      float wv = a.z > 0.5 ? a.w : 0.0;
      float go = clamp(muestra(co, b.xy) * ratio, 0.0, 1.0);
      float ao = rec * (co == 0 ? texture(masc0, lt).r : texture(masc1, lt).r);
      g = g * wv + go * (1.0 - wv); al = al * wv + ao * (1.0 - wv);
      base = max(base, b.w);
    }
  }
  frag = vec4(g, al * base, 0.0, 1.0);
}
"""

# 4. nitidez (mascara de enfoque solo en bordes claros, como Render.ojo) y tono de piel (tablas)
FS_FINAL = b"""#version 330
uniform sampler2D inter; uniform sampler2D piel; uniform float x0, OW, k, umbral; uniform int tono;
out vec4 frag;
void main(){
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 c = texelFetch(inter, p, 0).rg; float g = c.r;
  if (k > 0.01) {
    float s = 0.0, sw = 0.0;
    for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
      float w = exp(-0.5 * float(dx * dx + dy * dy));        // gaussiana de sigma 1
      ivec2 q = ivec2(clamp(p.x + dx, int(x0), int(x0 + OW) - 1), clamp(p.y + dy, 0, textureSize(inter, 0).y - 1));
      s += w * texelFetch(inter, q, 0).r; sw += w; }
    float b = s / sw;
    if (abs(g - b) > umbral) g = clamp(g * (1.0 + k) - b * k, 0.0, 1.0);
  }
  vec3 rgb = vec3(g);
  if (tono == 1) rgb = texelFetch(piel, ivec2(int(g * 255.0 + 0.5), 0), 0).rgb;
  frag = vec4(rgb, c.g);
}
"""


class ImagenGL:
    """Usa el contexto OpenGL de gl3d.RenderGL (el mismo del volante 3D: todo en el hilo principal)."""
    def __init__(self, rgl):
        self.rgl = rgl; g = self.g = rgl.gl
        self.p_tiempo = rgl._programa(VS, FS_TIEMPO); self.p_limpia = rgl._programa(VS, FS_LIMPIA)
        self.p_capa = rgl._programa(VS, FS_CAPA); self.p_final = rgl._programa(VS, FS_FINAL)
        self.u = {}
        for nombre, p in (("t", self.p_tiempo), ("l", self.p_limpia), ("c", self.p_capa), ("f", self.p_final)):
            self.u[nombre] = p
        v = ctypes.c_uint(); g.glGenVertexArrays(1, ctypes.byref(v)); self.vao = v.value
        self.dim = None; self.k_prev = 0; self.hay_prev = [False, False]
        self.media = [80.0, 80.0]; self.clave_rec = None; self.clave_piel = None
        self.t_cam = self._tex(1280, 480, GL_R8, GL_RED)
        self.prev = [[self._tex(640, 480, GL_R8, GL_RED, filtro=GL_NEAREST) for _ in range(2)] for _ in range(2)]
        self.limpia = [self._tex(640, 480, GL_R8, GL_RED, filtro=GL_LINEAR) for _ in range(2)]
        self.t_lut = self._tex(256, 2, GL_R8, GL_RED, filtro=GL_NEAREST)
        self.t_piel = self._tex(256, 1, GL_RGB8, GL_RGB, filtro=GL_NEAREST)
        self.t_blanco = self._tex(1, 1, GL_R8, GL_RED, np.full((1, 1), 255, np.uint8))
        self.fb_prev = [[self._fbo(t) for t in par] for par in self.prev]
        self.fb_limpia = [self._fbo(t) for t in self.limpia]
        g.glPixelStorei(GL_PACK_ALIGNMENT, 1)
        log("Imagen: procesado en la tarjeta grafica (OpenGL) listo.")

    # ---------------------------------------------------------------- utilidades
    def _tex(self, w, h, interno, formato, datos=None, filtro=GL_LINEAR):
        g = self.g
        t = ctypes.c_uint(); g.glGenTextures(1, ctypes.byref(t)); g.glBindTexture(GL_TEXTURE_2D, t.value)
        g.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        g.glTexImage2D(GL_TEXTURE_2D, 0, interno, w, h, 0, formato, GL_UNSIGNED_BYTE, None if datos is None else datos.ctypes.data)
        g.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filtro); g.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filtro)
        g.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); g.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        return t.value

    def _subir(self, t, w, h, formato, datos):
        g = self.g
        d = np.ascontiguousarray(datos)
        g.glBindTexture(GL_TEXTURE_2D, t); g.glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        g.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, formato, GL_UNSIGNED_BYTE, d.ctypes.data)

    def _fbo(self, t):
        g = self.g
        f = ctypes.c_uint(); g.glGenFramebuffers(1, ctypes.byref(f)); g.glBindFramebuffer(GL_FRAMEBUFFER, f.value)
        g.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0)
        if g.glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("OpenGL: no se pudo preparar un destino de dibujo")
        return f.value

    def _loc(self, p, nombre):
        return self.g.glGetUniformLocation(p, nombre.encode())

    def _usar_tex(self, p, nombre, unidad, t):
        g = self.g
        g.glActiveTexture(GL_TEXTURE0 + unidad); g.glBindTexture(GL_TEXTURE_2D, t)
        g.glUniform1i(self._loc(p, nombre), unidad)

    def _dims(self, OW, OH):
        if self.dim == (OW, OH):
            return
        g = self.g
        self.t_rec = self._tex(OW, OH, GL_R8, GL_RED)
        self.t_masc = [self._tex(OW, OH, GL_R8, GL_RED) for _ in range(2)]
        self.t_inter = self._tex(2 * OW, OH, GL_RG8, GL_RG, filtro=GL_NEAREST)
        self.t_out = self._tex(2 * OW, OH, GL_RGBA8, GL_RGBA, filtro=GL_NEAREST)
        self.fb_inter = self._fbo(self.t_inter); self.fb_out = self._fbo(self.t_out)
        self.buf = np.zeros((OH, 2 * OW, 4), np.uint8)
        self.dim = (OW, OH); self.clave_rec = None
        # dos buffers de lectura con aviso de "terminado": con un juego ocupando la grafica no se espera parado
        from gl3d import GL_STREAM_READ
        pb = (ctypes.c_uint * 2)(); g.glGenBuffers(2, pb); self.pbos = [pb[0], pb[1]]
        for b_ in self.pbos:
            g.glBindBuffer(GL_PIXEL_PACK_BUFFER, b_); g.glBufferData(GL_PIXEL_PACK_BUFFER, 2 * OW * OH * 4, None, GL_STREAM_READ)
        g.glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
        self.vallas = [None, None]; self.k = 0; self.pendiente = None; self.n_tarde = 0; self.n_total = 0

    # ---------------------------------------------------------------- una imagen
    def componer(self, frame, aj, M, W, OW, OH, mascara, m_u8, clave_rec, curva_tonos, luts_piel, objetivo):
        """frame: gris 1280x480. M: plano de la capa -> cabeza en el momento de la imagen. W: ancho del plano (m).
        m_u8: recorte (OH x OW, 0-255) y su clave (solo se sube si cambia). Devuelve RGBA (OH, 2*OW, 4)."""
        g = self.g
        self._dims(OW, OH)
        g.glDisable(GL_DEPTH_TEST); g.glDisable(GL_MULTISAMPLE); g.glDisable(GL_BLEND)
        g.glBindVertexArray(self.vao)
        self._subir(self.t_cam, 1280, 480, GL_RED, frame)
        if clave_rec != self.clave_rec:
            self.clave_rec = clave_rec; self._subir(self.t_rec, OW, OH, GL_RED, m_u8)
        tm = [self.t_blanco, self.t_blanco]
        if mascara is not None:
            for c in (0, 1):
                self._subir(self.t_masc[c], OW, OH, GL_RED, mascara[c]); tm[c] = self.t_masc[c]
        # brillo de cada camara (como Render.ojo, con la media de la imagen de la camara)
        w = float(np.clip(aj.get("ruido", 0.0), 0.0, 0.85))
        gan = []; luts = []
        for c in (0, 1):
            if aj["auto"]:
                m = float(frame[::8, c * 640:(c + 1) * 640:8].mean())
                self.media[c] = 0.9 * self.media[c] + 0.1 * m
                gn = float(np.clip(float(aj.get("brillo_obj", objetivo)) / max(self.media[c], 1.0), 0.7, 6.0)) * aj["gain"]
            else:
                gn = aj["gain"]
            gan.append(gn); luts.append(curva_tonos(gn, float(aj.get("blancos", 0.80))))
        self._subir(self.t_lut, 256, 2, GL_RED, np.stack(luts))
        # 1 y 2: limpieza y brillo de cada camara
        kp = self.k_prev
        for c in (0, 1):
            g.glBindFramebuffer(GL_FRAMEBUFFER, self.fb_prev[c][kp ^ 1]); g.glViewport(0, 0, 640, 480)
            p = self.p_tiempo; g.glUseProgram(p)
            self._usar_tex(p, "cam", 0, self.t_cam); self._usar_tex(p, "prev", 1, self.prev[c][kp])
            g.glUniform1i(self._loc(p, "ci"), c); g.glUniform1f(self._loc(p, "w"), w)
            g.glUniform1i(self._loc(p, "primero"), 0 if self.hay_prev[c] else 1)
            g.glDrawArrays(GL_TRIANGLES, 0, 3)
            self.hay_prev[c] = True
            g.glBindFramebuffer(GL_FRAMEBUFFER, self.fb_limpia[c])
            p = self.p_limpia; g.glUseProgram(p)
            self._usar_tex(p, "src", 0, self.prev[c][kp ^ 1]); self._usar_tex(p, "lut", 1, self.t_lut)
            g.glUniform1i(self._loc(p, "ci"), c); g.glUniform1f(self._loc(p, "w"), w)
            g.glDrawArrays(GL_TRIANGLES, 0, 3)
        self.k_prev = kp ^ 1
        # 3: paso a la capa (un ojo en cada mitad)
        cis = [i if aj["mono"] == 0 else aj["mono"] - 1 for i in (0, 1)]
        m_raw = [max(float(frame[::8, c * 640:(c + 1) * 640:8].mean()), 1.0) for c in (0, 1)]
        g.glBindFramebuffer(GL_FRAMEBUFFER, self.fb_inter); g.glViewport(0, 0, 2 * OW, OH)
        p = self.p_capa; g.glUseProgram(p)
        self._usar_tex(p, "lim0", 0, self.limpia[0]); self._usar_tex(p, "lim1", 1, self.limpia[1])
        self._usar_tex(p, "masc0", 2, tm[0]); self._usar_tex(p, "masc1", 3, tm[1]); self._usar_tex(p, "recorte", 4, self.t_rec)
        Mf = np.ascontiguousarray(np.asarray(M, np.float32))
        g.glUniformMatrix4fv(self._loc(p, "M"), 1, 1, Mf.ctypes.data)
        for c in (0, 1):
            Rm = np.ascontiguousarray(np.asarray(EXTR[c][0], np.float32))
            g.glUniformMatrix3fv(self._loc(p, "Rc[%d]" % c), 1, 1, Rm.ctypes.data)
            g.glUniform3f(self._loc(p, "tc[%d]" % c), *[float(x) for x in EXTR[c][1]])
        for nombre, val in (("W", W), ("H", W * OH / OW), ("OW", OW), ("OH", OH), ("F", F_EQ), ("CX", CX), ("CY", CY),
                            ("R", max(4.0, 10.0 * OW / 640.0))):
            g.glUniform1f(self._loc(p, nombre), float(val))
        g.glUniform1i(self._loc(p, "cubica"), 1 if OW > 640 else 0)
        rell = 1 if (cis[0] != cis[1] and aj.get("rellenar", True)) else 0
        g.glUniform1i(self._loc(p, "rell"), rell)
        for i in (0, 1):
            c, o = cis[i], cis[1 - i]
            x0 = (OW if aj["intercambiar"] else 0) if i == 0 else (0 if aj["intercambiar"] else OW)
            ratio = float(np.clip(luts[c][min(255, int(m_raw[c]))] / max(float(luts[o][min(255, int(m_raw[o]))]), 1.0), 0.6, 1.6))
            g.glUniform1i(self._loc(p, "ci"), c); g.glUniform1i(self._loc(p, "co"), o)
            g.glUniform1f(self._loc(p, "x0"), float(x0)); g.glUniform1f(self._loc(p, "ratio"), ratio)
            g.glViewport(x0, 0, OW, OH)
            g.glDrawArrays(GL_TRIANGLES, 0, 3)
        # 4: nitidez y tono de piel
        if luts_piel is None:
            tono = 0
        else:
            tono = 1
            clave = b"".join(l.tobytes() for l in luts_piel)
            if clave != self.clave_piel:
                self.clave_piel = clave; self._subir(self.t_piel, 256, 1, GL_RGB, np.stack(luts_piel, 1)[None])
        g.glBindFramebuffer(GL_FRAMEBUFFER, self.fb_out)
        p = self.p_final; g.glUseProgram(p)
        self._usar_tex(p, "inter", 0, self.t_inter); self._usar_tex(p, "piel", 1, self.t_piel)
        k = float(aj.get("nitidez", 0.0))
        g.glUniform1f(self._loc(p, "k"), k); g.glUniform1f(self._loc(p, "OW"), float(OW)); g.glUniform1i(self._loc(p, "tono"), tono)
        for i in (0, 1):
            c = cis[i]
            x0 = (OW if aj["intercambiar"] else 0) if i == 0 else (0 if aj["intercambiar"] else OW)
            g.glUniform1f(self._loc(p, "x0"), float(x0))
            g.glUniform1f(self._loc(p, "umbral"), 12.0 * min(gan[c], 3.0) * 0.6 / 255.0)
            g.glViewport(x0, 0, OW, OH)
            g.glDrawArrays(GL_TRIANGLES, 0, 3)
        out = self._leer(OW, OH)
        g.glBindFramebuffer(GL_FRAMEBUFFER, 0); g.glBindVertexArray(self.rgl.vao)
        return out

    def _leer(self, OW, OH):
        """Antes se esperaba parado a que la grafica terminara (con iRacing usandola al 80 %: 10-15 ms y se perdian
        imagenes = tirones). Ahora la copia va a un buffer con aviso de 'terminado': se espera como mucho 3 ms; si no
        esta, se entrega la imagen anterior, que ya estara lista (una imagen de retraso solo mientras la grafica va
        cargada) y esta se recoge la proxima vez. Sin juego todo sale como antes, sin retraso."""
        g = self.g; n = 2 * OW * OH * 4
        k = self.k
        if self.vallas[k] is not None:                       # buffer viejo sin recoger: ya no hace falta
            g.glDeleteSync(self.vallas[k]); self.vallas[k] = None
            if self.pendiente == k:
                self.pendiente = None
        g.glBindBuffer(GL_PIXEL_PACK_BUFFER, self.pbos[k])
        g.glReadPixels(0, 0, 2 * OW, OH, GL_RGBA, GL_UNSIGNED_BYTE, None)
        self.vallas[k] = g.glFenceSync(0x9117, 0)            # GL_SYNC_GPU_COMMANDS_COMPLETE
        r = g.glClientWaitSync(self.vallas[k], 0x1, 3000000)  # hasta 3 ms (con aviso a la grafica para que empiece ya)
        self.k ^= 1; self.n_total += 1
        if r in (0x911A, 0x911C):                            # ya terminada
            elegido = k
            if self.pendiente is not None:                   # la anterior ya no se ensena (esta es mas nueva)
                o = self.pendiente
                if self.vallas[o] is not None:
                    g.glDeleteSync(self.vallas[o]); self.vallas[o] = None
                self.pendiente = None
        elif self.pendiente is not None:                     # va cargada: se entrega la anterior y esta queda pendiente
            elegido = self.pendiente
            g.glClientWaitSync(self.vallas[elegido], 0x1, 30000000)   # (casi siempre ya terminada)
            self.pendiente = k; self.n_tarde += 1
        else:                                                # primera vez que va tarde: se repite la ultima entregada
            self.pendiente = k; self.n_tarde += 1
            g.glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
            return self.buf.copy()
        g.glBindBuffer(GL_PIXEL_PACK_BUFFER, self.pbos[elegido])
        ptr = g.glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, n, 0x0001)    # GL_MAP_READ_BIT
        if ptr:
            ctypes.memmove(self.buf.ctypes.data, ptr, n)
            g.glUnmapBuffer(GL_PIXEL_PACK_BUFFER)
        g.glBindBuffer(GL_PIXEL_PACK_BUFFER, 0)
        if self.vallas[elegido] is not None:
            g.glDeleteSync(self.vallas[elegido]); self.vallas[elegido] = None
        return self.buf.copy()
