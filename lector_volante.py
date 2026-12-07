# VR Real Hands - Lector del volante (proceso aparte, lo arranca overlay_camaras.py).
# Usa "Raw Input" de Windows: SOLO ESCUCHA los botones, nunca reserva el volante,
# asi iRacing sigue teniendo el control completo (fuerza del volante incluida).
# (La version anterior con pygame/DirectInput reservaba el volante y la fuerza en iRacing se notaba muy suave.)
# Funciona aunque la ventana no este delante (iRacing delante).
# Escribe una linea por evento en la salida:
#   MANDO<TAB>nombre<TAB>botones<TAB>crucetas
#   BOTON<TAB>nombre<TAB>numero                   (numero desde 0: boton 38 de Windows = 37)
#   EJE<TAB>nombre<TAB>valor                      (giro del volante, eje X, de -1 a 1; como mucho ~120 veces por segundo)
#   LOG<TAB>texto
#   VIVO                                          (cada 2 s; si el programa principal ya no esta, este proceso se cierra)
import os, sys, time, struct, ctypes, threading
from ctypes import wintypes as W

_cerrojo = threading.Lock(); _cerrojo_eje = threading.Lock()

def salida(*partes):
    try:
        with _cerrojo:                               # escriben dos hilos (Raw Input y lectura directa)
            sys.stdout.write("\t".join(str(p) for p in partes) + "\n"); sys.stdout.flush()
    except Exception:
        os._exit(0)                                  # el programa principal ya no esta

LRESULT = W.LPARAM
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, W.HWND, W.UINT, W.WPARAM, W.LPARAM)

class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", W.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", W.HINSTANCE), ("hIcon", W.HICON), ("hCursor", W.HANDLE), ("hbrBackground", W.HBRUSH),
                ("lpszMenuName", W.LPCWSTR), ("lpszClassName", W.LPCWSTR)]

class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", W.USHORT), ("usUsage", W.USHORT), ("dwFlags", W.DWORD), ("hwndTarget", W.HWND)]

class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [("dwType", W.DWORD), ("dwSize", W.DWORD), ("hDevice", W.HANDLE), ("wParam", W.WPARAM)]

class RAWINPUTDEVICELIST(ctypes.Structure):
    _fields_ = [("hDevice", W.HANDLE), ("dwType", W.DWORD)]

class RID_DEVICE_INFO(ctypes.Structure):
    _fields_ = [("cbSize", W.DWORD), ("dwType", W.DWORD), ("d", W.DWORD * 6)]   # HID: vendor, producto, version, usagepage | usage<<16

WM_INPUT, WM_TIMER = 0x00FF, 0x0113
RID_INPUT, RIM_TYPEHID = 0x10000003, 2
RIDI_PREPARSEDDATA, RIDI_DEVICENAME, RIDI_DEVICEINFO = 0x20000005, 0x20000007, 0x2000000B
RIDEV_INPUTSINK = 0x00000100
HIDP_STATUS_SUCCESS = 0x00110000
ERROR_U32 = 0xFFFFFFFF
USOS = [(0x01, 0x04), (0x01, 0x05), (0x01, 0x08)]   # joystick, gamepad, controlador multieje (volantes)

dispositivos = {}      # hDevice -> dict(nombre, ppd, prev)
estado = {"n": 0, "t_resumen": time.time(), "wm": 0, "fallos_hid": 0, "detalles": 0, "t_diag": time.time(), "t0": time.time()}
api = {}

def cargar_api():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    hid = ctypes.WinDLL("hid")
    user32.DefWindowProcW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM]; user32.DefWindowProcW.restype = LRESULT
    user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]; user32.RegisterClassW.restype = W.ATOM
    user32.CreateWindowExW.argtypes = [W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                       W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID]
    user32.CreateWindowExW.restype = W.HWND
    user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), W.UINT, W.UINT]; user32.RegisterRawInputDevices.restype = W.BOOL
    user32.GetRawInputData.argtypes = [W.HANDLE, W.UINT, W.LPVOID, ctypes.POINTER(W.UINT), W.UINT]; user32.GetRawInputData.restype = W.UINT
    user32.GetRawInputDeviceInfoW.argtypes = [W.HANDLE, W.UINT, W.LPVOID, ctypes.POINTER(W.UINT)]; user32.GetRawInputDeviceInfoW.restype = W.UINT
    user32.GetRawInputDeviceList.argtypes = [ctypes.POINTER(RAWINPUTDEVICELIST), ctypes.POINTER(W.UINT), W.UINT]; user32.GetRawInputDeviceList.restype = W.UINT
    user32.GetMessageW.argtypes = [ctypes.POINTER(W.MSG), W.HWND, W.UINT, W.UINT]; user32.GetMessageW.restype = W.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(W.MSG)]; user32.TranslateMessage.restype = W.BOOL
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(W.MSG)]; user32.DispatchMessageW.restype = LRESULT
    user32.SetTimer.argtypes = [W.HWND, ctypes.c_size_t, W.UINT, W.LPVOID]; user32.SetTimer.restype = ctypes.c_size_t
    kernel32.GetModuleHandleW.argtypes = [W.LPCWSTR]; kernel32.GetModuleHandleW.restype = W.HMODULE
    kernel32.CreateFileW.argtypes = [W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE]; kernel32.CreateFileW.restype = W.HANDLE
    kernel32.CloseHandle.argtypes = [W.HANDLE]; kernel32.CloseHandle.restype = W.BOOL
    hid.HidD_GetProductString.argtypes = [W.HANDLE, W.LPVOID, W.ULONG]; hid.HidD_GetProductString.restype = W.BOOLEAN
    hid.HidP_GetUsages.argtypes = [ctypes.c_int, W.USHORT, W.USHORT, ctypes.POINTER(W.USHORT), ctypes.POINTER(W.ULONG), W.LPVOID, W.LPVOID, W.ULONG]
    hid.HidP_GetUsages.restype = ctypes.c_long
    hid.HidP_GetUsageValue.argtypes = [ctypes.c_int, W.USHORT, W.USHORT, W.USHORT, ctypes.POINTER(W.ULONG), W.LPVOID, W.LPVOID, W.ULONG]
    hid.HidP_GetUsageValue.restype = ctypes.c_long
    hid.HidP_GetValueCaps.argtypes = [ctypes.c_int, W.LPVOID, ctypes.POINTER(W.USHORT), W.LPVOID]
    hid.HidP_GetValueCaps.restype = ctypes.c_long
    api.update(user32=user32, kernel32=kernel32, hid=hid)

def info_hid(hdev):
    """(usagepage, usage) del dispositivo, o None si no es HID."""
    inf = RID_DEVICE_INFO(); inf.cbSize = ctypes.sizeof(inf); n = W.UINT(ctypes.sizeof(inf))
    if api["user32"].GetRawInputDeviceInfoW(hdev, RIDI_DEVICEINFO, ctypes.byref(inf), ctypes.byref(n)) == ERROR_U32:
        return None
    if inf.dwType != RIM_TYPEHID:
        return None
    return (inf.d[3] & 0xFFFF, (inf.d[3] >> 16) & 0xFFFF)

def nombre_dispositivo(hdev):
    u32, k32 = api["user32"], api["kernel32"]
    n = W.UINT(0)
    u32.GetRawInputDeviceInfoW(hdev, RIDI_DEVICENAME, None, ctypes.byref(n))
    if n.value == 0:
        return "?"
    buf = ctypes.create_unicode_buffer(n.value + 1)
    if u32.GetRawInputDeviceInfoW(hdev, RIDI_DEVICENAME, buf, ctypes.byref(n)) == ERROR_U32:
        return "?"
    h = k32.CreateFileW(buf.value, 0, 3, None, 3, 0, None)     # acceso 0: solo para preguntar el nombre, sin abrir el volante
    if not h or h == W.HANDLE(-1).value:
        return "?"
    try:
        pb = ctypes.create_unicode_buffer(256)
        if api["hid"].HidD_GetProductString(h, pb, ctypes.sizeof(pb)):
            return pb.value.strip() or "?"
        return "?"
    finally:
        k32.CloseHandle(h)

def preparar(hdev):
    d = dispositivos.get(hdev)
    if d is not None:
        return d
    u32 = api["user32"]
    n = W.UINT(0)
    u32.GetRawInputDeviceInfoW(hdev, RIDI_PREPARSEDDATA, None, ctypes.byref(n))
    ppd = ctypes.create_string_buffer(max(n.value, 1))
    if n.value == 0 or u32.GetRawInputDeviceInfoW(hdev, RIDI_PREPARSEDDATA, ppd, ctypes.byref(n)) == ERROR_U32:
        ppd = None
    d = dict(nombre=nombre_dispositivo(hdev), ppd=ppd, prev=set(), eje=None, t_eje=0.0, v_eje=None)
    if ppd is not None:
        d["eje"] = rango_eje_x(ppd, d["nombre"])
    dispositivos[hdev] = d
    if d["eje"] is not None:
        leer_giro_directo(hdev, d)
    salida("MANDO", d["nombre"], "?", "?")
    return d

def rango_eje_x(ppd, nombre):
    """(minimo, maximo, bits) del eje X (giro del volante) segun la descripcion HID del dispositivo, o None."""
    try:
        caps = ctypes.create_string_buffer(72 * 64); n = W.USHORT(64)
        st = api["hid"].HidP_GetValueCaps(0, caps, ctypes.byref(n), ppd)
        if (st & 0xFFFFFFFF) != HIDP_STATUS_SUCCESS:
            return None
        for i in range(n.value):
            b = caps.raw[i * 72:(i + 1) * 72]
            pagina = struct.unpack_from("H", b, 0)[0]; es_rango = b[12]
            bits = struct.unpack_from("H", b, 18)[0]
            lmin, lmax = struct.unpack_from("ii", b, 40)
            u0, u1 = struct.unpack_from("HH", b, 56)
            if pagina == 0x01 and (u0 == 0x30 or (es_rango and u0 <= 0x30 <= u1)):
                if lmax <= lmin:                              # sin rango logico declarado: se usa el de los bits
                    lmin, lmax = 0, (1 << bits) - 1
                if lmin < 0 and lmax > 0:
                    pass
                elif lmin == 0 and lmax < 0:                  # algunos declaran el maximo como negativo (sin signo)
                    lmax = (1 << bits) - 1
                salida("LOG", "eje de giro de '%s': de %d a %d (%d bits)" % (nombre, lmin, lmax, bits))
                return (lmin, lmax, bits)
    except Exception as e:
        salida("LOG", "no se pudo leer la descripcion de los ejes de '%s': %r" % (nombre, e))
    return None

def leer_giro_directo(hdev, d):
    """Raw Input deja de dar el giro cuando otra ventana esta delante (los botones si llegan). Se lee tambien directamente
    del volante, en modo COMPARTIDO y solo lectura: no lo reserva ni toca la fuerza; el juego lo sigue teniendo entero."""
    try:
        u32, k32, hid = api["user32"], api["kernel32"], api["hid"]
        n = W.UINT(0)
        u32.GetRawInputDeviceInfoW(hdev, RIDI_DEVICENAME, None, ctypes.byref(n))
        ruta = ctypes.create_unicode_buffer(n.value + 1)
        if n.value == 0 or u32.GetRawInputDeviceInfoW(hdev, RIDI_DEVICENAME, ruta, ctypes.byref(n)) == ERROR_U32:
            return
        caps = ctypes.create_string_buffer(64)
        hid.HidP_GetCaps.argtypes = [W.LPVOID, W.LPVOID]; hid.HidP_GetCaps.restype = ctypes.c_long
        if (hid.HidP_GetCaps(d["ppd"], caps) & 0xFFFFFFFF) != HIDP_STATUS_SUCCESS:
            return
        largo = struct.unpack_from("H", caps.raw, 4)[0]          # InputReportByteLength
        h = k32.CreateFileW(ruta.value, 0x80000000, 3, None, 3, 0, None)   # GENERIC_READ, compartido para leer y escribir
        if not h or h == W.HANDLE(-1).value:
            salida("LOG", "lectura directa del giro de '%s': no se pudo abrir (%d); solo Raw Input" % (d["nombre"], ctypes.get_last_error()))
            return
        k32.ReadFile.argtypes = [W.HANDLE, W.LPVOID, W.DWORD, ctypes.POINTER(W.DWORD), W.LPVOID]; k32.ReadFile.restype = W.BOOL
    except Exception as e:
        salida("LOG", "lectura directa del giro: %r" % (e,)); return

    def bucle():
        buf = ctypes.create_string_buffer(max(largo, 1)); leido = W.DWORD(0)
        while True:
            if not k32.ReadFile(h, buf, largo, ctypes.byref(leido), None):
                salida("LOG", "lectura directa del giro de '%s': terminada (%d)" % (d["nombre"], ctypes.get_last_error()))
                return
            try:
                leer_eje(d, buf, leido.value)
            except Exception:
                pass
    threading.Thread(target=bucle, daemon=True).start()
    salida("LOG", "lectura directa del giro de '%s': activa (informes de %d bytes)" % (d["nombre"], largo))

def leer_eje(d, informe, tam):
    if d["eje"] is None:
        return
    v = W.ULONG(0)
    st = api["hid"].HidP_GetUsageValue(0, 0x01, 0, 0x30, ctypes.byref(v), d["ppd"], informe, tam)
    if (st & 0xFFFFFFFF) != HIDP_STATUS_SUCCESS:
        return
    lmin, lmax, bits = d["eje"]
    x = v.value
    if lmin < 0 and x >= (1 << (bits - 1)):                  # valor con signo
        x -= (1 << bits)
    f = max(-1.0, min(1.0, 2.0 * (x - lmin) / float(lmax - lmin) - 1.0))
    ahora = time.time()
    with _cerrojo_eje:                               # se llama desde dos hilos
        if not ((d["v_eje"] is None or abs(f - d["v_eje"]) > 1e-5) and ahora - d["t_eje"] >= 0.008):
            return
        d["v_eje"] = f; d["t_eje"] = ahora
    salida("EJE", d["nombre"], "%.6f" % f)

def leer_wm_input(lparam):
    u32 = api["user32"]; tcab = ctypes.sizeof(RAWINPUTHEADER)
    n = W.UINT(0)
    u32.GetRawInputData(lparam, RID_INPUT, None, ctypes.byref(n), tcab)
    if n.value == 0:
        return
    buf = ctypes.create_string_buffer(n.value)
    if u32.GetRawInputData(lparam, RID_INPUT, buf, ctypes.byref(n), tcab) == ERROR_U32:
        return
    raw = buf.raw
    cab = RAWINPUTHEADER.from_buffer_copy(raw[:tcab])
    estado["wm"] += 1
    if cab.dwType != RIM_TYPEHID:
        return
    d = preparar(cab.hDevice)
    if d["ppd"] is None:
        if estado["detalles"] < 3:
            estado["detalles"] += 1; salida("LOG", "DIAG: sin datos de formato (preparsed) para '%s'" % d["nombre"])
        return
    tam, cuenta = struct.unpack_from("II", raw, tcab)
    ini = tcab + 8
    for r in range(cuenta):
        informe = ctypes.create_string_buffer(raw[ini + r * tam: ini + (r + 1) * tam], tam)
        leer_eje(d, informe, tam)
        lista = (W.USHORT * 512)(); largo = W.ULONG(512)
        st = api["hid"].HidP_GetUsages(0, 0x09, 0, lista, ctypes.byref(largo), d["ppd"], informe, tam)   # 0 = entrada, 0x09 = botones
        if estado["detalles"] < 6:
            estado["detalles"] += 1
            salida("LOG", "DIAG: informe de '%s': %d bytes, primer byte %d, estado HID 0x%08X, botones apretados %d"
                   % (d["nombre"], tam, informe.raw[0], st & 0xFFFFFFFF, largo.value if (st & 0xFFFFFFFF) == HIDP_STATUS_SUCCESS else -1))
        if (st & 0xFFFFFFFF) != HIDP_STATUS_SUCCESS:
            estado["fallos_hid"] += 1
            continue
        ahora = {int(lista[i]) for i in range(largo.value)}
        for u in sorted(ahora - d["prev"]):
            salida("BOTON", d["nombre"], u - 1)          # el boton 1 de Windows es el numero 0
            estado["n"] += 1
        d["prev"] = ahora

def _wndproc(hwnd, msg, wparam, lparam):
    if msg == WM_INPUT:
        try:
            leer_wm_input(lparam)
        except Exception as e:
            salida("LOG", "error leyendo el volante: %r" % (e,))
    elif msg == WM_TIMER:
        salida("VIVO")
        if time.time() - estado["t0"] < 180 and time.time() - estado["t_diag"] >= 20:   # diagnostico los 3 primeros minutos
            estado["t_diag"] = time.time()
            salida("LOG", "DIAG: mensajes del volante recibidos %d | fallos al leer botones %d | pulsaciones %d" % (estado["wm"], estado["fallos_hid"], estado["n"]))
        if time.time() - estado["t_resumen"] > 300:
            salida("LOG", "sigue leyendo; pulsaciones en los ultimos 5 min: %d" % estado["n"])
            estado["n"] = 0; estado["t_resumen"] = time.time()
    return api["user32"].DefWindowProcW(hwnd, msg, wparam, lparam)

wndproc = WNDPROC(_wndproc)          # se guarda en una variable global para que no se libere

def main():
    salida("LOG", "paso 1: Raw Input (solo escucha, no reserva el volante)")
    cargar_api()
    u32, k32 = api["user32"], api["kernel32"]
    hinst = k32.GetModuleHandleW(None)
    wc = WNDCLASSW(); wc.lpfnWndProc = wndproc; wc.hInstance = hinst; wc.lpszClassName = "VRRealHandsLectorVolante"
    if not u32.RegisterClassW(ctypes.byref(wc)):
        raise OSError("RegisterClassW fallo: %d" % ctypes.get_last_error())
    hwnd = u32.CreateWindowExW(0, wc.lpszClassName, "lector", 0, 0, 0, 0, 0, W.HWND(-3), None, hinst, None)   # ventana invisible de solo mensajes
    if not hwnd:
        raise OSError("CreateWindowExW fallo: %d" % ctypes.get_last_error())
    regs = (RAWINPUTDEVICE * len(USOS))(*[RAWINPUTDEVICE(p, u, RIDEV_INPUTSINK, hwnd) for p, u in USOS])
    if not u32.RegisterRawInputDevices(regs, len(USOS), ctypes.sizeof(RAWINPUTDEVICE)):
        raise OSError("RegisterRawInputDevices fallo: %d" % ctypes.get_last_error())
    salida("LOG", "paso 2: escuchando joysticks, gamepads y volantes")
    n = W.UINT(0)
    u32.GetRawInputDeviceList(None, ctypes.byref(n), ctypes.sizeof(RAWINPUTDEVICELIST))
    lista = (RAWINPUTDEVICELIST * max(n.value, 1))()
    n2 = u32.GetRawInputDeviceList(lista, ctypes.byref(n), ctypes.sizeof(RAWINPUTDEVICELIST))
    encontrados = 0
    if n2 != ERROR_U32:
        for i in range(n2):
            if info_hid(lista[i].hDevice) in USOS:
                preparar(lista[i].hDevice); encontrados += 1
    u32.SetTimer(hwnd, 1, 2000, None)
    salida("LOG", "paso 3: listo, %d mando(s)" % encontrados)
    msg = W.MSG()
    while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        u32.TranslateMessage(ctypes.byref(msg)); u32.DispatchMessageW(ctypes.byref(msg))

if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        salida("LOG", "ERROR en el lector del volante: " + traceback.format_exc().replace("\n", " | "))
