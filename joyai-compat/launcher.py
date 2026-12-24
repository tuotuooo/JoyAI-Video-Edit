"""JoyAI-Video-Edit desktop launcher.

Double-clickable, self-contained starter: checks whether the local streaming
service is alive, starts it with the bundled embedded Python if needed, shows a
gradient splash window, and opens the browser once /health responds.

Configured roots (can be overridden by JOYAI_PROJECT_ROOT / JOYAI_PYTHON,
or by a joyai.env file placed next to the exe / in the working directory):
  PROJECT_ROOT = C:\\Users\\asus\\WorkBuddy\\2026-12-21-15-32-09
  PYTHON_EXE   = C:\\cuiarm\\ComfyUI_windows_portable\\python_embeded\\python.exe
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from ctypes import wintypes
from pathlib import Path

URL = "http://127.0.0.1:8081/"
HEALTH = URL + "health"
DEFAULT_PROJECT_ROOT = r"C:\Users\asus\WorkBuddy\2026-12-21-15-32-09"
DEFAULT_PYTHON_EXE = r"C:\cuiarm\ComfyUI_windows_portable\python_embeded\python.exe"

_STATUS = "JoyAI-Video-Edit"
_SUBSTATUS = "正在检查服务状态..."
_PROGRESS = 0.05
_HWND = None
_WINDOW_OK = False
_STOP_WINDOW = threading.Event()
_ENV_LOADED = False


def _load_env_file() -> None:
    """Load KEY=VALUE overrides from joyai.env next to the exe or in cwd.

    Existing process environment variables always win; this lets a deployment
    relocate the project / Python runtime without rebuilding the exe.
    """
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    exe_dir = Path(sys.executable).resolve().parent
    for base in (exe_dir, Path(__file__).resolve().parent, Path.cwd(), exe_dir.parent):
        cfg = base / "joyai.env"
        if not cfg.is_file():
            continue
        try:
            for raw in cfg.read_text(encoding="utf-8-sig").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k:
                    os.environ.setdefault(k, v)
        except OSError:
            pass
        break


def _log_path() -> Path:
    return _find_compat_dir() / "launcher_server.log"


def _find_compat_dir() -> Path:
    _load_env_file()
    candidates: list[Path] = []
    env = os.environ.get("JOYAI_PROJECT_ROOT")
    if env:
        candidates.append(Path(env) / "joyai-compat")
    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend([exe_dir, exe_dir.parent, exe_dir.parent.parent, Path(__file__).resolve().parent])
    candidates.append(Path(DEFAULT_PROJECT_ROOT) / "joyai-compat")
    candidates.append(Path.cwd())
    for c in candidates:
        if (c / "run_joyai.py").is_file():
            return c.resolve()
    return (Path(DEFAULT_PROJECT_ROOT) / "joyai-compat").resolve()


def _python_exe() -> str:
    _load_env_file()
    env = os.environ.get("JOYAI_PYTHON")
    if env and Path(env).is_file():
        return env
    if Path(DEFAULT_PYTHON_EXE).is_file():
        return DEFAULT_PYTHON_EXE
    name = Path(sys.executable).name.lower()
    if name in ("python.exe", "pythonw.exe", "python", "python3"):
        return sys.executable
    raise FileNotFoundError(
        "找不到 ARM64 嵌入式 Python。请在 exe 同目录创建 joyai.env，写入：\n"
        "  JOYAI_PROJECT_ROOT=<项目根目录>\n"
        "  JOYAI_PYTHON=<ComfyUI_windows_portable/python_embeded/python.exe>"
    )


def _set_status(title: str, sub: str, progress: float) -> None:
    global _STATUS, _SUBSTATUS, _PROGRESS, _HWND
    _STATUS, _SUBSTATUS, _PROGRESS = title, sub, max(0.0, min(1.0, progress))
    if _WINDOW_OK and _HWND:
        try:
            user32.InvalidateRect(_HWND, None, True)
        except Exception:
            pass


def _healthy(timeout: float = 1.2) -> bool:
    try:
        req = urllib.request.Request(HEALTH, headers={"Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Gradient splash window (Win32 GDI via ctypes; no third-party GUI deps)
# ---------------------------------------------------------------------------
user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

WINDPROC = ctypes.WINFUNCTYPE(
    wintypes.LPARAM, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)


class WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", WINDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HCURSOR),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


class PAINTSTRUCT(ctypes.Structure):
    _fields_ = [
        ("hdc", wintypes.HDC),
        ("fErase", wintypes.BOOL),
        ("rcPaint", wintypes.RECT),
        ("fRestore", wintypes.BOOL),
        ("fIncUpdate", wintypes.BOOL),
        ("rgbReserved", ctypes.c_ubyte * 32),
    ]


user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
user32.RegisterClassW.restype = wintypes.ATOM
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]
user32.CreateWindowExW.restype = wintypes.HWND
user32.BeginPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)]
user32.BeginPaint.restype = wintypes.HDC
user32.EndPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)]
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
user32.DrawTextW.argtypes = [
    wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.RECT), wintypes.UINT
]
user32.GetMessageW.argtypes = [
    ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT
]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.InvalidateRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT), wintypes.BOOL]
user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
user32.UpdateWindow.argtypes = [wintypes.HWND]
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int
gdi32.CreateRoundRectRgn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_int, ctypes.c_int]
gdi32.CreateRoundRectRgn.restype = wintypes.HRGN
user32.SetWindowRgn.argtypes = [wintypes.HWND, wintypes.HRGN, wintypes.BOOL]
gdi32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
user32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH]
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.CreateFontW.argtypes = [ctypes.c_int] * 5 + [wintypes.DWORD] * 8 + [wintypes.LPCWSTR]
gdi32.CreateFontW.restype = wintypes.HFONT

TRANSPARENT = 1
DT_CENTER = 0x00000001
DT_VCENTER = 0x00000004
DT_SINGLELINE = 0x00000020
WS_POPUP = 0x80000000
WS_VISIBLE = 0x10000000
WM_PAINT = 0x000F
WM_CLOSE = 0x0010
WM_DESTROY = 0x0002
WM_ERASEBKGND = 0x0014
SW_SHOW = 5
DEFAULT_CHARSET = 1
FW_BOLD = 700


_GRADIENT_STOPS = [
    (0.00, (140, 86, 255)),
    (0.32, (92, 116, 255)),
    (0.64, (36, 194, 255)),
    (1.00, (0, 224, 178)),
]


def _gradient_color(t: float) -> int:
    t = max(0.0, min(1.0, t))
    for (t0, c0), (t1, c1) in zip(_GRADIENT_STOPS, _GRADIENT_STOPS[1:]):
        if t <= t1:
            f = (t - t0) / max(1e-6, t1 - t0)
            r = int(c0[0] + (c1[0] - c0[0]) * f)
            g = int(c0[1] + (c1[1] - c0[1]) * f)
            b = int(c0[2] + (c1[2] - c0[2]) * f)
            return (b << 16) | (g << 8) | r
    return 0x00B2E000


def _paint_gradient(hdc, rc) -> None:
    step = 8
    w, h = max(1, rc.right), max(1, rc.bottom)
    for y in range(0, h, step):
        y2 = min(y + step, h)
        for x in range(0, w, step):
            t = (x / w) * 0.55 + (y / h) * 0.45
            brush = gdi32.CreateSolidBrush(_gradient_color(t))
            cell = wintypes.RECT(x, y, min(x + step, w), y2)
            user32.FillRect(hdc, ctypes.byref(cell), brush)
            gdi32.DeleteObject(brush)


def _wnd_proc(hwnd, msg, wparam, lparam):
    global _STOP_WINDOW
    if msg == WM_ERASEBKGND:
        return 1
    if msg == WM_PAINT:
        ps = PAINTSTRUCT()
        hdc = user32.BeginPaint(hwnd, ctypes.byref(ps))
        rc = wintypes.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rc))
        # Diagonal violet -> blue -> cyan-mint gradient matching the desktop icon
        _paint_gradient(hdc, rc)
        gdi32.SetBkMode(hdc, TRANSPARENT)
        gdi32.SetTextColor(hdc, 0x00FFFFFF)

        font_title = gdi32.CreateFontW(
            -30, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET,
            0, 0, 0, 0, "Microsoft YaHei UI"
        )
        font_sub = gdi32.CreateFontW(
            -17, 0, 0, 0, 400, 0, 0, 0, DEFAULT_CHARSET,
            0, 0, 0, 0, "Microsoft YaHei UI"
        )
        t_rect = wintypes.RECT(30, 46, rc.right - 30, 108)
        old = gdi32.SelectObject(hdc, font_title)
        user32.DrawTextW(hdc, _STATUS, -1, ctypes.byref(t_rect), DT_CENTER | DT_VCENTER | DT_SINGLELINE)
        s_rect = wintypes.RECT(30, 112, rc.right - 30, 158)
        gdi32.SelectObject(hdc, font_sub)
        user32.DrawTextW(hdc, _SUBSTATUS, -1, ctypes.byref(s_rect), DT_CENTER | DT_VCENTER | DT_SINGLELINE)
        gdi32.SelectObject(hdc, old)
        gdi32.DeleteObject(font_title)
        gdi32.DeleteObject(font_sub)

        # Progress bar track and fill
        track = wintypes.RECT(42, rc.bottom - 44, rc.right - 42, rc.bottom - 32)
        tb = gdi32.CreateSolidBrush(0x00444444)
        user32.FillRect(hdc, ctypes.byref(track), tb)
        gdi32.DeleteObject(tb)
        fill = wintypes.RECT(
            42, rc.bottom - 44,
            42 + int((rc.right - 84) * _PROGRESS), rc.bottom - 32
        )
        fb = gdi32.CreateSolidBrush(0x00FFFFFF)
        user32.FillRect(hdc, ctypes.byref(fill), fb)
        gdi32.DeleteObject(fb)
        user32.EndPaint(hwnd, ctypes.byref(ps))
        return 0
    if msg in (WM_CLOSE, WM_DESTROY):
        _STOP_WINDOW.set()
        return 0
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


_WNDPROC_REF = WINDPROC(_wnd_proc)
user32.DefWindowProcW.argtypes = [
    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
]
user32.DefWindowProcW.restype = wintypes.LPARAM


def _window_loop() -> None:
    global _HWND, _WINDOW_OK
    try:
        w, h = 480, 240
        sw = user32.GetSystemMetrics(0)
        sh = user32.GetSystemMetrics(1)
        x, y = (sw - w) // 2, (sh - h) // 2
        cls = WNDCLASSW()
        cls.style = 0
        cls.lpfnWndProc = _WNDPROC_REF
        cls.hInstance = kernel32.GetModuleHandleW(None)
        cls.lpszClassName = "JoyAIGradientSplash"
        user32.RegisterClassW(ctypes.byref(cls))
        hwnd = user32.CreateWindowExW(
            0, cls.lpszClassName, "JoyAI-Video-Edit",
            WS_POPUP | WS_VISIBLE, x, y, w, h, None, None, cls.hInstance, None
        )
        if not hwnd:
            return
        region = gdi32.CreateRoundRectRgn(0, 0, w + 1, h + 1, 40, 40)
        user32.SetWindowRgn(hwnd, region, True)
        user32.ShowWindow(hwnd, SW_SHOW)
        user32.UpdateWindow(hwnd)
        _HWND = hwnd
        _WINDOW_OK = True
        msg = wintypes.MSG()
        while not _STOP_WINDOW.is_set():
            if user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            else:
                break
    except Exception:
        _WINDOW_OK = False
    finally:
        if _HWND:
            user32.PostMessageW(_HWND, WM_CLOSE, 0, 0)


kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE


def _close_window() -> None:
    global _HWND
    _STOP_WINDOW.set()
    if _HWND:
        try:
            user32.PostMessageW(_HWND, WM_CLOSE, 0, 0)
        except Exception:
            pass
        _HWND = None


def main() -> int:
    args = set(sys.argv[1:])
    no_browser = "--no-browser" in args

    t = threading.Thread(target=_window_loop, daemon=True)
    t.start()
    for _ in range(30):
        if _WINDOW_OK or not t.is_alive():
            break
        time.sleep(0.02)

    try:
        compat = _find_compat_dir()
        _set_status("JoyAI-Video-Edit", "正在检查服务状态...", 0.08)
        if _healthy():
            _set_status("JoyAI-Video-Edit", "服务已在运行，即将打开界面", 1.0)
            time.sleep(0.4)
        else:
            py = _python_exe()
            script = compat / "run_joyai.py"
            if not script.is_file():
                raise FileNotFoundError(f"找不到服务入口: {script}")
            env = os.environ.copy()
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                env.pop(k, None)
            log = open(_log_path(), "ab")
            flags = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED | NEW_GROUP | NO_WINDOW
            _set_status("JoyAI-Video-Edit", "正在启动 GPU 推理服务（首次加载约 1–2 分钟）...", 0.18)
            proc = subprocess.Popen(
                [py, str(script)],
                cwd=str(compat),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=flags,
                close_fds=True,
            )
            log.close()
            deadline = time.monotonic() + 360
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"服务进程提前退出 (code={proc.returncode})，详见 launcher_server.log")
                if _healthy():
                    break
                elapsed = 360 - (deadline - time.monotonic())
                _set_status(
                    "JoyAI-Video-Edit",
                    f"正在加载模型并启动服务... {int(elapsed)}s",
                    0.18 + 0.78 * min(1.0, elapsed / 120.0),
                )
                time.sleep(1.0)
            else:
                raise TimeoutError("等待服务就绪超时，请查看 launcher_server.log")

        _set_status("JoyAI-Video-Edit", "就绪，正在打开浏览器...", 1.0)
        if not no_browser:
            webbrowser.open(URL)
        time.sleep(0.6)
        return 0
    except Exception as e:
        _set_status("JoyAI-Video-Edit", f"启动失败：{e}", 1.0)
        with open(compat / "launcher_error.log", "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {type(e).__name__}: {e}\n{traceback.format_exc()}\n")
        time.sleep(4.0)
        return 1
    finally:
        _close_window()


if __name__ == "__main__":
    raise SystemExit(main())
