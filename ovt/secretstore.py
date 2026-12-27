"""Protects the cloud API key stored in settings.json.

Windows: DPAPI, so the file is useless on another account or PC (after moving the program, type the key again).
Other systems (only used for development): stored as is."""
import base64
import sys

PREFIX = "dpapi:"


def _dpapi(data: bytes, encrypt: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]

    crypt32, kernel32 = ctypes.WinDLL("crypt32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
    fn = crypt32.CryptProtectData if encrypt else crypt32.CryptUnprotectData
    fn.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   wintypes.DWORD, ctypes.POINTER(Blob)]
    fn.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    buf = ctypes.create_string_buffer(data, len(data))
    src, out = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), Blob()
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(out)):      # 1 = never show a dialog
        raise OSError(ctypes.get_last_error(), "DPAPI failed")
    try:
        return ctypes.string_at(out.data, out.size)
    finally:
        kernel32.LocalFree(out.data)


def protect(secret: str) -> str:
    if not secret or sys.platform != "win32":
        return secret
    try:
        return PREFIX + base64.b64encode(_dpapi(secret.encode("utf-8"), True)).decode("ascii")
    except OSError:
        return ""            # never fall back to writing the key in clear text on Windows


def reveal(stored: str) -> str:
    if not stored.startswith(PREFIX):
        return stored        # a key saved by an older version: encrypted at the next save
    if sys.platform != "win32":
        return ""
    try:
        return _dpapi(base64.b64decode(stored[len(PREFIX):]), False).decode("utf-8")
    except (OSError, ValueError):
        return ""            # other PC / account: ask the user again
