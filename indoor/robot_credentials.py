"""Current-user Windows DPAPI storage for the simulator's DeepSeek key."""
import ctypes as c
import os
from pathlib import Path
from getpass import getpass

FILE = Path(os.environ["LOCALAPPDATA"]) / "StereoRobot" / "deepseek.dpapi"

class Blob(c.Structure):
    _fields_ = [("size", c.c_uint32), ("data", c.c_void_p)]

def transform(data, protect):
    buf = c.create_string_buffer(data)
    src = Blob(len(data), c.addressof(buf))
    dst = Blob()
    lib = c.windll.crypt32
    fn = lib.CryptProtectData if protect else lib.CryptUnprotectData
    if not fn(c.byref(src), None, None, None, None, 1, c.byref(dst)):
        raise c.WinError()
    try:
        return c.string_at(dst.data, dst.size)
    finally:
        c.memset(dst.data, 0, dst.size)
        c.windll.kernel32.LocalFree(c.c_void_p(dst.data))

def load_key():
    return transform(FILE.read_bytes(), False).decode() if FILE.exists() else ""

if __name__ == "__main__":
    key = getpass("DeepSeek API key (hidden): ").strip()
    if not key.startswith("sk-") or not key.isascii() or len(key)<20:
        raise SystemExit("Invalid format")
    FILE.parent.mkdir(exist_ok=True)
    encrypted = transform(key.encode(), True)
    if transform(encrypted, False).decode()!=key:
        raise SystemExit("DPAPI check failed")
    FILE.write_bytes(encrypted)
    print("Saved and verified:", load_key()==key)
