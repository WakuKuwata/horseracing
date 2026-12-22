"""Opt-in, process-local research library; installed LightGBM files are never replaced."""
import ctypes
import os
from pathlib import Path


def configure():
    requested = os.environ.get("HORSERACING_QUERY_BAGGING_LIB")
    if not requested:
        return None
    import lightgbm.basic as basic
    import lightgbm.libpath as libpath

    path = Path(requested).resolve(strict=True)
    lib = ctypes.cdll.LoadLibrary(str(path))
    lib.LGBM_GetLastError.restype = ctypes.c_char_p
    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_char_p)
    lib.callback = callback_type(basic._log_callback)
    if lib.LGBM_RegisterLogCallback(lib.callback) != 0:
        raise RuntimeError(lib.LGBM_GetLastError().decode("utf-8"))
    basic._LIB = lib
    libpath._LIB = lib
    return path
