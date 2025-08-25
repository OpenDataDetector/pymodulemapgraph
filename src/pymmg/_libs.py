from __future__ import annotations

import ctypes
import pathlib
import typing

from ._common import LOGGER

if typing.TYPE_CHECKING:
    from .typing import PyMmgWrapperLib

_CURRENT_PATH = pathlib.Path(__file__)
_CURRENT_DIR = _CURRENT_PATH.parent

pymmg_wrap_lib_path = _CURRENT_DIR / "libs" / "libPyMmgWrapper.so"
LOGGER.info("Loading %s", pymmg_wrap_lib_path)

pymmg_wrap_lib: PyMmgWrapperLib = ctypes.CDLL(
    str(pymmg_wrap_lib_path),
    mode=ctypes.RTLD_GLOBAL,
)  # type: ignore[assignment]
