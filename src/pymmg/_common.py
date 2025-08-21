import ctypes
import typing as t

if t.TYPE_CHECKING:
    Uint64Ptr: t.TypeAlias = ctypes._Pointer[ctypes.c_uint64]  # pyright: ignore[reportPrivateUsage]
    IntPtr: t.TypeAlias = ctypes._Pointer[ctypes.c_int]  # pyright: ignore[reportPrivateUsage]
    FloatPtr: t.TypeAlias = ctypes._Pointer[ctypes.c_float]  # pyright: ignore[reportPrivateUsage]
    DoublePtr: t.TypeAlias = ctypes._Pointer[ctypes.c_double]  # pyright: ignore[reportPrivateUsage]
else:
    Uint64Ptr = ctypes.POINTER(ctypes.c_uint64)  # pyright: ignore[reportUnreachable]
    IntPtr = ctypes.POINTER(ctypes.c_int)
    FloatPtr = ctypes.POINTER(ctypes.c_float)
    DoublePtr = ctypes.POINTER(ctypes.c_double)
