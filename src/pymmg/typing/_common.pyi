import ctypes
import typing as t

Uint64Ptr: t.TypeAlias = ctypes._Pointer[
    ctypes.c_uint64
]  # pyright: ignore[reportPrivateUsage]
IntPtr: t.TypeAlias = ctypes._Pointer[
    ctypes.c_int
]  # pyright: ignore[reportPrivateUsage]
FloatPtr: t.TypeAlias = ctypes._Pointer[
    ctypes.c_float
]  # pyright: ignore[reportPrivateUsage]
DoublePtr: t.TypeAlias = ctypes._Pointer[
    ctypes.c_double
]  # pyright: ignore[reportPrivateUsage]
