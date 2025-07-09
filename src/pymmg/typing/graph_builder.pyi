from __future__ import annotations

import ctypes

import typing as t

Uint64Ptr: t.TypeAlias = ctypes._Pointer[ctypes.c_uint64]  # pyright: ignore[reportPrivateUsage]
DoublePtr: t.TypeAlias = ctypes._Pointer[ctypes.c_double]  # pyright: ignore[reportPrivateUsage]
IntPtr: t.TypeAlias = ctypes._Pointer[ctypes.c_int]  # pyright: ignore[reportPrivateUsage]

class GraphBuilderLib(t.Protocol):
    @staticmethod
    def GraphBuilder(narg: int, argv: ctypes.Array[ctypes.c_char_p]) -> None: ...
    @staticmethod
    def build(
        event_id: ctypes.c_char_p,
        hit_id: Uint64Ptr,
        module_id: Uint64Ptr,
        x: DoublePtr,
        y: DoublePtr,
        z: DoublePtr,
        size: ctypes.c_int,
    ) -> None: ...
    @staticmethod
    def nb_edges() -> ctypes.c_int: ...
    @staticmethod
    def ACORN_edge_source_cpu(ptr: IntPtr) -> None: ...
    @staticmethod
    def ACORN_edge_target_cpu(ptr: IntPtr) -> None: ...
