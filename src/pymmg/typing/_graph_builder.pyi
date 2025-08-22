from __future__ import annotations

import ctypes

import typing as t

from .._common import IntPtr, Uint64Ptr, DoublePtr, VoidPtr


class GraphBuilderLib(t.Protocol):
    @staticmethod
    def GraphBuilder(
        narg: ctypes.c_int,
        argv: ctypes.Array[ctypes.c_char_p],
        status: IntPtr | None = None,
    ) -> VoidPtr: ...

    @staticmethod
    def Destructor(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def nb_nodes(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def nb_edges(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def build(
        handle: VoidPtr,
        event_id: ctypes.c_char_p,
        hit_id: Uint64Ptr,
        module_id: Uint64Ptr,
        x: DoublePtr,
        y: DoublePtr,
        z: DoublePtr,
        size: ctypes.c_int,
    ) -> None: ...

    @staticmethod
    def build_all_events(handle: VoidPtr) -> None: ...

    @staticmethod
    def R(handle: VoidPtr) -> DoublePtr: ...

    @staticmethod
    def hitID_cpu(handle: VoidPtr, hit_id: Uint64Ptr) -> None: ...

    @staticmethod
    def R_cpu(handle: VoidPtr, r: DoublePtr) -> None: ...

    @staticmethod
    def z_cpu(handle: VoidPtr, z: DoublePtr) -> None: ...

    @staticmethod
    def eta_cpu(handle: VoidPtr, eta: DoublePtr) -> None: ...

    @staticmethod
    def phi_cpu(handle: VoidPtr, phi: DoublePtr) -> None: ...

    @staticmethod
    def edge_source_cpu(handle: VoidPtr, source: IntPtr) -> None: ...

    @staticmethod
    def ACORN_edge_source_cpu(handle: VoidPtr, source: IntPtr) -> None: ...

    @staticmethod
    def edge_target_cpu(handle: VoidPtr, target: IntPtr) -> None: ...

    @staticmethod
    def ACORN_edge_target_cpu(handle: VoidPtr, target: IntPtr) -> None: ...

    @staticmethod
    def dR_cpu(handle: VoidPtr, dr: DoublePtr) -> None: ...

    @staticmethod
    def dz_cpu(handle: VoidPtr, dz: DoublePtr) -> None: ...

    @staticmethod
    def deta_cpu(handle: VoidPtr, deta: DoublePtr) -> None: ...

    @staticmethod
    def dphi_cpu(handle: VoidPtr, dphi: DoublePtr) -> None: ...

    @staticmethod
    def phi_slope_cpu(handle: VoidPtr, phi_slope: DoublePtr) -> None: ...

    @staticmethod
    def r_phi_slope_cpu(handle: VoidPtr, r_phi_slope: DoublePtr) -> None: ...

    @staticmethod
    def save(handle: VoidPtr, event_id: ctypes.c_char_p) -> None: ...
