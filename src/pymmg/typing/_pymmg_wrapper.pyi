from __future__ import annotations

import ctypes
import typing as t

if t.TYPE_CHECKING:
    from .._common import IntPtr, Uint64Ptr, DoublePtr, VoidPtr


class PyMmgWrapperLib(t.Protocol):
    # ========================================
    # GraphBuilder Functions (gb_ prefix)
    # ========================================

    @staticmethod
    def gb_GraphBuilder(
        narg: ctypes.c_int,
        argv: ctypes.Array[ctypes.c_char_p],
        status: IntPtr | None = None,
    ) -> VoidPtr: ...

    @staticmethod
    def gb_Destructor(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def gb_nb_nodes(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def gb_nb_edges(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def gb_build(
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
    def gb_build_all_events(handle: VoidPtr) -> None: ...

    @staticmethod
    def gb_R(handle: VoidPtr) -> DoublePtr: ...

    @staticmethod
    def gb_hitID_cpu(handle: VoidPtr, hit_id: Uint64Ptr) -> None: ...

    @staticmethod
    def gb_R_cpu(handle: VoidPtr, r: DoublePtr) -> None: ...

    @staticmethod
    def gb_z_cpu(handle: VoidPtr, z: DoublePtr) -> None: ...

    @staticmethod
    def gb_eta_cpu(handle: VoidPtr, eta: DoublePtr) -> None: ...

    @staticmethod
    def gb_phi_cpu(handle: VoidPtr, phi: DoublePtr) -> None: ...

    @staticmethod
    def gb_edge_source_cpu(handle: VoidPtr, source: IntPtr) -> None: ...

    @staticmethod
    def gb_ACORN_edge_source_cpu(handle: VoidPtr, source: IntPtr) -> None: ...

    @staticmethod
    def gb_edge_target_cpu(handle: VoidPtr, target: IntPtr) -> None: ...

    @staticmethod
    def gb_ACORN_edge_target_cpu(handle: VoidPtr, target: IntPtr) -> None: ...

    @staticmethod
    def gb_dR_cpu(handle: VoidPtr, dr: DoublePtr) -> None: ...

    @staticmethod
    def gb_dz_cpu(handle: VoidPtr, dz: DoublePtr) -> None: ...

    @staticmethod
    def gb_deta_cpu(handle: VoidPtr, deta: DoublePtr) -> None: ...

    @staticmethod
    def gb_dphi_cpu(handle: VoidPtr, dphi: DoublePtr) -> None: ...

    @staticmethod
    def gb_phi_slope_cpu(handle: VoidPtr, phi_slope: DoublePtr) -> None: ...

    @staticmethod
    def gb_r_phi_slope_cpu(handle: VoidPtr, r_phi_slope: DoublePtr) -> None: ...

    @staticmethod
    def gb_save(handle: VoidPtr, event_id: ctypes.c_char_p) -> None: ...

    # ========================================
    # EdgeLayerConnector Functions (elc_ prefix)
    # ========================================

    @staticmethod
    def elc_EdgeLayerConnector(
        narg: ctypes.c_int, argv: ctypes.Array[ctypes.c_char_p]
    ) -> VoidPtr: ...

    @staticmethod
    def elc_Destructor(handle: VoidPtr) -> None: ...

    @staticmethod
    def elc_read_graph(
        handle: VoidPtr, files: ctypes.Array[ctypes.c_char_p]
    ) -> None: ...

    @staticmethod
    def elc_build_graph(
        handle: VoidPtr,
        vertices: IntPtr,
        nb_vertices: ctypes.c_int,
        edges_source: IntPtr,
        edges_target: IntPtr,
        edges_weights: DoublePtr,
        nb_edges: ctypes.c_int,
    ) -> None: ...

    @staticmethod
    def elc_build_tracks(handle: VoidPtr) -> None: ...

    @staticmethod
    def elc_filter(handle: VoidPtr) -> None: ...

    @staticmethod
    def elc_nb_tracks(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def elc_max_hits_per_track(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def elc_send_tracks_to_CPU(handle: VoidPtr) -> None: ...

    @staticmethod
    def elc_nb_hits_per_track(handle: VoidPtr, n_hits: IntPtr) -> None: ...

    @staticmethod
    def elc_tracks(handle: VoidPtr, hits: IntPtr) -> None: ...
