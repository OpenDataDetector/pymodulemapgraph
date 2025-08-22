from __future__ import annotations

import ctypes
import typing as t

if t.TYPE_CHECKING:
    from .._common import IntPtr, DoublePtr, VoidPtr


class EdgeLayerConnectorLib(t.Protocol):
    @staticmethod
    def EdgeLayerConnector(
        narg: ctypes.c_int, argv: ctypes.Array[ctypes.c_char_p]
    ) -> VoidPtr: ...

    @staticmethod
    def Destructor(handle: VoidPtr) -> None: ...

    @staticmethod
    def read_graph(handle: VoidPtr, files: ctypes.Array[ctypes.c_char_p]) -> None: ...

    @staticmethod
    def build_graph(
        handle: VoidPtr,
        vertices: IntPtr,
        nb_vertices: ctypes.c_int,
        edges_source: IntPtr,
        edges_target: IntPtr,
        edges_weights: DoublePtr,
        nb_edges: ctypes.c_int,
    ) -> None: ...

    @staticmethod
    def build_tracks(handle: VoidPtr) -> None: ...

    @staticmethod
    def filter(handle: VoidPtr) -> None: ...

    @staticmethod
    def nb_tracks(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def max_hits_per_track(handle: VoidPtr) -> ctypes.c_int: ...

    @staticmethod
    def send_tracks_to_CPU(handle: VoidPtr) -> None: ...

    @staticmethod
    def nb_hits_per_track(handle: VoidPtr, n_hits: IntPtr) -> None: ...

    @staticmethod
    def tracks(handle: VoidPtr, hits: IntPtr) -> None: ...
