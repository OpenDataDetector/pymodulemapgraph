from __future__ import annotations

import ctypes

import typing as t

from .._common import IntPtr, FloatPtr


class EdgeLayerConnectorLib(t.Protocol):
    @staticmethod
    def EdgeLayerConnector(narg: int, argv: ctypes.Array[ctypes.c_char_p]) -> None: ...

    @staticmethod
    def build_graph(
        vertices: IntPtr,
        nb_vertices: int,
        edges_source: IntPtr,
        edges_target: IntPtr,
        edges_weights: FloatPtr,
        nb_edges: int,
    ) -> None: ...

    @staticmethod
    def build_tracks() -> None: ...

    @staticmethod
    def filter() -> None: ...

    @staticmethod
    def nb_tracks() -> int: ...

    @staticmethod
    def max_hits_per_track() -> int: ...

    @staticmethod
    def nb_hits_per_track(n_hits: IntPtr) -> None: ...

    @staticmethod
    def tracks(hits: IntPtr) -> None: ...

    @staticmethod
    def Destructor() -> None: ...
