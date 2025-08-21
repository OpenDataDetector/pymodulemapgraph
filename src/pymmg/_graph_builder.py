from __future__ import annotations

import ctypes
import logging
import pathlib
import typing

import numpy as np
import torch

from ._common import IntPtr, Uint64Ptr, DoublePtr

if typing.TYPE_CHECKING:
    from .typing import GraphBuilderLib


_LOGGER = logging.getLogger("pymmg")

_CURRENT_PATH = pathlib.Path(__file__)
_CURRENT_DIR = _CURRENT_PATH.parent
lib_path = _CURRENT_DIR / "libs" / "libCuPyGraphBuilder.so"
_LOGGER.info("Loading %s", lib_path)

graph_builder_lib: GraphBuilderLib = ctypes.CDLL(
    str(lib_path),
    mode=ctypes.RTLD_GLOBAL,
)  # type: ignore[assignment]


def init_graph_builder(module_map_path: str) -> None:
    options = (ctypes.c_char_p * 11)(
        b"GraphBuilder.exe",
        b"--gpu-nb-blocks=512",
        b"--gpu-nb-events=1",
        b"--gpu-core=1",
        bytes("--input-module-map=" + module_map_path, "utf-8"),
        b"--output-dir=OUTPUT_DIR_GEN",
        b"--give-true-graph=False",
        b"--save-graph-on-disk-graphml=False",
        b"--save-graph-on-disk-npz=False",
        b"--save-graph-on-disk-pyg=False",
        b"--save-graph-on-disk-csv=False",
    )

    graph_builder_lib.GraphBuilder(len(options), options)


def build_edge_index(
    hit_id: torch.Tensor,
    hit_module_id: torch.Tensor,
    hit_x: torch.Tensor,
    hit_y: torch.Tensor,
    hit_z: torch.Tensor,
    nb_hits: int,
    event_id: str | None = None,
) -> torch.Tensor:
    eventID = ctypes.c_char_p(bytes("" if event_id is None else event_id, "utf-8"))
    hitID = hit_id.numpy().astype(np.uint64)
    moduleID = hit_module_id.numpy().astype(np.uint64)

    x = hit_x.numpy().astype(np.float64)
    y = hit_y.numpy().astype(np.float64)
    z = hit_z.numpy().astype(np.float64)

    hitID_ptr = ctypes.cast(hitID.ctypes.data, Uint64Ptr)
    moduleID_ptr = ctypes.cast(moduleID.ctypes.data, Uint64Ptr)

    x_ptr = ctypes.cast(x.ctypes.data, DoublePtr)
    y_ptr = ctypes.cast(y.ctypes.data, DoublePtr)
    z_ptr = ctypes.cast(z.ctypes.data, DoublePtr)

    size = ctypes.c_int(nb_hits)

    graph_builder_lib.build(
        eventID,
        hitID_ptr,
        moduleID_ptr,
        x_ptr,
        y_ptr,
        z_ptr,
        size,
    )

    nb_edges = int(graph_builder_lib.nb_edges())

    src_malloc = torch.empty(nb_edges, dtype=torch.int)
    src_int_ptr = ctypes.cast(src_malloc.data_ptr(), IntPtr)
    graph_builder_lib.ACORN_edge_source_cpu(src_int_ptr)
    src = as_int_vector(src_int_ptr, nb_edges)

    dst_malloc = torch.empty(nb_edges, dtype=torch.int)
    dst_int_ptr = ctypes.cast(dst_malloc.data_ptr(), IntPtr)
    graph_builder_lib.ACORN_edge_target_cpu(dst_int_ptr)
    dst = as_int_vector(dst_int_ptr, nb_edges)

    edge_index = torch.cat(
        (
            src.reshape(1, -1),
            dst.reshape(1, -1),
        ),
        dim=0,
    ).to(torch.int64)

    return edge_index


def as_int_vector(pointer: IntPtr, size: int) -> torch.Tensor:
    arr = (pointer._type_ * size).from_address(ctypes.addressof(pointer.contents))
    return torch.frombuffer(arr, dtype=torch.int).view(size)


class GraphBuilder:
    def __init__(self, module_map_path: str):
        init_graph_builder(module_map_path)

    def __del__(self):
        graph_builder_lib.Destructor()

    def build_edge_index(
        self,
        hit_id: torch.Tensor,
        hit_module_id: torch.Tensor,
        hit_x: torch.Tensor,
        hit_y: torch.Tensor,
        hit_z: torch.Tensor,
        nb_hits: int,
    ) -> torch.Tensor:
        return build_edge_index(hit_id, hit_module_id, hit_x, hit_y, hit_z, nb_hits)
