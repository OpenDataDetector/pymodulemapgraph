from __future__ import annotations

import ctypes
import logging
import pathlib
import typing

import numpy as np
import torch

if typing.TYPE_CHECKING:
    from .typing import EdgeLayerConnectorLib, IntPtr, FloatPtr


_LOGGER = logging.getLogger("pymmg")

_CURRENT_PATH = pathlib.Path(__file__)
_CURRENT_DIR = _CURRENT_PATH.parent
lib_path = _CURRENT_DIR / "libs" / "libCuPyEdgeLayerConnector.so"
_LOGGER.info("Loading %s", lib_path)

edge_layer_connector_lib: EdgeLayerConnectorLib = ctypes.CDLL(
    str(lib_path),
    mode=ctypes.RTLD_GLOBAL,
)  # type: ignore[assignment]


def init_edge_layer_connector() -> None:  # TODO : handle arguments
    options = (ctypes.c_char_p * 8)(
        b"EdgeLayerConnector.cu.exe",
        b"--gpu-nb-blocks=512",
        b"--gpu-core=0",
        b"--edge-layer-connector-min-hits=4",
        b"--edge-layer-connector-weights-cut=0.01",
        b"--input-dir=/tmp",
        b"--input-filename-pattern=csv",
        b"--output-dir=OUTPUT_DIR_GEN",
    )

    edge_layer_connector_lib.EdgeLayerConnector(len(options), options)


def trim_trailing_zeros(seq: torch.Tensor):
    non_zero = (seq != 0).nonzero(as_tuple=True)[0]
    if len(non_zero) == 0:
        return seq[:0]
    last_idx = non_zero[-1].item() + 1
    return seq[:last_idx]


def write_tensors_to_file(tensors, filename):
    with open(filename, "w") as f:
        for t in tensors:
            values = t.tolist()
            line = " ".join(str(v) for v in values)
            f.write(line + "\n")


def as_vector(pointer, size, torch_type):
    arr = (pointer._type_ * size).from_address(ctypes.addressof(pointer.contents))
    return torch.frombuffer(arr, dtype=torch_type).view(size)


def build_tracks_one_evt(hit_id, edge_index, edge_scores):
    src, dst = edge_index
    vertices = hit_id.numpy().astype(np.int32)
    edges_source = src.numpy().astype(np.int32)
    edges_target = dst.numpy().astype(np.int32)
    edges_weight = edge_scores.numpy().astype(np.float64)
    nb_vertices = len(vertices)
    nb_edges = len(edges_source)

    vertices_ptr = ctypes.cast(vertices.ctypes.data, IntPtr)
    edges_source_ptr = ctypes.cast(edges_source.ctypes.data, IntPtr)
    edges_target_ptr = ctypes.cast(edges_target.ctypes.data, IntPtr)
    edges_weight_ptr = ctypes.cast(edges_weight.ctypes.data, FloatPtr)

    edge_layer_connector_lib.build_graph(
        vertices_ptr,
        nb_vertices,
        edges_source_ptr,
        edges_target_ptr,
        edges_weight_ptr,
        nb_edges,
    )

    edge_layer_connector_lib.build_tracks()
    edge_layer_connector_lib.filter()
    nb_tracks = edge_layer_connector_lib.nb_tracks()
    print("nb tracks = ", nb_tracks)

    v = torch.empty(nb_tracks, dtype=torch.int)
    nb_hits_ptr = ctypes.cast(v.data_ptr(), IntPtr)
    edge_layer_connector_lib.nb_hits_per_track(nb_hits_ptr)
    nb_hits_py = as_vector(nb_hits_ptr, nb_tracks, torch.int)
    print("first nb hits = ", nb_hits_py)

    max_hits_per_track = edge_layer_connector_lib.max_hits_per_track()
    w = torch.empty(nb_tracks * max_hits_per_track, dtype=torch.int)
    tracks_ptr = ctypes.cast(w.data_ptr(), IntPtr)
    edge_layer_connector_lib.tracks(tracks_ptr)
    tracks_py = as_vector(tracks_ptr, nb_tracks * max_hits_per_track, torch.int)
    print("hits = ", tracks_py)

    tracks = torch.split(tracks_py, max_hits_per_track)
    tracks = [trim_trailing_zeros(track) for track in tracks]
    print("tracks = ", tracks[:10])

    # return tracks

    # test
    write_tensors_to_file(tracks, "tracks.txt")

    edge_layer_connector_lib.Destructor()


class EdgeLayerConnector:
    def __init__(self):  # TODO : handle arguments
        init_edge_layer_connector()

    def build_tracks_one_evt(self, event):
        return build_tracks_one_evt(event.hit_id, event.edge_index, event.edge_scores)
