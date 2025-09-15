from __future__ import annotations

import typing

import numpy as np
import torch

from ._common import Event
from .libs import pybindmmg
from ._cuda_device import CudaDevice, CudaException


def _trim_trailing_zeros(seq: torch.Tensor):
    non_zero = (seq != 0).nonzero(as_tuple=True)[0]
    if len(non_zero) == 0:
        return seq[:0]
    last_idx = int(non_zero[-1].item()) + 1
    return seq[:last_idx]


def _write_tensors_to_file(tensors: typing.Sequence[torch.Tensor], filename: str):  # type: ignore[deprecated]
    with open(filename, "w") as f:
        for t in tensors:
            values: list[typing.Union[float, int]] = t.tolist()  # type: ignore[assignment,deprecated]
            line = " ".join(str(v) for v in values)
            assert f.write(line + "\n") == len(line) + 1, "Write error"


class EdgeLayerConnector:
    _wrapped: pybindmmg.EdgeLayerConnectorWrapper

    def __init__(self, device: int = 0, nb_blocks: int = 512, weights_cut: float = 0.01, min_hits: int = 4) -> None:
        self._wrapped = pybindmmg.EdgeLayerConnectorWrapper(device, nb_blocks, weights_cut, min_hits)

    def __del__(self):
        del self._wrapped
        if CudaDevice.show_last_error(throw=False, print=False) != 0:
            print("CUDA error after deleting EdgeLayerConnector -- you may (probably) ignore this.")

    def build_tracks_one_evt(self, event: Event, write_to: str | None = None):
        hit_id = event.hit_id
        edge_scores = event.edge_scores.numpy()

        src, dst = event.edge_index.numpy()
        vertices = event.hit_id.numpy().astype(np.int32)
        nb_vertices = len(hit_id)
        nb_edges = len(src)

        self._wrapped.build_graph(
            vertices,
            nb_vertices,
            src,
            dst,
            edge_scores,
            nb_edges,
        )

        self._wrapped.build_tracks()
        nb_tracks = self._wrapped.nb_tracks()
        print("nb tracks (before filter) = ", nb_tracks)
        self._wrapped.filter()
        nb_tracks = self._wrapped.nb_tracks()
        print("nb tracks (after filter) = ", nb_tracks)

        nb_hits = torch.empty(nb_tracks, dtype=torch.int)
        self._wrapped.nb_hits_per_track(nb_hits.numpy())
        print("first nb hits = ", nb_hits)

        max_hits_per_track = self._wrapped.max_hits_per_track()
        tracks = torch.empty(nb_tracks * max_hits_per_track, dtype=torch.int)
        self._wrapped.tracks(tracks.numpy())
        print("hits = ", tracks)

        tracks = torch.split(tracks, max_hits_per_track)
        track_list = [_trim_trailing_zeros(track) for track in tracks]
        print("tracks = ", track_list[:10])

        # return tracks

        # test
        if write_to is not None:
            _write_tensors_to_file(track_list, write_to)
