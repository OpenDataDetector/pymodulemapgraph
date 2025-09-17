from __future__ import annotations

import collections.abc

import numpy as np
import torch

from ._common import Event
from .libs import pybindmmg
from ._cuda_device import CudaDevice


def _trim_trailing_zeros(seq: torch.Tensor):
    non_zero = (seq != 0).nonzero(as_tuple=True)[0]
    if len(non_zero) == 0:
        return seq[:0]
    last_idx = int(non_zero[-1].item()) + 1
    return seq[:last_idx]


class EdgeLayerConnector:
    _wrapped: pybindmmg.EdgeLayerConnectorWrapper

    def __init__(
        self,
        device: int = 0,
        nb_blocks: int = 512,
        weights_cut: float = 0.01,
        min_hits: int = 4,
    ) -> None:
        self._wrapped = pybindmmg.EdgeLayerConnectorWrapper(
            device, nb_blocks, weights_cut, min_hits
        )

    def __del__(self):
        del self._wrapped
        if CudaDevice.show_last_error(throw=False, print_error=False) != 0:
            print(
                "CUDA error after deleting EdgeLayerConnector -- you may (probably) ignore this."
            )

    def build_tracks_one_evt(self, event: Event):
        hit_id = event.hit_id
        assert event.edge_scores is not None
        edge_scores = event.edge_scores.numpy()

        assert event.edge_index is not None
        src, dst = event.edge_index.numpy()
        vertices = event.hit_id.numpy().astype(np.int32)
        nb_vertices = len(hit_id)
        nb_edges = len(src)

        self._wrapped.build_graph(
            vertices,  # type: ignore[arg-type]
            nb_vertices,
            src,
            dst,
            edge_scores,  # type: ignore[arg-type]
            nb_edges,
        )

        self._wrapped.build_tracks()
        nb_tracks = self._wrapped.nb_tracks()
        self._wrapped.filter()
        nb_tracks = self._wrapped.nb_tracks()

        nb_hits = torch.empty(nb_tracks, dtype=torch.int)
        self._wrapped.nb_hits_per_track(nb_hits.numpy())  # type: ignore[arg-type]

        max_hits_per_track = self._wrapped.max_hits_per_track()
        tracks = torch.empty(nb_tracks * max_hits_per_track, dtype=torch.int)
        self._wrapped.tracks(tracks.numpy())  # type: ignore[arg-type]

        split_tracks = torch.split(tracks, max_hits_per_track)
        track_list = [_trim_trailing_zeros(track).numpy() for track in split_tracks]

        return track_list
