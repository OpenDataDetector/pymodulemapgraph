from __future__ import annotations

import ctypes

import numpy as np
import torch

from .libs import pybindmmg
from ._common import Event


class GraphBuilder:
    _wrapped: pybindmmg.GraphBuilderWrapper

    def __init__(self, module_map_path: str):
        self._wrapped = pybindmmg.GraphBuilderWrapper(module_map_path)

    def nb_nodes(self) -> int:
        return self._wrapped.nb_nodes()

    def nb_edges(self) -> int:
        return self._wrapped.nb_edges()

    def build_edge_index_from_event(self, event: Event) -> torch.Tensor:
        return self.build_edge_index(
            event.hit_id,
            event.hit_module_id,
            event.hit_x,
            event.hit_y,
            event.hit_z,
            event.hit_id.shape[0],
        )

    def build_edge_index(
        self,
        hit_id: torch.Tensor,
        hit_module_id: torch.Tensor,
        hit_x: torch.Tensor,
        hit_y: torch.Tensor,
        hit_z: torch.Tensor,
        nb_hits: int,
        event_id: str | None = None,
    ) -> torch.Tensor:

        print(f"From python, {hex(hit_id.data_ptr())=}")
        print(f"From python, {hit_id=}")

        self._wrapped.build(
            "" if event_id is None else event_id,
            hit_id.numpy(),
            hit_module_id.numpy(),
            hit_x.numpy(),
            hit_y.numpy(),
            hit_z.numpy(),
            nb_hits,
        )

        nb_edges = self.nb_edges()

        src_malloc = torch.empty(nb_edges, dtype=torch.int)
        self._wrapped.ACORN_edge_source_cpu(src_malloc.numpy())

        dst_malloc = torch.empty(nb_edges, dtype=torch.int)
        self._wrapped.ACORN_edge_target_cpu(dst_malloc.numpy())

        edge_index = torch.cat(
            (
                src_malloc.reshape(1, -1),
                dst_malloc.reshape(1, -1),
            ),
            dim=0,
        ).to(torch.int64)

        return edge_index
