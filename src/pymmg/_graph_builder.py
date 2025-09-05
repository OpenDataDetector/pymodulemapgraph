from __future__ import annotations


import numpy as np
import torch

from .libs import pybindmmg


class GraphBuilder:
    _wrapped: pybindmmg.GraphBuilderWrapper

    def __init__(self, module_map_path: str):
        self._wrapped = pybindmmg.GraphBuilderWrapper(module_map_path)

    def nb_nodes(self) -> int:
        return self._wrapped.nb_nodes()

    def nb_edges(self) -> int:
        return self._wrapped.nb_edges()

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
        hitID_ptr = hit_id.numpy().astype(np.uint64).data
        moduleID_ptr = hit_module_id.numpy().astype(np.uint64).data

        x_ptr = hit_x.numpy().astype(np.float64).data
        y_ptr = hit_y.numpy().astype(np.float64).data
        z_ptr = hit_z.numpy().astype(np.float64).data

        self._wrapped.build(
            "" if event_id is None else event_id,
            hitID_ptr,
            moduleID_ptr,
            x_ptr,
            y_ptr,
            z_ptr,
            nb_hits,
        )

        nb_edges = self.nb_edges()

        src_malloc = torch.empty(nb_edges, dtype=torch.int)
        self._wrapped.ACORN_edge_source_cpu(src_malloc.data_ptr())

        dst_malloc = torch.empty(nb_edges, dtype=torch.int)
        self._wrapped.ACORN_edge_target_cpu(dst_malloc.data_ptr())

        edge_index = torch.cat(
            (
                src_malloc.reshape(1, -1),
                dst_malloc.reshape(1, -1),
            ),
            dim=0,
        ).to(torch.int64)

        return edge_index
