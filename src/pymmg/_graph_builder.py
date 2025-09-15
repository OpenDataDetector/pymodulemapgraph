from __future__ import annotations


import torch

from .libs import pybindmmg
from ._common import Event
from ._cuda_device import CudaDevice


class GraphBuilder:
    _wrapped: pybindmmg.GraphBuilderWrapper

    def __init__(
        self,
        module_map_path: str,
        device: int = 0,
        nb_events: int = 1,
        nb_blocks: int = 512,
    ) -> None:
        self._wrapped = pybindmmg.GraphBuilderWrapper(
            module_map_path, device, nb_events, nb_blocks
        )

    def __del__(self):
        del self._wrapped
        if CudaDevice.show_last_error(throw=False, print_error=False) != 0:
            print(
                "CUDA error after deleting GraphBuilder -- you may (probably) ignore this."
            )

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
        self._wrapped.build(
            "" if event_id is None else event_id,
            hit_id.numpy(),  # type: ignore[arg-type]
            hit_module_id.numpy(),  # type: ignore[arg-type]
            hit_x.numpy(),  # type: ignore[arg-type]
            hit_y.numpy(),  # type: ignore[arg-type]
            hit_z.numpy(),  # type: ignore[arg-type]
            nb_hits,
        )

        nb_edges = self.nb_edges()

        src_malloc = torch.empty(nb_edges, dtype=torch.int)
        self._wrapped.ACORN_edge_source_cpu(src_malloc.numpy())  # type: ignore[arg-type]

        dst_malloc = torch.empty(nb_edges, dtype=torch.int)
        self._wrapped.ACORN_edge_target_cpu(dst_malloc.numpy())  # type: ignore[arg-type]

        edge_index = torch.cat(
            (
                src_malloc.reshape(1, -1),
                dst_malloc.reshape(1, -1),
            ),
            dim=0,
        ).to(torch.int64)

        return edge_index
