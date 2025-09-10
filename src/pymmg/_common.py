import ctypes
import logging
import typing as t

import torch

if t.TYPE_CHECKING:
    Uint64Ptr: t.TypeAlias = ctypes._Pointer[ctypes.c_uint64]  # pyright: ignore[reportPrivateUsage]
    IntPtr: t.TypeAlias = ctypes._Pointer[ctypes.c_int]  # pyright: ignore[reportPrivateUsage]
    FloatPtr: t.TypeAlias = ctypes._Pointer[ctypes.c_float]  # pyright: ignore[reportPrivateUsage]
    DoublePtr: t.TypeAlias = ctypes._Pointer[ctypes.c_double]  # pyright: ignore[reportPrivateUsage]
    VoidPtr: t.TypeAlias = ctypes.c_void_p
else:
    Uint64Ptr = ctypes.POINTER(ctypes.c_uint64)  # pyright: ignore[reportUnreachable]
    IntPtr = ctypes.POINTER(ctypes.c_int)
    FloatPtr = ctypes.POINTER(ctypes.c_float)
    DoublePtr = ctypes.POINTER(ctypes.c_double)
    VoidPtr = ctypes.c_void_p


@t.runtime_checkable
class Event(t.Protocol):

    @property
    def hit_id(self) -> torch.Tensor: ...
    @hit_id.setter
    def hit_id(self, value: torch.Tensor) -> None: ...

    @property
    def hit_module_id(self) -> torch.Tensor: ...
    @hit_module_id.setter
    def hit_module_id(self, value: torch.Tensor) -> None: ...

    @property
    def edge_index(self) -> torch.Tensor: ...
    @edge_index.setter
    def edge_index(self, value: torch.Tensor) -> None: ...

    @property
    def edge_scores(self) -> torch.Tensor: ...
    @edge_scores.setter
    def edge_scores(self, value: torch.Tensor) -> None: ...

    @property
    def hit_x(self) -> torch.Tensor: ...
    @hit_x.setter
    def hit_x(self, value: torch.Tensor) -> None: ...

    @property
    def hit_y(self) -> torch.Tensor: ...
    @hit_y.setter
    def hit_y(self, value: torch.Tensor) -> None: ...

    @property
    def hit_z(self) -> torch.Tensor: ...
    @hit_z.setter
    def hit_z(self, value: torch.Tensor) -> None: ...

def load_event(event_path: str, map_location = None) -> Event:
    """
    Load an event from a file path.
    """
    event: Event = torch.load(event_path, map_location=map_location)
    event.hit_id = event.hit_id.to(torch.uint64)
    event.hit_module_id = event.hit_module_id.to(torch.uint64)
    event.hit_x = event.hit_x.to(torch.float64)
    event.hit_y = event.hit_y.to(torch.float64)
    event.hit_z = event.hit_z.to(torch.float64)
    if hasattr(event, 'edge_index') and event.edge_index is not None:
        event.edge_index = event.edge_index.to(torch.int32)
    if hasattr(event, 'edge_scores') and event.edge_scores is not None:
        event.edge_scores = event.edge_scores.to(torch.float64)
    return event


LOGGER = logging.getLogger("pymmg")
