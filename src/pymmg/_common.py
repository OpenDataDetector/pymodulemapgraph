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

    @property
    def edge_index(self) -> torch.Tensor: ...

    @property
    def edge_scores(self) -> torch.Tensor: ...

    @property
    def hit_module_id(self) -> torch.Tensor: ...

    @property
    def hit_x(self) -> torch.Tensor: ...
    @property
    def hit_y(self) -> torch.Tensor: ...
    @property
    def hit_z(self) -> torch.Tensor: ...


def load_event(event_path: str) -> Event:
    """
    Load an event from a file path.
    """
    event: Event = torch.load(event_path)
    return event


LOGGER = logging.getLogger("pymmg")
