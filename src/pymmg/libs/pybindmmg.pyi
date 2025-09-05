import typing

Uint64Ptr: typing.TypeAlias = memoryview[int]
IntPtr: typing.TypeAlias = memoryview[int]
DoublePtr: typing.TypeAlias = memoryview[int]
TorchIntPtr: typing.TypeAlias = int


class GraphBuilderWrapper:
    def __init__(self, module_map_path: str) -> None: ...

    def nb_nodes(self) -> int: ...

    def nb_edges(self) -> int: ...

    def build(
        self,
        event_id: str,
        hit_id_ptr: Uint64Ptr,
        module_id_ptr: Uint64Ptr,
        x_ptr: DoublePtr,
        y_ptr: DoublePtr,
        z_ptr: DoublePtr,
        size: int,
    ) -> None: ...

    def ACORN_edge_source_cpu(self, source_ptr: TorchIntPtr) -> None: ...

    def ACORN_edge_target_cpu(self, target_ptr: TorchIntPtr) -> None: ...
