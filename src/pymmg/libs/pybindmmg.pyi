import typing

Uint64Ptr: typing.TypeAlias = memoryview[int]
Int32Ptr: typing.TypeAlias = memoryview[int]
IntPtr: typing.TypeAlias = memoryview[int]
DoublePtr: typing.TypeAlias = memoryview[int]
TorchIntPtr: typing.TypeAlias = int


class GraphBuilderWrapper:
    def __init__(
        self,
        module_map_path: str,
        device: int = 0,
        nb_events: int = 1,
        nb_blocks: int = 512,
    ) -> None: ...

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


class EdgeLayerConnectorWrapper:
    def __init__(
        self,
        device: int = 0,
        nb_blocks: int = 512,
        weights_cut: float = 0.01,
        min_hits: int = 4,
    ) -> None: ...

    def read_graph(self, files: list[str]) -> None: ...

    def build_graph(
        self,
        vertices: Int32Ptr,
        nb_vertices: int,
        edges_source: Int32Ptr,
        edges_target: Int32Ptr,
        edges_weight: DoublePtr,
        nb_edges: int,
    ) -> None: ...

    def build_tracks(self) -> None: ...

    def filter(self) -> None: ...

    def nb_tracks(self) -> int: ...

    def max_hits_per_track(self) -> int: ...

    def send_tracks_to_CPU(self) -> None: ...

    def nb_hits_per_track(self, n_hits: TorchIntPtr) -> None: ...

    def tracks(self, hits: TorchIntPtr) -> None: ...


def cuda_device_synchronize() -> None: ...


def cuda_get_last_error(print_error: bool = True) -> int: ...


def cuda_set_device(device: int = 0) -> None: ...
