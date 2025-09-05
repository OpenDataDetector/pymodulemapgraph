import typing

Uint64Ptr: typing.TypeAlias = memoryview[int]
Int32Ptr: typing.TypeAlias = memoryview[int]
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


#   pybind11::class_<EdgeLayerConnector>(m, "EdgeLayerConnectorWrapper")
#       .def(pybind11::init<>())
#       .def("read_graph", &EdgeLayerConnector::read_graph, pybind11::arg("files"))
#       .def("build_graph", &EdgeLayerConnector::build_graph,
#            pybind11::arg("vertices"), pybind11::arg("nb_vertices"),
#            pybind11::arg("edges_source"), pybind11::arg("edges_target"),
#            pybind11::arg("edges_weight"), pybind11::arg("nb_edges"))
#       .def("build_tracks", &EdgeLayerConnector::build_tracks)
#       .def("filter", &EdgeLayerConnector::filter)
#       .def("nb_tracks", &EdgeLayerConnector::nb_tracks)
#       .def("max_hits_per_track", &EdgeLayerConnector::max_hits_per_track)
#       .def("send_tracks_to_CPU", &EdgeLayerConnector::send_tracks_to_CPU)
#       .def("nb_hits_per_track", &EdgeLayerConnector::nb_hits_per_track,
#            pybind11::arg("n_hits"))
#       .def("tracks", &EdgeLayerConnector::tracks, pybind11::arg("hits"));
# }


class EdgeLayerConnectorWrapper:
    def __init__(self) -> None: ...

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
