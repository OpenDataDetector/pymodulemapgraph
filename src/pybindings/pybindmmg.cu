#include <utility>
#include <cstdio>
#include <time.h>
#include <iostream>
#include <string>

#include <boost/program_options.hpp>

#include <MMG/common_options>
#include <MMG/parameters>
#include <MMG/colors>

#include <MMG/CUDA_graph_creator>
#include <MMG/CUDA_nodes>
#include <MMG/CUDA_edges>
#include <MMG/CUDA_error_check>
#include <MMG/CUDA_graph>
#include <MMG/CUDA_edge_layer_connector>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <typeinfo>

#include "pybind11/iostream.h"
#include "pybind11/numpy.h"
#include "pybind11/stl_bind.h"

void cuda_check_error(
    cudaError_t error, bool should_throw = true,
    std::source_location loc = std::source_location::current()) {
  if (error != cudaSuccess) {
    std::string error_message =
        "CUDA error at " + std::string(loc.file_name()) + ":" +
        std::to_string(loc.line()) + " - " + cudaGetErrorString(error);
    if (should_throw) {
      throw std::runtime_error(error_message);
    } else {
      std::cerr << error_message << std::endl;
    }
  }
}

void cuda_check_last_error(
    bool should_throw = true,
    std::source_location loc = std::source_location::current()) {
  cuda_check_error(cudaGetLastError(), should_throw, loc);
}

class OptionsParser {
 public:
  explicit OptionsParser(bool with_options = false) : desc{}, helper(desc) {
    helper.add_hardware_options(desc);
    helper.add_sequencer_options(desc);
    helper.add_input_options(desc);
    helper.add_output_options(desc);
    helper.add_graph_options<double>(desc);
    if (with_options) {
      helper.add_edge_layer_connector_options<double>(desc);
    }
  };
  ~OptionsParser() = default;

  [[nodiscard]] auto parse(int argc, char** argv)
      -> boost::program_options::variables_map {
    return this->helper.parse(this->desc, argc, argv);
  }

 private:
  boost::program_options::options_description desc;
  common_options helper;
};

[[nodiscard]] auto build_variable_map_from_args(
    const std::vector<std::string>& args)
    -> boost::program_options::variables_map {
  std::vector<char*> cstrings;
  cstrings.reserve(args.size());
  for (auto& str : args) {
    cstrings.push_back(const_cast<char*>(str.c_str()));
  }
  return OptionsParser{}.parse(cstrings.size(), cstrings.data());
}

[[nodiscard]] auto gb_build_variable_map(std::string module_map_path,
                                         int device, int nb_events,
                                         int nb_blocks)
    -> boost::program_options::variables_map {
  const std::vector<std::string> args{
      "GraphBuilder.exe",
      "--gpu-nb-blocks=" + std::to_string(nb_blocks),
      "--gpu-nb-events=" + std::to_string(nb_events),
      "--gpu-core=" + std::to_string(device),
      "--input-module-map=" + module_map_path,
      "--output-dir=OUTPUT_DIR_GEN",
      "--give-true-graph=False",
      "--save-graph-on-disk-graphml=False",
      "--save-graph-on-disk-npz=False",
      "--save-graph-on-disk-pyg=False",
      "--save-graph-on-disk-csv=False",
  };

  cuda_check_error(cudaGetLastError());

  return build_variable_map_from_args(args);
}

class GraphCreatorWrapper : public CUDA_graph_creator<double, double> {
 public:
  explicit GraphCreatorWrapper(std::string module_map_path, int device = 0,
                               int nb_events = 1, int nb_blocks = 512)
      : CUDA_graph_creator<double, double>(
            gb_build_variable_map(std::move(module_map_path), device, nb_events,
                                  nb_blocks),
            true) {
    cuda_check_last_error();
  }

  ~GraphCreatorWrapper() = default;
};

class GraphBuilderWrapper {
 public:
  explicit GraphBuilderWrapper(std::string module_map_path, int device = 0,
                               int nb_events = 1, int nb_blocks = 512)
      : _graph(std::move(module_map_path), device, nb_events, nb_blocks),
        _nb_events(_graph.nb_events()),
        _cuda_nodes(),
        _cuda_edges(),
        _nodes(),
        _edges(),
        _device(device) {
    std::cout << red << "------------------------" << reset;
    std::cout << red << "MMG: build Graphs on GPU" << reset;
    std::cout << red << "------------------------" << reset;
    std::cout << red << "  - device: " << device << reset;
    std::cout << red << "  - blocks: " << nb_blocks << reset;
    std::cout << red << "  - nb_events: " << nb_events << reset;
    std::cout << red << "------------------------" << reset;
    cuda_check_last_error();
  }

  ~GraphBuilderWrapper() = default;
#ifdef MMG_ENABLE_TRIPLET_BENCHMARK
  float last_triplet_kernel_ms() const { return _graph.last_triplet_kernel_ms(); }
  float last_triplet_stage_ms() const { return _graph.last_triplet_stage_ms(); }
#endif

  // Remove copy constructors
  GraphBuilderWrapper(const GraphBuilderWrapper&) = delete;
  GraphBuilderWrapper& operator=(const GraphBuilderWrapper&) = delete;

  // Allow move constructors with proper state transfer
  GraphBuilderWrapper(GraphBuilderWrapper&& other) noexcept
      : _graph(std::move(other._graph)),
        _nb_events(other._nb_events),
        _cuda_nodes(std::move(other._cuda_nodes)),
        _cuda_edges(std::move(other._cuda_edges)),
        _nodes(std::move(other._nodes)),
        _edges(std::move(other._edges)),
        _device(other._device) {}

  GraphBuilderWrapper& operator=(GraphBuilderWrapper&& other) noexcept {
    if (this != &other) {
      _graph = std::move(other._graph);
      _nb_events = other._nb_events;
      _cuda_nodes = std::move(other._cuda_nodes);
      _cuda_edges = std::move(other._cuda_edges);
      _nodes = std::move(other._nodes);
      _edges = std::move(other._edges);
      _device = other._device;
    }
    return *this;
  }

  [[nodiscard]] auto nb_nodes() -> int { return _cuda_nodes.nb_nodes(); }

  [[nodiscard]] auto nb_edges() -> int { return _cuda_edges.nb_edges(); }

  void build(char* event_ID, pybind11::array_t<uint64_t> hitID,
             pybind11::array_t<uint64_t> moduleID, pybind11::array_t<double> x,
             pybind11::array_t<double> y, pybind11::array_t<double> z,
             int size) {
    // Add explicit memory cleanup to avoid fragmentation issues
    cudaDeviceSynchronize();
    cuda_check_last_error();

    std::string eventID{event_ID};
    _cuda_nodes.kill();
    _cuda_edges.kill();

    // Force garbage collection on GPU memory
    cudaDeviceSynchronize();
    cuda_check_last_error();

    _nb_events++;

    _graph.build(_cuda_nodes, _cuda_edges, eventID,
                 static_cast<uint64_t*>(hitID.request().ptr),
                 static_cast<uint64_t*>(moduleID.request().ptr),
                 static_cast<double*>(x.request().ptr),
                 static_cast<double*>(y.request().ptr),
                 static_cast<double*>(z.request().ptr), size);

    // Add explicit synchronization
    cuda_check_error(cudaDeviceSynchronize());

    _cuda_nodes.DeviceToHost(_nodes);
    _cuda_edges.DeviceToHost(_edges);
    cuda_check_last_error();
  }

  void ACORN_edge_source_cpu(pybind11::array_t<int> source) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cuda_check_error(
        cudaMemcpy(source.request().ptr, _cuda_edges.ACORN_source(),
                   nb_edges * sizeof(int), cudaMemcpyDeviceToHost));
    cuda_check_error(cudaDeviceSynchronize());
    cuda_check_last_error();
  }

  void ACORN_edge_target_cpu(pybind11::array_t<int> target) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cuda_check_error(
        cudaMemcpy(target.request().ptr, _cuda_edges.ACORN_target(),
                   nb_edges * sizeof(int), cudaMemcpyDeviceToHost));
    cuda_check_error(cudaDeviceSynchronize());
    cuda_check_last_error();
  }

  void edge_target_cpu(int* target) { target = _edges.edge_target().data(); }

  void dR_cpu(pybind11::array_t<double> dR) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cuda_check_error(cudaMemcpy(dR.request().ptr, _cuda_edges.dR(),
                                nb_edges * sizeof(double),
                                cudaMemcpyDeviceToHost));
    cuda_check_error(cudaDeviceSynchronize());
    cuda_check_last_error();
  }

  void dz_cpu(pybind11::array_t<double> dz) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cuda_check_error(cudaMemcpy(dz.request().ptr, _cuda_edges.dz(),
                                nb_edges * sizeof(double),
                                cudaMemcpyDeviceToHost));
    cuda_check_error(cudaDeviceSynchronize());
    cuda_check_last_error();
  }

  void deta_cpu(pybind11::array_t<double> deta) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cuda_check_error(cudaMemcpy(deta.request().ptr, _cuda_edges.deta(),
                                nb_edges * sizeof(double),
                                cudaMemcpyDeviceToHost));
    cuda_check_error(cudaDeviceSynchronize());
    cuda_check_last_error();
  }

  void dphi_cpu(pybind11::array_t<double> dphi) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cuda_check_error(cudaMemcpy(dphi.request().ptr, _cuda_edges.dphi(),
                                nb_edges * sizeof(double),
                                cudaMemcpyDeviceToHost));
    cuda_check_error(cudaDeviceSynchronize());
    cuda_check_last_error();
  }

  void phi_slope_cpu(pybind11::array_t<double> phi_slope) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cuda_check_error(
        cudaMemcpy(phi_slope.request().ptr, _cuda_edges.phi_slope(),
                   nb_edges * sizeof(double), cudaMemcpyDeviceToHost));
    cuda_check_error(cudaDeviceSynchronize());
    cuda_check_last_error();
  }

  void r_phi_slope_cpu(pybind11::array_t<double> r_phi_slope) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cuda_check_error(
        cudaMemcpy(r_phi_slope.request().ptr, _cuda_edges.r_phi_slope(),
                   nb_edges * sizeof(double), cudaMemcpyDeviceToHost));
    cuda_check_error(cudaDeviceSynchronize());
    cuda_check_last_error();
  }

  void save(std::string eventID) {
    assert(_nb_events);
    _graph.save(_cuda_nodes, _cuda_edges, eventID);
    cuda_check_last_error();
  }

 private:
  GraphCreatorWrapper _graph;
  int _nb_events;
  CUDA_nodes<double> _cuda_nodes;
  CUDA_edges<double> _cuda_edges;
  nodes<double> _nodes;
  edges<double> _edges;
  int _device;
};

[[nodiscard]] auto build_variable_map(std::vector<char*>& args)
    -> boost::program_options::variables_map {
  return OptionsParser{true}.parse(args.size(), args.data());
}

class EdgeLayerConnectorWrapper {
 public:
  explicit EdgeLayerConnectorWrapper(int device = 0, int nb_blocks = 512,
                                     double weights_cut = 0.01,
                                     int min_hits = 4)
      : _WT(),
        _G(),
        _blocks(nb_blocks),
        _nb_events(0),
        _weights_cut(weights_cut),
        _min_hits(min_hits),
        _nb_hits(),
        _hits(),
        _device(device) {
    std::cout << red << "---------------------------" << reset;
    std::cout << red << "Edge Layer Connector on GPU" << reset;
    std::cout << red << "---------------------------" << reset;
    std::cout << red << "  - blocks: " << _blocks << reset;
    std::cout << red << "  - weights_cut: " << _weights_cut << reset;
    std::cout << red << "  - min_hits: " << _min_hits << reset;
    std::cout << red << "---------------------------" << reset;
    cuda_check_last_error();
  }

  ~EdgeLayerConnectorWrapper() = default;

  static auto from_args(std::vector<std::string> args)
      -> EdgeLayerConnectorWrapper {
    std::vector<char*> cstrings;
    cstrings.reserve(args.size());
    for (auto& str : args) {
      cstrings.push_back(const_cast<char*>(str.c_str()));
    }
    auto vm = build_variable_map(cstrings);
    int device = vm["gpu-core"].as<int>();
    int nb_blocks = vm["gpu-nb-blocks"].as<int>();
    double weights_cut = vm["edge-layer-connector-weights-cut"].as<double>();
    int min_hits = vm["edge-layer-connector-min-hits"].as<int>();
    return EdgeLayerConnectorWrapper(device, nb_blocks, weights_cut, min_hits);
  }

  void read_graph(std::vector<std::string> files) {
    //  std::cout << "event dir = " << events_dir << std::endl;
    std::string events_dir = files[0];
    std::cout << "event dir = " << events_dir << std::endl;
    std::string vertices_filename = files[1];
    std::cout << "vertices filename = " << vertices_filename << std::endl;
    std::string edges_filename = files[2];
    std::cout << "edges filename = " << edges_filename << std::endl;

    _G = std::make_unique<CUDA_graph<double>>(events_dir, vertices_filename,
                                              edges_filename);
  }

  void build_graph(pybind11::array_t<int> vertices, int nb_vertices,
                   pybind11::array_t<int> edges_source,
                   pybind11::array_t<int> edges_target,
                   pybind11::array_t<double> edges_weight, int nb_edges) {
    _G = std::make_unique<CUDA_graph<double>>(
        static_cast<int*>(vertices.request().ptr), nb_vertices,
        static_cast<int*>(edges_source.request().ptr),
        static_cast<int*>(edges_target.request().ptr),
        static_cast<double*>(edges_weight.request().ptr), nb_edges);
  }

  void build_tracks() {
    assert(this->_is_new_event());

    clock_t start = clock();

    std::cout << "build tracks with weights_cut=" << _weights_cut
              << ", min_hits=" << _min_hits << ", nb_blocks=" << _blocks
              << std::endl;

    _WT = std::make_unique<CUDA_edge_layer_connector<double>>(
        _G.get(), _weights_cut, _min_hits, _blocks);
    _WT->build_tracks();

    clock_t end = clock();
    std::cout << "walk through cpu time : "
              << (long double)(end - start) / CLOCKS_PER_SEC << std::endl;

    int time = (long double)(end - start) / CLOCKS_PER_SEC;
    int min = time / 60;
    int sec = time - 60 * min;
    std::cout << green << "walk through cpu time : " << min << "'" << sec
              << "\"" << reset;

    size_t f, t;
    cudaMemGetInfo(&f, &t);
    std::cout << "CUDA infos: free memory " << f / pow(1024, 3) << " Go / "
              << t / pow(1024, 3) << "Go" << std::endl;

    cuda_check_last_error();
  }

  void filter() { _WT->filter(); }

  int nb_tracks()

  {
    return _WT->cuda_tracks()->nb_tracks();
  }

  int max_hits_per_track()

  {
    return _WT->cuda_tracks()->max_hits_per_track();
  }

  void send_tracks_to_CPU()

  {
    int nb_tracks = _WT->cuda_tracks()->nb_tracks();
    int max_hits_per_track = _WT->cuda_tracks()->max_hits_per_track();
    int tracks_size = _WT->cuda_tracks()->size();

    _nb_hits.reserve(nb_tracks);
    _hits.reserve(tracks_size);
    cuda_check_error(cudaMemcpy(_nb_hits.data(), _WT->cuda_tracks()->nb_hits(),
                                nb_tracks * sizeof(int),
                                cudaMemcpyDeviceToHost));
    cuda_check_last_error();
  }

  void nb_hits_per_track(pybind11::array_t<int> n_hits) {
    int nb_tracks = _WT->cuda_tracks()->nb_tracks();
    cuda_check_error(
        cudaMemcpy(n_hits.request().ptr, _WT->cuda_tracks()->nb_hits(),
                   nb_tracks * sizeof(int), cudaMemcpyDeviceToHost));
    cuda_check_last_error();
  }

  void tracks(pybind11::array_t<int> hits) {
    int tracks_size = _WT->cuda_tracks()->size();
    cuda_check_error(cudaMemcpy(hits.request().ptr, _WT->cuda_tracks()->hits(),
                                tracks_size * sizeof(int),
                                cudaMemcpyDeviceToHost));
    cuda_check_last_error();
  }

  // Add methods for edge layer connector options
 private:
  [[nodiscard]] auto _is_new_event() const -> bool { return not bool(_WT); }

  std::unique_ptr<CUDA_edge_layer_connector<double>> _WT;
  std::unique_ptr<CUDA_graph<double>> _G;
  int _blocks;
  int _nb_events;
  double _weights_cut;
  int _min_hits;
  std::vector<int> _nb_hits;
  std::vector<int> _hits;
  int _device;
};

void cuda_device_synchronize() { cuda_check_error(cudaDeviceSynchronize()); }

int cuda_get_last_error(bool print_error = true) {
  cudaError_t error = cudaGetLastError();
  if (error != cudaSuccess && print_error) {
    std::cerr << "CUDA error: " << cudaGetErrorString(error) << std::endl;
  }
  return (int)error;
}

void cuda_set_device(int device = 0) {
  cuda_check_error(cudaSetDevice(device));
}

PYBIND11_MODULE(pybindmmg, m) {
#ifdef MMG_TRIPLET_PHYSICS_INFERENCE
  m.attr("supported_triplet_cuts") = pybind11::make_tuple(
      "circle_d0", "curvature", "delta_curvature", "z_residual");
#else
  m.attr("supported_triplet_cuts") = pybind11::tuple();
#endif
  pybind11::class_<GraphBuilderWrapper>(m, "GraphBuilderWrapper")
      .def(pybind11::init<std::string, int, int, int>(),
           pybind11::arg("module_map_path"), pybind11::arg("device") = 0,
           pybind11::arg("nb_events") = 1, pybind11::arg("nb_blocks") = 512)
#ifdef MMG_ENABLE_TRIPLET_BENCHMARK
      .def("last_triplet_kernel_ms", &GraphBuilderWrapper::last_triplet_kernel_ms)
      .def("last_triplet_stage_ms", &GraphBuilderWrapper::last_triplet_stage_ms)
#endif
      .def("nb_nodes", &GraphBuilderWrapper::nb_nodes)
      .def("nb_edges", &GraphBuilderWrapper::nb_edges)
      .def("build", &GraphBuilderWrapper::build, pybind11::arg("event_ID"),
           pybind11::arg("hit_id_ptr"), pybind11::arg("module_id_ptr"),
           pybind11::arg("x_ptr"), pybind11::arg("y_ptr"),
           pybind11::arg("z_ptr"), pybind11::arg("size"))
      .def("ACORN_edge_source_cpu", &GraphBuilderWrapper::ACORN_edge_source_cpu,
           pybind11::arg("source_ptr"))
      .def("ACORN_edge_target_cpu", &GraphBuilderWrapper::ACORN_edge_target_cpu,
           pybind11::arg("target_ptr"))
      .def("edge_target_cpu", &GraphBuilderWrapper::edge_target_cpu,
           pybind11::arg("target_ptr"))
      .def("dR_cpu", &GraphBuilderWrapper::dR_cpu, pybind11::arg("dR_ptr"))
      .def("dz_cpu", &GraphBuilderWrapper::dz_cpu, pybind11::arg("dz_ptr"))
      .def("deta_cpu", &GraphBuilderWrapper::deta_cpu,
           pybind11::arg("deta_ptr"))
      .def("dphi_cpu", &GraphBuilderWrapper::dphi_cpu,
           pybind11::arg("dphi_ptr"))
      .def("phi_slope_cpu", &GraphBuilderWrapper::phi_slope_cpu,
           pybind11::arg("phi_slope_ptr"))
      .def("r_phi_slope_cpu", &GraphBuilderWrapper::r_phi_slope_cpu,
           pybind11::arg("r_phi_slope_ptr"))
      .def("save", &GraphBuilderWrapper::save, pybind11::arg("event_id"));

  pybind11::class_<EdgeLayerConnectorWrapper>(m, "EdgeLayerConnectorWrapper")
      .def(pybind11::init<int, int, double, int>(), pybind11::arg("device") = 0,
           pybind11::arg("nb_blocks") = 512,
           pybind11::arg("weights_cut") = 0.01, pybind11::arg("min_hits") = 4)
      .def_static("from_args", &EdgeLayerConnectorWrapper::from_args,
                  pybind11::arg("args"))
      .def("read_graph", &EdgeLayerConnectorWrapper::read_graph,
           pybind11::arg("files"))
      .def("build_graph", &EdgeLayerConnectorWrapper::build_graph,
           pybind11::arg("vertices"), pybind11::arg("nb_vertices"),
           pybind11::arg("edges_source"), pybind11::arg("edges_target"),
           pybind11::arg("edges_weight"), pybind11::arg("nb_edges"))
      .def("build_tracks", &EdgeLayerConnectorWrapper::build_tracks)
      .def("filter", &EdgeLayerConnectorWrapper::filter)
      .def("nb_tracks", &EdgeLayerConnectorWrapper::nb_tracks)
      .def("max_hits_per_track", &EdgeLayerConnectorWrapper::max_hits_per_track)
      .def("send_tracks_to_CPU", &EdgeLayerConnectorWrapper::send_tracks_to_CPU)
      .def("nb_hits_per_track", &EdgeLayerConnectorWrapper::nb_hits_per_track,
           pybind11::arg("n_hits"))
      .def("tracks", &EdgeLayerConnectorWrapper::tracks, pybind11::arg("hits"));
  m.def("cuda_device_synchronize", &cuda_device_synchronize);
  m.def("cuda_get_last_error", &cuda_get_last_error,
        pybind11::arg("print_error") = true);
  m.def("cuda_set_device", &cuda_set_device, pybind11::arg("device") = 0);
}
