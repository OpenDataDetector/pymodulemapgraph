#include <utility>
#include <cstdio>
#include <time.h>
#include <iostream>
#include <string>

#include <boost/program_options.hpp>

#include <common_options>
#include <parameters>
#include <colors>

#include <CUDA_graph_creator>
#include <CUDA_nodes>
#include <CUDA_edges>
#include <CUDA_error_check>
#include <CUDA_graph>
#include <CUDA_edge_layer_connector>

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <typeinfo>

#include "pybind11/iostream.h"
#include "pybind11/numpy.h"
#include "pybind11/stl_bind.h"

class OptionsParser {
 public:
  explicit OptionsParser(bool with_options = false) : desc{}, helper(desc) {
    helper.add_hardware_options(desc);
    helper.add_sequencer_options(desc);
    helper.add_input_options(desc);
    helper.add_output_options(desc);
    helper.add_graph_options<data_type1>(desc);
    if (with_options) {
      helper.add_edge_layer_connector_options<data_type1>(desc);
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

[[nodiscard]] auto gb_build_variable_map(std::string module_map_path)
    -> boost::program_options::variables_map {
  std::string map_options = "--input-module-map=" + module_map_path;
  std::vector<char*> args{
      "GraphBuilder.exe",
      "--gpu-nb-blocks=512",
      "--gpu-nb-events=1",
      "--gpu-core=1",
      map_options.data(),
      "--output-dir=OUTPUT_DIR_GEN",
      "--give-true-graph=False",
      "--save-graph-on-disk-graphml=False",
      "--save-graph-on-disk-npz=False",
      "--save-graph-on-disk-pyg=False",
      "--save-graph-on-disk-csv=False",
  };

  std::cout << red << "------------------------" << reset;
  std::cout << red << "MMG: build Graphs on GPU" << reset;
  std::cout << red << "------------------------" << reset;

  return OptionsParser{}.parse(args.size(), args.data());
}

class GraphBuilder {
 public:
  GraphBuilder(std::string module_map_path)
      : _options(gb_build_variable_map(std::move(module_map_path))),
        _graph(_options, true),
        _nb_events(_graph.nb_events()),
        _cuda_nodes(),
        _cuda_edges(),
        _nodes(),
        _edges() {};

  ~GraphBuilder() = default;

  [[nodiscard]] auto nb_nodes() -> int { return _cuda_nodes.nb_nodes(); }

  [[nodiscard]] auto nb_edges() -> int { return _cuda_edges.nb_edges(); }

  void build(char* event_ID, pybind11::array_t<uint64_t> hitID,
    pybind11::array_t<uint64_t> moduleID,
    pybind11::array_t<data_type1> x,
    pybind11::array_t<data_type1> y,
    pybind11::array_t<data_type1> z,
    int size) {
    std::string eventID{event_ID};
    _cuda_nodes.kill();
    _cuda_edges.kill();
    _nb_events++;

    uint64_t* hitID_ptr = static_cast<uint64_t*>(hitID.request().ptr);

    std::cout << "From C++, hitID_ptr=" << hitID_ptr << std::endl;
    std::cout << "From C++, hitID_ptr[2]=" << hitID_ptr[2] << std::endl;

    _graph.build(_cuda_nodes, _cuda_edges, eventID,
      static_cast<uint64_t*>(hitID.request().ptr),
      static_cast<uint64_t*>(moduleID.request().ptr),
      static_cast<data_type1*>(x.request().ptr),
      static_cast<data_type1*>(y.request().ptr),
      static_cast<data_type1*>(z.request().ptr),
      size);
    _cuda_nodes.DeviceToHost(_nodes);
    _cuda_edges.DeviceToHost(_edges);
  }

  void ACORN_edge_source_cpu(pybind11::array_t<int> source) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(source.request().ptr, _cuda_edges.ACORN_source(), nb_edges * sizeof(int),
               cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void ACORN_edge_target_cpu(pybind11::array_t<int> target) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(target.request().ptr, _cuda_edges.ACORN_target(), nb_edges * sizeof(int),
               cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void edge_target_cpu(int* target) { target = _edges.edge_target().data(); }

  void dR_cpu(pybind11::array_t<data_type1> dR) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(dR.request().ptr, _cuda_edges.dR(), nb_edges * sizeof(data_type1),
               cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void dz_cpu(pybind11::array_t<data_type1> dz) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(dz.request().ptr, _cuda_edges.dz(), nb_edges * sizeof(data_type1),
               cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void deta_cpu(pybind11::array_t<data_type1> deta) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(deta.request().ptr, _cuda_edges.deta(), nb_edges * sizeof(data_type1),
               cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void dphi_cpu(pybind11::array_t<data_type1> dphi) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(dphi.request().ptr, _cuda_edges.dphi(), nb_edges * sizeof(data_type1),
               cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void phi_slope_cpu(pybind11::array_t<data_type1> phi_slope) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(phi_slope.request().ptr, _cuda_edges.phi_slope(),
               nb_edges * sizeof(data_type1), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void r_phi_slope_cpu(pybind11::array_t<data_type1> r_phi_slope) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(r_phi_slope.request().ptr, _cuda_edges.r_phi_slope(),
               nb_edges * sizeof(data_type1), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void save(std::string eventID) {
    assert(_nb_events);
    _graph.save(_cuda_nodes, _cuda_edges, eventID);
  }

 private:
  boost::program_options::variables_map _options;
  CUDA_graph_creator<data_type1, data_type2> _graph;
  int _nb_events;
  CUDA_nodes<data_type1> _cuda_nodes;
  CUDA_edges<data_type1> _cuda_edges;
  nodes<data_type1> _nodes;
  edges<data_type1> _edges;
};

[[nodiscard]] auto build_variable_map()
    -> boost::program_options::variables_map {
  std::vector<char*> args{
      "EdgeLayerConnector.cu.exe",
      "--gpu-nb-blocks=512",
      "--gpu-core=0",
      "--edge-layer-connector-min-hits=4",
      "--edge-layer-connector-weights-cut=0.01",
      "--input-dir=/tmp",
      "--input-filename-pattern=csv",
      "--output-dir=OUTPUT_DIR_GEN",
  };

  std::cout << red << "---------------------------" << reset;
  std::cout << red << "Edge Layer Connector on GPU" << reset;
  std::cout << red << "---------------------------" << reset;

  return OptionsParser{true}.parse(args.size(), args.data());
}

class EdgeLayerConnector {
 public:
  EdgeLayerConnector()
      : _options(build_variable_map()),
        _WT(),
        _G(),
        _blocks(_options["gpu-nb-blocks"].as<int>()),
        _nb_events(0),
        _weights_cut(
            _options["edge-layer-connector-weights-cut"].as<data_type1>()),
        _min_hits(_options["edge-layer-connector-min-hits"].as<int>()),
        _nb_hits(),
        _hits() {
    cudaDeviceReset();
    cudaSetDevice(_options["gpu-core"].as<int>());
  }

  ~EdgeLayerConnector() = default;

  void read_graph(std::vector<std::string> files) {
    //  std::cout << "event dir = " << events_dir << std::endl;
    std::string events_dir = files[0];
    std::cout << "event dir = " << events_dir << std::endl;
    std::string vertices_filename = files[1];
    std::cout << "vertices filename = " << vertices_filename << std::endl;
    std::string edges_filename = files[2];
    std::cout << "edges filename = " << edges_filename << std::endl;
    _G = std::make_unique<CUDA_graph<data_type1>>(events_dir, vertices_filename,
                                                  edges_filename);
  }

  void build_graph(pybind11::array_t<int> vertices, int nb_vertices,
                   pybind11::array_t<int> edges_source,
                   pybind11::array_t<int> edges_target,
                   pybind11::array_t<data_type1> edges_weight,
                   int nb_edges)
  {
    _G = std::make_unique<CUDA_graph<data_type1>>(
      static_cast<int*>(vertices.request().ptr),
      nb_vertices,
      static_cast<int*>(edges_source.request().ptr),
      static_cast<int*>(edges_target.request().ptr),
      static_cast<data_type1*>(edges_weight.request().ptr),
      nb_edges);
  }

  void build_tracks() {
    assert(this->_is_new_event());

    clock_t start = clock();

    std::cout << "build tracks with weights_cut=" << _weights_cut <<
    ", min_hits=" << _min_hits << ", nb_blocks=" << _blocks << std::endl;

    _WT = std::make_unique<CUDA_edge_layer_connector<data_type1>>(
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

    GPU_ERROR_CHECK(cudaGetLastError());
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
    cudaMemcpy(_nb_hits.data(), _WT->cuda_tracks()->nb_hits(),
               nb_tracks * sizeof(int), cudaMemcpyDeviceToHost);
  }

  void nb_hits_per_track(pybind11::array_t<int> n_hits) {
    int nb_tracks = _WT->cuda_tracks()->nb_tracks();
    cudaMemcpy(n_hits.request().ptr, _WT->cuda_tracks()->nb_hits(), nb_tracks * sizeof(int),
               cudaMemcpyDeviceToHost);
  }

  void tracks(pybind11::array_t<int> hits) {
    int tracks_size = _WT->cuda_tracks()->size();
    cudaMemcpy(hits.request().ptr, _WT->cuda_tracks()->hits(), tracks_size * sizeof(int),
               cudaMemcpyDeviceToHost);
  }

  // Add methods for edge layer connector options
 private:
  [[nodiscard]] auto _is_new_event() const -> bool { return not bool(_WT); }

  boost::program_options::variables_map _options;
  std::unique_ptr<CUDA_edge_layer_connector<data_type1>> _WT;
  std::unique_ptr<CUDA_graph<data_type1>> _G;
  int _blocks;
  int _nb_events;
  data_type1 _weights_cut;
  int _min_hits;
  std::vector<int> _nb_hits;
  std::vector<int> _hits;
};

PYBIND11_MODULE(pybindmmg, m) {
  pybind11::class_<GraphBuilder>(m, "GraphBuilderWrapper")
      .def(pybind11::init<std::string>())
      .def("nb_nodes", &GraphBuilder::nb_nodes)
      .def("nb_edges", &GraphBuilder::nb_edges)
      .def("build", &GraphBuilder::build, pybind11::arg("event_ID"),
           pybind11::arg("hit_id_ptr"), pybind11::arg("module_id_ptr"),
           pybind11::arg("x_ptr"), pybind11::arg("y_ptr"),
           pybind11::arg("z_ptr"), pybind11::arg("size"))
      .def("ACORN_edge_source_cpu", &GraphBuilder::ACORN_edge_source_cpu,
           pybind11::arg("source_ptr"))
      .def("ACORN_edge_target_cpu", &GraphBuilder::ACORN_edge_target_cpu,
           pybind11::arg("target_ptr"))
      .def("edge_target_cpu", &GraphBuilder::edge_target_cpu,
           pybind11::arg("target_ptr"))
      .def("dR_cpu", &GraphBuilder::dR_cpu, pybind11::arg("dR_ptr"))
      .def("dz_cpu", &GraphBuilder::dz_cpu, pybind11::arg("dz_ptr"))
      .def("deta_cpu", &GraphBuilder::deta_cpu, pybind11::arg("deta_ptr"))
      .def("dphi_cpu", &GraphBuilder::dphi_cpu, pybind11::arg("dphi_ptr"))
      .def("phi_slope_cpu", &GraphBuilder::phi_slope_cpu,
           pybind11::arg("phi_slope_ptr"))
      .def("r_phi_slope_cpu", &GraphBuilder::r_phi_slope_cpu,
           pybind11::arg("r_phi_slope_ptr"))
      .def("save", &GraphBuilder::save, pybind11::arg("event_id"));

  pybind11::class_<EdgeLayerConnector>(m, "EdgeLayerConnectorWrapper")
      .def(pybind11::init<>())
      .def("read_graph", &EdgeLayerConnector::read_graph,
           pybind11::arg("files"))
      .def("build_graph", &EdgeLayerConnector::build_graph,
           pybind11::arg("vertices"), pybind11::arg("nb_vertices"),
           pybind11::arg("edges_source"), pybind11::arg("edges_target"),
           pybind11::arg("edges_weight"), pybind11::arg("nb_edges"))
      .def("build_tracks", &EdgeLayerConnector::build_tracks)
      .def("filter", &EdgeLayerConnector::filter)
      .def("nb_tracks", &EdgeLayerConnector::nb_tracks)
      .def("max_hits_per_track", &EdgeLayerConnector::max_hits_per_track)
      .def("send_tracks_to_CPU", &EdgeLayerConnector::send_tracks_to_CPU)
      .def("nb_hits_per_track", &EdgeLayerConnector::nb_hits_per_track,
           pybind11::arg("n_hits"))
      .def("tracks", &EdgeLayerConnector::tracks, pybind11::arg("hits"));
}
