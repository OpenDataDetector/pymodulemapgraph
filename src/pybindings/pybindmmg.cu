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
#include "pybind11/stl_bind.h"

class GbOptionsParser {
 public:
  GbOptionsParser() : desc{}, helper(desc) {
    helper.add_hardware_options(desc);
    helper.add_sequencer_options(desc);
    helper.add_input_options(desc);
    helper.add_output_options(desc);
    helper.add_graph_options<data_type1>(desc);
  };
  ~GbOptionsParser() = default;

  [[nodiscard]] auto parse(int argc, char** argv)
      -> boost::program_options::variables_map {
    return this->helper.parse(this->desc, argc, argv);
  }

 private:
  boost::program_options::options_description desc;
  common_options helper;
};

[[nodiscard]] auto build_gb_variable_map(std::string module_map_path)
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

  return GbOptionsParser{}.parse(args.size(), args.data());
}

class GraphBuilder {
 public:
  GraphBuilder(std::string module_map_path)
      : _options(build_gb_variable_map(std::move(module_map_path))),
        _graph(_options, true),
        _nb_events(_graph.nb_events()),
        _cuda_nodes(),
        _cuda_edges(),
        _nodes(),
        _edges() {};

  ~GraphBuilder() = default;

  [[nodiscard]] auto nb_nodes() -> int { return _cuda_nodes.nb_nodes(); }

  [[nodiscard]] auto nb_edges() -> int { return _cuda_edges.nb_edges(); }

  void build(char* event_ID, uint64_t* hitID, uint64_t* moduleID, data_type1* x,
             data_type1* y, data_type1* z, int size) {
    std::string eventID{event_ID};
    _cuda_nodes.kill();
    _cuda_edges.kill();
    _nb_events++;
    _graph.build(_cuda_nodes, _cuda_edges, eventID, hitID, moduleID, x, y, z,
                 size);
    _cuda_nodes.DeviceToHost(_nodes);
    _cuda_edges.DeviceToHost(_edges);
  }

  void ACORN_edge_source_cpu(int* source) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(source, _cuda_edges.ACORN_source(), nb_edges * sizeof(int),
               cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
  }

  void ACORN_edge_target_cpu(int* target) {
    assert(_nb_events);
    int nb_edges = _cuda_edges.nb_edges();
    cudaMemcpy(target, _cuda_edges.ACORN_target(), nb_edges * sizeof(int),
               cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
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

PYBIND11_MODULE(pybindmmg, m) {
  pybind11::class_<GraphBuilder>(m, "GraphBuilderWrapper")
      .def(pybind11::init<std::string>())
      .def("nb_nodes", &GraphBuilder::nb_nodes)
      .def("nb_edges", &GraphBuilder::nb_edges)
      .def("build", &GraphBuilder::build, pybind11::arg("event_ID"),
           pybind11::arg("hitID"), pybind11::arg("moduleID"),
           pybind11::arg("x"), pybind11::arg("y"), pybind11::arg("z"),
           pybind11::arg("size"));
}
