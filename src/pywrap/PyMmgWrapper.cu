/***********************************************************************
 * Module Map Graph library
 * Track reconstruction for HEP
 * copyright © 2024,2025 COLLARD Christophe
 * Laboratoire des 2 Infinis - Toulouse - France (L2IT)
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 **********************************************************************/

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

extern "C" {

// GraphBuilder Data Structure
struct GraphBuilderData {
  int _nb_events = 0;
  int _constructor_type = 0;
  CUDA_graph_creator<data_type1, data_type2>* _graph;
  CUDA_nodes<data_type1> _cuda_nodes;
  CUDA_edges<data_type1> _cuda_edges;
  nodes<data_type1> _nodes;
  edges<data_type1> _edges;
};

// EdgeLayerConnector Data Structure
struct EdgeLayerConnectorData {
  bool _graph = false;
  bool _new_event = true;
  int _blocks;
  int _nb_events = 0;
  CUDA_edge_layer_connector<data_type1>* _WT;
  CUDA_graph<data_type1>* _G;
  data_type1 _weights_cut;
  int _min_hits;
  std::vector<int> _nb_hits, _hits;
};

//========================================
// GraphBuilder Functions (gb_ prefix)
//========================================

//----------------------------------------
void* gb_GraphBuilder(int argc, char* argv[], int* status = nullptr)
//----------------------------------------
{
  GraphBuilderData* data = new GraphBuilderData();

  boost::program_options::options_description desc;
  common_options my_common_options(desc);
  my_common_options.add_hardware_options(desc);
  my_common_options.add_sequencer_options(desc);
  // Options::addGeometryOptions (desc);
  // Options::addMaterialOptions (desc);
  my_common_options.add_input_options(desc);
  //  Options::addGraphCreationOptions (desc);
  my_common_options.add_output_options(desc);
  my_common_options.add_graph_options<data_type1>(desc);

  boost::program_options::variables_map vm =
      my_common_options.parse(desc, argc, argv);
  if (vm.empty()) {
    std::cerr << red << "No valid options provided." << reset;
    if (status) *status = 1;
    delete data;
    return nullptr;
  }

  /////////////////
  // build graph //
  /////////////////

  std::cout << red << "------------------------" << reset;
  std::cout << red << "MMG: build Graphs on GPU" << reset;
  std::cout << red << "------------------------" << reset;

  bool ACORN = true;
  data->_graph = new CUDA_graph_creator<data_type1, data_type2>(vm, ACORN);
  data->_nb_events = (*data->_graph).nb_events();
  std::cout << yellow << "nb events for wrapper = " << data->_nb_events
            << reset;

  if (status) *status = 0;

  return (void*)data;
}

//----------------
int gb_Destructor(void* handle)
//----------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  if (not data) return 0;
  if (data->_graph) {
    delete data->_graph;
  }
  delete data;
  return 0;
}

//-------------
int gb_nb_nodes(void* handle)
//-------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  if (not data) {
    std::cout << red << "Invalid handle provided to nb_nodes." << reset;
    return 0;
  }
  return data->_cuda_nodes.nb_nodes();
}

//-------------
int gb_nb_edges(void* handle)
//-------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  if (not data) {
    std::cout << red << "Invalid handle provided to nb_edges." << reset;
    return 0;
  }
  return data->_cuda_edges.nb_edges();
}

//---------------------------------------------------------------------------------------------------------------------
void gb_build(void* handle, char* event_ID, uint64_t* hitID, uint64_t* moduleID,
              data_type1* x, data_type1* y, data_type1* z, int size)
//---------------------------------------------------------------------------------------------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  std::string eventID{event_ID};
  data->_cuda_nodes.kill();
  data->_cuda_edges.kill();
  data->_nb_events++;
  (*data->_graph)
      .build(data->_cuda_nodes, data->_cuda_edges, eventID, hitID, moduleID, x,
             y, z, size);
  data->_cuda_nodes.DeviceToHost(data->_nodes);
  data->_cuda_edges.DeviceToHost(data->_edges);
}

//----------------------
void gb_build_all_events(void* handle)
//----------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  for (int i = 0; i < (*data->_graph).nb_events(); i++) {
    std::cout << "build event # " << i << std::endl;
    data->_cuda_nodes.kill();
    data->_cuda_edges.kill();
    (*data->_graph).build(data->_cuda_nodes, data->_cuda_edges, i);
    data->_cuda_nodes.DeviceToHost(data->_nodes);
    data->_cuda_edges.DeviceToHost(data->_edges);
  }
}

//--------------
data_type1* gb_R(void* handle)
//--------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  return data->_cuda_nodes.cuda_R();
}

// copy R GPU->CPU and sent it to python wrapper (temporary function / directly
// copy the pointer to GPU card)
//------------------------------
void gb_hitID_cpu(void* handle, uint64_t* hitID)
//------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  hitID = data->_nodes.hitID().data();
}

//------------------------
void gb_R_cpu(void* handle, data_type1* R)
//------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  R = data->_nodes.R().data();
}

//------------------------
void gb_z_cpu(void* handle, data_type1* z)
//------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  z = data->_nodes.z().data();
}

//----------------------------
void gb_eta_cpu(void* handle, data_type1* eta)
//----------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  eta = data->_nodes.eta().data();
}

//----------------------------
void gb_phi_cpu(void* handle, data_type1* phi)
//----------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  phi = data->_nodes.phi().data();
}

//--------------------------------
void gb_edge_source_cpu(void* handle, int* source)
//--------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  source = data->_edges.edge_source().data();
}

//--------------------------------------
void gb_ACORN_edge_source_cpu(void* handle, int* source)
//--------------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  int nb_edges = data->_cuda_edges.nb_edges();
  cudaMemcpy(source, data->_cuda_edges.ACORN_source(), nb_edges * sizeof(int),
             cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
}

//--------------------------------
void gb_edge_target_cpu(void* handle, int* target)
//--------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  target = data->_edges.edge_target().data();
}

//--------------------------------------
void gb_ACORN_edge_target_cpu(void* handle, int* target)
//--------------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  int nb_edges = data->_cuda_edges.nb_edges();
  cudaMemcpy(target, data->_cuda_edges.ACORN_target(), nb_edges * sizeof(int),
             cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
}

//--------------------------
void gb_dR_cpu(void* handle, data_type1* dR)
//--------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  int nb_edges = data->_cuda_edges.nb_edges();
  cudaMemcpy(dR, data->_cuda_edges.dR(), nb_edges * sizeof(data_type1),
             cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
}

//--------------------------
void gb_dz_cpu(void* handle, data_type1* dz)
//--------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  int nb_edges = data->_cuda_edges.nb_edges();
  cudaMemcpy(dz, data->_cuda_edges.dz(), nb_edges * sizeof(data_type1),
             cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
}

//------------------------------
void gb_deta_cpu(void* handle, data_type1* deta)
//------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  int nb_edges = data->_cuda_edges.nb_edges();
  cudaMemcpy(deta, data->_cuda_edges.deta(), nb_edges * sizeof(data_type1),
             cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
}

//------------------------------
void gb_dphi_cpu(void* handle, data_type1* dphi)
//------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  int nb_edges = data->_cuda_edges.nb_edges();
  cudaMemcpy(dphi, data->_cuda_edges.dphi(), nb_edges * sizeof(data_type1),
             cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
}

//----------------------------------------
void gb_phi_slope_cpu(void* handle, data_type1* phi_slope)
//----------------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  int nb_edges = data->_cuda_edges.nb_edges();
  cudaMemcpy(phi_slope, data->_cuda_edges.phi_slope(),
             nb_edges * sizeof(data_type1), cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
}

//--------------------------------------------
void gb_r_phi_slope_cpu(void* handle, data_type1* r_phi_slope)
//--------------------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  int nb_edges = data->_cuda_edges.nb_edges();
  cudaMemcpy(r_phi_slope, data->_cuda_edges.r_phi_slope(),
             nb_edges * sizeof(data_type1), cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();
}

//-----------------------------
void gb_save(void* handle, std::string eventID)
//-----------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  (*data->_graph).save(data->_cuda_nodes, data->_cuda_edges, eventID);
}

//========================================
// EdgeLayerConnector Functions (elc_ prefix)
//========================================

//----------------------------------------------
void* elc_EdgeLayerConnector(int argc, char* argv[])
//----------------------------------------------
{
  EdgeLayerConnectorData* data = new EdgeLayerConnectorData();

  boost::program_options::options_description desc;
  common_options my_common_options(desc);
  my_common_options.add_hardware_options(desc);
  my_common_options.add_sequencer_options(desc);
  // Options::addGeometryOptions (desc);
  // Options::addMaterialOptions (desc);
  my_common_options.add_input_options(desc);
  //  Options::addGraphCreationOptions (desc);
  my_common_options.add_output_options(desc);
  my_common_options.add_graph_options<data_type1>(desc);
  my_common_options.add_edge_layer_connector_options<data_type1>(desc);

  boost::program_options::variables_map vm =
      my_common_options.parse(desc, argc, argv);
  // if (vm.empty()) return EXIT_FAILURE;

  /////////////////
  // build graph //
  /////////////////

  std::cout << red << "---------------------------" << reset;
  std::cout << red << "Edge Layer Connector on GPU" << reset;
  std::cout << red << "---------------------------" << reset;

  int device = vm["gpu-core"].as<int>();
  data->_weights_cut = vm["edge-layer-connector-weights-cut"].as<data_type1>();
  data->_min_hits = vm["edge-layer-connector-min-hits"].as<int>();
  data->_blocks = vm["gpu-nb-blocks"].as<int>();

  cudaDeviceReset();
  cudaSetDevice(device);

  return (void*)data;
}

//-----------------------------
void elc_read_graph(void* handle, char* files[])
//-----------------------------
{
  //  std::cout << "event dir = " << events_dir << std::endl;
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  std::string events_dir = files[0];
  std::cout << "event dir = " << events_dir << std::endl;
  std::string vertices_filename = files[1];
  std::cout << "vertices filename = " << vertices_filename << std::endl;
  std::string edges_filename = files[2];
  std::cout << "edges filename = " << edges_filename << std::endl;
  data->_G =
      new CUDA_graph<data_type1>(events_dir, vertices_filename, edges_filename);
  data->_graph = true;
}

//-----------------------------------------------------------------------------------------------------------------------------
void elc_build_graph(void* handle, int* vertices, int nb_vertices,
                     int* edges_source, int* edges_target,
                     data_type1* edges_weight, int nb_edges)
//-----------------------------------------------------------------------------------------------------------------------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  data->_G = new CUDA_graph<data_type1>(vertices, nb_vertices, edges_source,
                                        edges_target, edges_weight, nb_edges);
  data->_graph = true;
}

//------------------
void elc_build_tracks(void* handle)
//------------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  assert(data->_new_event);
  data->_new_event = false;

  clock_t start = clock();

  data->_WT = new CUDA_edge_layer_connector<data_type1>(
      data->_G, data->_weights_cut, data->_min_hits, data->_blocks);
  (*data->_WT).build_tracks();

  clock_t end = clock();
  std::cout << "walk through cpu time : "
            << (long double)(end - start) / CLOCKS_PER_SEC << std::endl;

  int time = (long double)(end - start) / CLOCKS_PER_SEC;
  int min = time / 60;
  int sec = time - 60 * min;
  std::cout << green << "walk through cpu time : " << min << "'" << sec << "\""
            << reset;

  size_t f, t;
  cudaMemGetInfo(&f, &t);
  std::cout << "CUDA infos: free memory " << f / pow(1024, 3) << " Go / "
            << t / pow(1024, 3) << "Go" << std::endl;

  GPU_ERROR_CHECK(cudaGetLastError());
}

//------------
void elc_filter(void* handle)
//------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  data->_WT->filter();
}

//----------------
void elc_Destructor(void* handle)
//----------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  if (data->_graph) delete data->_G;
  if (!data->_new_event) delete data->_WT;
  delete data;
}

//--------------
int elc_nb_tracks(void* handle)
//--------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  return data->_WT->cuda_tracks()->nb_tracks();
}

//-----------------------
int elc_max_hits_per_track(void* handle)
//-----------------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  return data->_WT->cuda_tracks()->max_hits_per_track();
}

//------------------------
void elc_send_tracks_to_CPU(void* handle)
//------------------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  int nb_tracks = data->_WT->cuda_tracks()->nb_tracks();
  int max_hits_per_track = data->_WT->cuda_tracks()->max_hits_per_track();
  int tracks_size = data->_WT->cuda_tracks()->size();

  data->_nb_hits.reserve(nb_tracks);
  data->_hits.reserve(tracks_size);
  cudaMemcpy(data->_nb_hits.data(), data->_WT->cuda_tracks()->nb_hits(),
             nb_tracks * sizeof(int), cudaMemcpyDeviceToHost);
}

//----------------------------------
void elc_nb_hits_per_track(void* handle, int* n_hits)
//----------------------------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  int nb_tracks = data->_WT->cuda_tracks()->nb_tracks();
  cudaMemcpy(n_hits, data->_WT->cuda_tracks()->nb_hits(),
             nb_tracks * sizeof(int), cudaMemcpyDeviceToHost);
}

//---------------------
void elc_tracks(void* handle, int* hits)
//---------------------
{
  EdgeLayerConnectorData* data = (EdgeLayerConnectorData*)handle;
  int tracks_size = data->_WT->cuda_tracks()->size();
  cudaMemcpy(hits, data->_WT->cuda_tracks()->hits(), tracks_size * sizeof(int),
             cudaMemcpyDeviceToHost);
}
}
