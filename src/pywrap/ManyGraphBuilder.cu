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

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <time.h>

#include <CUDA_edges>
#include <CUDA_error_check>
#include <CUDA_graph_creator>
#include <CUDA_nodes>
#include <boost/program_options.hpp>
#include <colors>
#include <common_options>
#include <cstdio>
#include <iostream>
#include <parameters>
#include <string>
#include <utility>
// #include <torch/extension.h>

extern "C" {

struct GraphBuilderData {
  int _nb_events = 0;
  int _constructor_type = 0;
  CUDA_graph_creator<data_type1, data_type2>* _graph;
  CUDA_nodes<data_type1> _cuda_nodes;
  CUDA_edges<data_type1> _cuda_edges;
  nodes<data_type1> _nodes;
  edges<data_type1> _edges;
};

//----------------------------------------
void* GraphBuilder(int argc, char* argv[], int* status = nullptr)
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

  bool ACORN;
  data->_graph = new CUDA_graph_creator<data_type1, data_type2>(vm, ACORN);
  data->_nb_events = (*data->_graph).nb_events();
  std::cout << yellow << "nb events for wrapper = " << data->_nb_events
            << reset;

  if (status) *status = 0;

  return (void*)data;
}

//----------------
int Destructor(void* handle)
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
int nb_nodes(void* handle)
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
int nb_edges(void* handle)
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
void build(void* handle, char* event_ID, uint64_t* hitID, uint64_t* moduleID,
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
void build_all_events(void* handle)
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
data_type1* R(void* handle)
//--------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  return data->_cuda_nodes.cuda_R();
}

// copy R GPU->CPU and sent it to python wrapper (temporary function / directly
// copy the pointer to GPU card)
//------------------------------
void hitID_cpu(void* handle, uint64_t* hitID)
//------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  hitID = data->_nodes.hitID().data();
}

//------------------------
void R_cpu(void* handle, data_type1* R)
//------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  R = data->_nodes.R().data();
}

//------------------------
void z_cpu(void* handle, data_type1* z)
//------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  z = data->_nodes.z().data();
}

//----------------------------
void eta_cpu(void* handle, data_type1* eta)
//----------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  eta = data->_nodes.eta().data();
}

//----------------------------
void phi_cpu(void* handle, data_type1* phi)
//----------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  phi = data->_nodes.phi().data();
}

//--------------------------------
void edge_source_cpu(void* handle, int* source)
//--------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  source = data->_edges.edge_source().data();
}

//--------------------------------------
void ACORN_edge_source_cpu(void* handle, int* source)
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
void edge_target_cpu(void* handle, int* target)
//--------------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  target = data->_edges.edge_target().data();
}

//--------------------------------------
void ACORN_edge_target_cpu(void* handle, int* target)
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
void dR_cpu(void* handle, data_type1* dR)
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
void dz_cpu(void* handle, data_type1* dz)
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
void deta_cpu(void* handle, data_type1* deta)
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
void dphi_cpu(void* handle, data_type1* dphi)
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
void phi_slope_cpu(void* handle, data_type1* phi_slope)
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
void r_phi_slope_cpu(void* handle, data_type1* r_phi_slope)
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
void save(void* handle, std::string eventID)
//-----------------------------
{
  GraphBuilderData* data = (GraphBuilderData*)handle;
  assert(data->_nb_events);
  (*data->_graph).save(data->_cuda_nodes, data->_cuda_edges, eventID);
}
}
