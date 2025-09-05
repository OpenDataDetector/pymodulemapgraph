// Test to attempt to reproduct failures from pymmg tests

#include "PyMmgWrapper.cu"

int main(int argc, char** argv) {
  std::vector<char*> args{
      "GraphBuilder.exe",
      "--gpu-nb-blocks=512",
      "--gpu-nb-events=1",
      "--gpu-core=1",
      "--input-module-map=/sps/l2it/mpigou/ATLAS-P2-RUN4-03-00-00_Rel.24/"
      "samples/example/feature_store/"
      "ttbar_uncorr_pu200_v9_event000001150-graph.pyg",
      "--output-dir=OUTPUT_DIR_GEN",
      "--give-true-graph=False",
      "--save-graph-on-disk-graphml=False",
      "--save-graph-on-disk-npz=False",
      "--save-graph-on-disk-pyg=False",
      "--save-graph-on-disk-csv=False",
  };

  // Initialize the PyMmgWrapper
  std::cout << "Call gb_GraphBuilder(...)" << std::endl;
  void* gb = gb_GraphBuilder(args.size(), args.data());

  // Free the graph builder
  std::cout << "Call gb_Destructor(...)" << std::endl;
  gb_Destructor(gb);

  return 0;
}
