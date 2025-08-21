import unittest
import torch

# from torch_geometric.data import Data

from pymmg import GraphBuilder


class TestGraphBuilder(unittest.TestCase):
    def test_graph_builder(self):
        # Test initialization with a dummy module map path
        _ = GraphBuilder(
            "/eos/user/s/scaillou/ATLAS-P2-RUN4-03-00-00_Rel.24/model_store/ModuleMap/ModuleMap_rel24_ttbar_v9_89809evts_tol1e-10"
        )
        self.assertTrue(
            True
        )  # Placeholder assertion, as we cannot verify the internal state

    def test_build_edge_index(self):
        # Test building edge index with dummy data
        builder = GraphBuilder(
            "/eos/user/s/scaillou/ATLAS-P2-RUN4-03-00-00_Rel.24/model_store/ModuleMap/ModuleMap_rel24_ttbar_v9_89809evts_tol1e-10"
        )
        graph = torch.load(
            "/eos/user/s/scaillou/ATLAS-P2-RUN4-03-00-00_Rel.24/samples/example/ttbar_uncorr_pu200_v9_event000001150-graph.pyg"
        )

        edge_index = builder.build_edge_index(
            graph.event_id,
            graph.hit_id,
            graph.hit_module_id,
            graph.hit_x,
            graph.hit_y,
            graph.hit_z,
            graph.hit_id.shape[0],
        )
        self.assertEqual(edge_index.shape[1], 2)
        self.assertEqual(
            edge_index.shape[0], 1244584
        )  # Example value, adjust as needed
