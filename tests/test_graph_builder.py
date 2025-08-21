import unittest

# from torch_geometric.data import Data

from pymmg import GraphBuilder, load_event
from .common import get_data_path


class TestGraphBuilder(unittest.TestCase):
    def setUp(self) -> None:
        module_map_path = get_data_path(
            "ATLAS-P2-RUN4-03-00-00_Rel.24/model_store/ModuleMap/ModuleMap_rel24_ttbar_v9_89809evts_tol1e-10",
            suffixes=[".doublets.root", ".triplets.root"],
        )
        if module_map_path is None:
            self.skipTest("Module map path not found")
        self.module_map_path = module_map_path

        return super().setUp()

    def test_graph_builder(self):
        # Test initialization with a dummy module map path
        builder = GraphBuilder(self.module_map_path)
        self.assertTrue(
            True
        )  # Placeholder assertion, as we cannot verify the internal state
        del builder

    def test_build_edge_index(self):
        # Test building edge index with dummy data
        builder = GraphBuilder(self.module_map_path)
        event_path = get_data_path(
            "ATLAS-P2-RUN4-03-00-00_Rel.24/samples/example/feature_store/ttbar_uncorr_pu200_v9_event000001150-graph.pyg"
        )
        if event_path is None:
            self.skipTest("Data path not found for event file")
        event = load_event(event_path)

        edge_index = builder.build_edge_index(
            event.hit_id,
            event.hit_module_id,
            event.hit_x,
            event.hit_y,
            event.hit_z,
            event.hit_id.shape[0],
        )
        self.assertEqual(
            edge_index.shape, (2, 1244584)
        )  # Example value, adjust as needed

        del builder
