import unittest
import torch

from pymmg import EdgeLayerConnector


class TestEdgeLayerConnector(unittest.TestCase):
    def test_edge_layer_connector(self):
        # Test initialization of EdgeLayerConnector
        connector = EdgeLayerConnector()
        self.assertIsInstance(connector, EdgeLayerConnector)

    def test_build_tracks_one_evt(self):
        # Test building tracks for one event with dummy data
        connector = EdgeLayerConnector()
        event = torch.load(
            "/eos/atlas/atlascerngroupdisk/perf-idtracking/GNN4ITk/PyModuleMapGraph_CI/ATLAS-P2-RUN4-03-00-00_Rel.24/samples/example/gnn/event000001150.pyg"
        )

        # This should not raise an error
        tracks = connector.build_tracks_one_evt(
            event.hit_id, event.edge_index, event.edge_scores
        )
        # TODO test on tracks
