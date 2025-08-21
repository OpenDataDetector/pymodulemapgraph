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
        event = torch.load()

        # This should not raise an error
        tracks = connector.build_tracks_one_evt(
            event.hit_id, event.edge_index, event.edge_scores
        )
        # TODO test on tracks
