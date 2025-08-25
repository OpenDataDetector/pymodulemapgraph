import unittest
import torch

from pymmg import EdgeLayerConnector
from .common import get_data_path


class TestEdgeLayerConnector(unittest.TestCase):
    def test_build_tracks_one_evt(self):
        # Test building tracks for one event with dummy data
        connector = EdgeLayerConnector()

        event_path = get_data_path(
            "ATLAS-P2-RUN4-03-00-00_Rel.24/samples/example/gnn/event000001150.pyg"
        )
        if event_path is None:
            self.skipTest("Data path not found for event file")

        event = torch.load(event_path)

        # This should not raise an error
        _tracks = connector.build_tracks_one_evt(event)
        # TODO test on tracks
        del connector

    def test_build_tracks_multiple_times(self):
        self.test_build_tracks_one_evt()
        self.test_build_tracks_one_evt()
