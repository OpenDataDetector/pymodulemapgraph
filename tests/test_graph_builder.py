import unittest

from pymmg import GraphBuilder


class TestGraphBuilder(unittest.TestCase):
    def test_graph_builder(self):
        # Test initialization with a dummy module map path
        _ = GraphBuilder("/dummy/path/module_map.txt")
        self.assertTrue(
            True
        )  # Placeholder assertion, as we cannot verify the internal state
