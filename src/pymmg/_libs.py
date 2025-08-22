from __future__ import annotations

import ctypes
import pathlib
import typing

from ._common import LOGGER

if typing.TYPE_CHECKING:
    from .typing import GraphBuilderLib, EdgeLayerConnectorLib

_CURRENT_PATH = pathlib.Path(__file__)
_CURRENT_DIR = _CURRENT_PATH.parent

elc_lib_path = _CURRENT_DIR / "libs" / "libManyEdgeLayerConnector.so"
LOGGER.info("Loading %s", elc_lib_path)

edge_layer_connector_lib: EdgeLayerConnectorLib = ctypes.CDLL(
    str(elc_lib_path),
    mode=ctypes.RTLD_GLOBAL,
)  # type: ignore[assignment]

gb_lib_path = _CURRENT_DIR / "libs" / "libManyGraphBuilder.so"
LOGGER.info("Loading %s", gb_lib_path)

graph_builder_lib: GraphBuilderLib = ctypes.CDLL(
    str(gb_lib_path),
    mode=ctypes.RTLD_GLOBAL,
)  # type: ignore[assignment]
