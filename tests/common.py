import os
import pathlib

from pymmg import LOGGER


def get_data_path(subpath: str) -> str | None:
    """
    Get the path to a pymmg tests input file.
    """
    LOGGER.debug("Searching for data path: %s", subpath)

    known_bases = (
        v
        for v in (
            os.getenv("PYMMG_TESTS_DATAPATH", None),
            "/eos/atlas/atlascerngroupdisk/perf-idtracking/GNN4ITk/PyModuleMapGraph_CI",
            "/sps/l2it/ATLAS/data/",
        )
        if v is not None
    )

    for base in known_bases:
        LOGGER.debug("Checking base path: %s", base)
        path = pathlib.Path(base) / subpath
        if path.exists():
            LOGGER.debug("Found data path: %s", path)
            return str(path)

    LOGGER.warning("Data path not found for: %s", subpath)
    return None
