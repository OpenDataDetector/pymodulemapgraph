import os
import pathlib


def get_data_path(subpath: str) -> str | None:
    """
    Get the path to a pymmg tests input file.
    """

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
        path = pathlib.Path(base) / subpath
        if path.exists():
            return str(path)

    return None
