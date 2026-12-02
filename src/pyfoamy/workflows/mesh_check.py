"""Mesh checks with `checkMesh`."""

from pathlib import Path
from typing import Sequence, Set

from pyfoamy.runner import Runner

SURFACES = "postProcessing/checkMesh"


def written_sets(root, time_name) -> Set[str]:
    """Names of the sets `checkMesh` wrote as surfaces for a time."""
    directory = Path(root) / SURFACES / str(time_name)
    if not directory.is_dir():
        return set()
    return {path.stem for path in directory.iterdir()}


def check_mesh(
    runner: Runner, time_value=None, *, fatal_sets: Sequence[str] = (),
    single_region: bool = False, parallel: bool = False, suffix: str = "",
) -> bool:
    """Checks a mesh with every test of `checkMesh`.

    Runs `checkMesh -allTopology -allGeometry -writeSurfaces`, which
    writes the failing faces and cells of each test as surfaces to
    `postProcessing/checkMesh/<time>`; those of an earlier check of the
    time are removed first.

    Args:
        time_value: Time of the mesh; `constant` if `None`.
        fatal_sets: Names of `checkMesh` sets (`"zeroVolumeCells"`); the
            mesh is invalid if one is written.
        single_region: The mesh is invalid if it has several regions not
            connected by any face.
        parallel: Check the decomposed mesh.
        suffix: Of the `checkMesh` log; the removal's log is
            `log.rm.checkMesh.<suffix>`.

    Returns:
        `False` if the mesh is invalid; always `True` when recorded.
    """
    time_name = "constant" if time_value is None else str(time_value)
    runner.run(
        "rm", args=["-rvf", f"{SURFACES}/{time_name}"],
        suffix=".".join(filter(None, ("checkMesh", suffix))),
    )
    # -time :-1 selects no time directory, leaving constant only
    times = (
        ["-constant", "-time", ":-1"] if time_value is None
        else ["-time", time_name]
    )
    runner.run(
        "checkMesh",
        args=[*times, "-allTopology", "-allGeometry", "-writeSurfaces"],
        parallel=parallel, suffix=suffix,
    )

    if runner.mode == "record":
        return True
    if single_region and "*Number of regions" in runner.log_path(
        "checkMesh", suffix
    ).read_text():
        return False
    return not written_sets(runner.root, time_name) & set(fatal_sets)
