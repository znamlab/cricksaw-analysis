import numpy as np
import pandas as pd
import pytest
import tifffile

from cricksaw_analysis.io import load_cellfinder_results


@pytest.fixture
def cellfinder_folder(tmp_path):
    """Synthetic cellfinder output folder"""
    reg = tmp_path / "registration"
    pts = tmp_path / "points"
    reg.mkdir()
    pts.mkdir()
    rng = np.random.default_rng(0)
    for name in ["downsampled_ch0", "downsampled_ch1", "downsampled_standard_ch0"]:
        tifffile.imwrite(
            reg / f"{name}.tiff",
            rng.integers(0, 100, (4, 5, 6), "uint16"),
            photometric="minisblack",
        )
    tifffile.imwrite(
        reg / "registered_atlas.tiff",
        np.arange(120, dtype="uint32").reshape(4, 5, 6),
        photometric="minisblack",
    )
    cells = pd.DataFrame(rng.random((7, 3)), columns=["x", "y", "z"])
    cells.to_hdf(pts / "downsampled.points", key="df")
    return tmp_path


def test_load_all(cellfinder_folder):
    pts, stacks, atlas = load_cellfinder_results(cellfinder_folder)
    assert pts.shape == (7, 3)
    # the "standard" stack is skipped
    assert sorted(stacks) == ["downsampled_ch0", "downsampled_ch1"]
    assert stacks["downsampled_ch0"].shape == (4, 5, 6)
    assert atlas.shape == (4, 5, 6)


def test_skip_stacks(cellfinder_folder):
    pts, stacks, atlas = load_cellfinder_results(cellfinder_folder, load_stacks=False)
    assert stacks == {}
    assert atlas is not None
    assert len(pts) == 7


def test_skip_atlas(cellfinder_folder):
    (cellfinder_folder / "registration" / "registered_atlas.tiff").unlink()
    pts, stacks, atlas = load_cellfinder_results(cellfinder_folder, load_atlas=False)
    assert atlas is None
    assert len(stacks) == 2


def test_missing_folders(tmp_path):
    with pytest.raises(IOError, match="not a directory"):
        load_cellfinder_results(tmp_path / "nope")
    with pytest.raises(IOError, match="Registration"):
        load_cellfinder_results(tmp_path)
    (tmp_path / "registration").mkdir()
    with pytest.raises(IOError, match="Points"):
        load_cellfinder_results(tmp_path)
