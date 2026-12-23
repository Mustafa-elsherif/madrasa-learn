from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def db():
    from madrasa import data

    folder = ROOT / "data"
    if not (folder / "studentInfo.parquet").exists():
        pytest.skip("the source files have not been downloaded")
    return data.connect(folder)
