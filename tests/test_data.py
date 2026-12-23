import duckdb
import pytest

from madrasa import data


def test_every_file_is_pinned():
    assert len(data.FILES) == 28
    assert all(len(h) == 64 for h in data.FILES.values())
    assert sum(name.startswith("studentVle_ds/") for name in data.FILES) == 22


def test_a_missing_or_changed_file_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="madrasa fetch"):
        data.verify(tmp_path)
    for name in data.FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    with pytest.raises(ValueError, match="hash"):
        data.verify(tmp_path)


def test_tables_have_the_published_row_counts(db):
    assert data.counts(db) == data.PUBLISHED


def test_the_database_cannot_read_other_files(db):
    with pytest.raises(duckdb.Error):
        db.execute("SELECT * FROM read_csv('/etc/hostname')")
    with pytest.raises(duckdb.Error):
        db.execute("SET enable_external_access = true")
