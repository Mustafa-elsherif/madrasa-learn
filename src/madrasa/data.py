"""The pinned source files, checked before any use.

The Open University Learning Analytics Dataset (Kuzilek, Hlosta and Zdrahal, 2017; CC BY 4.0)
covers 32,593 enrolments on 22 presentations of seven modules in 2013 and 2014. It is
taken as Parquet from the data-edu/oulad mirror on GitHub at a fixed commit; every file
must match its SHA-256 hash, and the tables must have the row counts the dataset's paper
reports.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import duckdb

COMMIT = "6dbdeded51af7fc8fb3d6ea765553c7cd3c9ada4"
BASE = f"https://raw.githubusercontent.com/data-edu/oulad/{COMMIT}/inst/extdata/"
LIMIT = 16_000_000  # bytes; the largest file is 2.8 MB
FILES = dict(
    reversed(line.split("  "))
    for line in (Path(__file__).parent / "files.sha256").read_text().splitlines()
    if line
)
# Rows per table in Kuzilek et al. (2017), Scientific Data 4, 170171.
PUBLISHED = {
    "courses": 22,
    "assessments": 206,
    "vle": 6_364,
    "studentInfo": 32_593,
    "studentRegistration": 32_593,
    "studentAssessment": 173_912,
    "studentVle": 10_655_280,
}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def fetch(folder: Path) -> Path:
    """Download every pinned file once; refuse any whose hash does not match."""
    for name, expected in FILES.items():
        path = folder / name
        if path.exists() and digest(path.read_bytes()) == expected:
            continue
        url = BASE + name
        with urllib.request.urlopen(url, timeout=60) as reply:  # noqa: S310 - fixed https URL
            raw = reply.read(LIMIT + 1)
        if len(raw) > LIMIT or digest(raw) != expected:
            raise ValueError(f"{name} does not match the pinned hash")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_bytes(raw)
        partial.replace(path)
    return folder


def verify(folder: Path) -> None:
    for name, expected in FILES.items():
        path = folder / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `madrasa fetch` first")
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"{path} does not match the pinned hash")


def connect(folder: Path) -> duckdb.DuckDBPyConnection:
    """An in-memory database with one view per table, after checking every file."""
    verify(folder)
    db = duckdb.connect()
    for table in (
        "courses",
        "assessments",
        "vle",
        "studentInfo",
        "studentRegistration",
        "studentAssessment",
    ):
        db.execute(  # the table name comes from the fixed tuple above
            f"CREATE TABLE {table} AS SELECT * FROM read_parquet(?)",  # noqa: S608
            [str(folder / f"{table}.parquet")],
        )
    db.execute(
        "CREATE TABLE studentVle AS SELECT * FROM read_parquet(?, hive_partitioning = true)",
        [str(folder / "studentVle_ds" / "*" / "*" / "*.parquet")],
    )
    # Nothing outside these tables is read from here on.
    db.execute("SET enable_external_access = false")
    db.execute("SET lock_configuration = true")
    return db


def counts(db: duckdb.DuckDBPyConnection) -> dict[str, int]:
    query = "SELECT count(*) FROM {}"  # table names come from PUBLISHED only
    return {t: db.execute(query.format(t)).fetchone()[0] for t in PUBLISHED}
