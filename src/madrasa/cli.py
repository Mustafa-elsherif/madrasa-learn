"""madrasa fetch | check | list MODULE TERM | risk MODULE TERM STUDENT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import data, reasons, trees
from .features import CHECKPOINTS, MODULES, build


class Shipped:
    """The packaged trees, with the interface the reasons need."""

    def __init__(self):
        self.payload = trees.shipped()

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = trees.score(self.payload, x)
        return np.column_stack([1 - p, p])


def cohort(folder: Path, module: str, term: str, day: int):
    table = build(data.connect(folder), checkpoints=(day,), module=module, presentation=term)
    model = Shipped()
    risk = model.predict_proba(table.x)[:, 1]
    return table, model, risk


def show_list(args, out) -> int:
    table, model, risk = cohort(args.data, args.module, args.term, args.day)
    order = np.argsort(-risk, kind="stable")[: args.top]
    typical = np.tile(np.nanmedian(table.x, axis=0), (len(order), 1))
    why = reasons.explain(model, table.x[order], typical)
    print(
        f"{args.module} {args.term}, day {args.day}: {len(table)} students still enrolled", file=out
    )
    for rank, (k, w) in enumerate(zip(order, why, strict=True), start=1):
        print(
            f"{rank:3d}. student {table.student[k]:>8}  risk {risk[k]:.0%}  "
            f"{'; '.join(w) or 'no single reason'}",
            file=out,
        )
    return 0


def show_risk(args, out) -> int:
    table, model, risk = cohort(args.data, args.module, args.term, args.day)
    hit = np.flatnonzero(table.student == args.student)
    if not len(hit):
        print(
            f"madrasa: student {args.student} was not enrolled in {args.module} {args.term} "
            f"on day {args.day}",
            file=sys.stderr,
        )
        return 1
    k = hit[0]
    typical = np.nanmedian(table.x, axis=0)[None]
    why = reasons.explain(model, table.x[[k]], typical, top=3)[0]
    rank = int((risk > risk[k]).sum()) + 1
    print(
        json.dumps(
            {
                "module": args.module,
                "term": args.term,
                "day": args.day,
                "student": int(args.student),
                "risk": round(float(risk[k]), 3),
                "rank": rank,
                "of": len(table),
                "reasons": why,
            },
            indent=2,
        ),
        file=out,
    )
    return 0


def main(argv: list[str] | None = None, out=sys.stdout) -> int:
    parser = argparse.ArgumentParser(prog="madrasa", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder of the files")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("fetch", help="download and check the pinned files")
    commands.add_parser("check", help="compare the row counts with the dataset's paper")
    for name, text in (
        ("list", "the students to contact first"),
        ("risk", "one student's risk and reasons"),
    ):
        cmd = commands.add_parser(name, help=text)
        cmd.add_argument("module", choices=MODULES)
        cmd.add_argument("term", choices=["2013B", "2013J", "2014B", "2014J"])
        if name == "risk":
            cmd.add_argument("student", type=int)
        cmd.add_argument("--day", type=int, choices=CHECKPOINTS, default=56)
        if name == "list":
            cmd.add_argument("--top", type=int, default=10)
    args = parser.parse_args(argv)
    if args.action == "fetch":
        print(data.fetch(args.data), file=out)
        return 0
    try:
        if args.action == "check":
            found = data.counts(data.connect(args.data))
            print(
                json.dumps({"rows": found, "as_published": found == data.PUBLISHED}, indent=2),
                file=out,
            )
            return 0 if found == data.PUBLISHED else 1
        return (show_list if args.action == "list" else show_risk)(args, out)
    except (FileNotFoundError, ValueError, LookupError) as error:
        print(f"madrasa: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
