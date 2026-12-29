"""Verify research corpus integrity (venue, year, DOI, duplicates, peer-review routing)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys


REQUIRED_COLS = {
    "id",
    "short_name",
    "title",
    "authors",
    "year",
    "venue",
    "venue_type",
    "doi",
    "url",
    "tier",
    "peer_reviewed",
    "access",
    "source_db",
    "found_by_query",
    "status",
}


def verify_corpus(csv_path: Path, checks: set[str], min_year: int = 2024) -> list[str]:
    errors: list[str] = []
    if not csv_path.exists():
        return [f"Missing corpus file: {csv_path}"]

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or [])
        missing = REQUIRED_COLS - fieldnames
        if missing:
            return [f"Missing required columns: {sorted(missing)}"]
        rows = list(reader)

    if not rows:
        return ["Corpus CSV has 0 rows."]

    seen_ids: set[str] = set()
    seen_dois: set[str] = set()
    seen_titles: set[str] = set()

    for idx, row in enumerate(rows, start=2):
        rid = (row.get("id") or "").strip()
        title = (row.get("title") or "").strip()
        year_s = (row.get("year") or "").strip()
        venue = (row.get("venue") or "").strip()
        vtype = (row.get("venue_type") or "").strip().lower()
        doi = (row.get("doi") or "").strip().lower()
        pr = (row.get("peer_reviewed") or "").strip().lower()
        status = (row.get("status") or "").strip().lower()
        access = (row.get("access") or "").strip().lower()

        if not rid or not title:
            errors.append(f"Row {idx}: missing id or title")
            continue

        if "duplicates" in checks:
            if rid in seen_ids:
                errors.append(f"Row {idx}: duplicate id '{rid}'")
            seen_ids.add(rid)
            norm_title = " ".join(title.lower().split())
            if norm_title in seen_titles:
                errors.append(f"Row {idx}: duplicate title '{title}'")
            seen_titles.add(norm_title)
            if doi and doi not in {"none", "n/a", "-"}:
                if doi in seen_dois:
                    errors.append(f"Row {idx}: duplicate doi '{doi}'")
                seen_dois.add(doi)

        if "year" in checks:
            try:
                y = int(year_s)
                if y < min_year or y > 2027:
                    errors.append(f"Row {idx} ({rid}): year {y} outside [{min_year}, 2027]")
            except ValueError:
                errors.append(f"Row {idx} ({rid}): invalid year '{year_s}'")

        if "venue" in checks:
            if not venue:
                errors.append(f"Row {idx} ({rid}): empty venue")
            if vtype not in {"conference", "journal", "preprint"}:
                errors.append(f"Row {idx} ({rid}): invalid venue_type '{vtype}'")
            if pr == "true" and vtype == "preprint":
                errors.append(f"Row {idx} ({rid}): peer_reviewed=true conflicts with venue_type=preprint")
            if pr == "false" and status == "included_main":
                errors.append(f"Row {idx} ({rid}): non-peer-reviewed paper cannot have status=included_main")

        if "doi" in checks:
            url = (row.get("url") or "").strip()
            if not doi and not url:
                errors.append(f"Row {idx} ({rid}): missing both doi and url")

        if access not in {"full", "abstract_only"}:
            errors.append(f"Row {idx} ({rid}): invalid access '{access}'")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CKA-MedVQA research corpus CSV.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("research/corpus/candidates.csv"),
        help="Path to candidates.csv",
    )
    parser.add_argument(
        "--check",
        type=str,
        default="venue,year,doi,duplicates",
        help="Comma-separated checks to run",
    )
    parser.add_argument("--min-year", type=int, default=2024)
    args = parser.parse_args()

    checks = {c.strip().lower() for c in args.check.split(",") if c.strip()}
    errors = verify_corpus(args.csv, checks, min_year=args.min_year)
    if errors:
        print(f"FAIL ({len(errors)} issues):")
        for e in errors:
            print(f"  - {e}")
        return 1

    with args.csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    n_main = sum(1 for r in rows if r["status"] == "included_main")
    n_preprint = sum(1 for r in rows if r["status"] == "preprint_ref")
    n_full = sum(1 for r in rows if r["access"] == "full")
    print(f"PASS: {len(rows)} papers verified (included_main={n_main}, preprint_ref={n_preprint}, full_text={n_full})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
