"""Batch-scrape multiple makes into data/*.jsonl with resilient retry/cooldown handling.

Writes each make to a temp file first and only promotes it over the real
data/<file> on success - a rate-limited or failed run can never overwrite a
previously-good file with empty/partial data.

Usage:
    python scrape_exotic_makes.py
    python scrape_exotic_makes.py --makes ferrari lamborghini --delay 4 --cooldown 60
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from modeling.config import ALL_SOURCES, NEW_EXOTIC_SOURCES, MakeSource

DATA_DIR = Path("data")


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def scrape_one(source: MakeSource, delay: float, jitter: bool) -> tuple[bool, int]:
    """Run scraper.py into a temp file. Returns (success, row_count)."""
    tmp_name = f"{Path(source.file).stem}.tmp.jsonl"
    cmd = [sys.executable, "scraper.py", source.make]
    if source.model:
        cmd.append(source.model)
    cmd += ["-o", tmp_name, "-d", str(delay)]
    if jitter:
        cmd.append("--jitter")

    label = source.make + (f" {source.model}" if source.model else "")
    print(f"\n=== Scraping {label} -> {source.file} ===")
    result = subprocess.run(cmd)
    rows = count_jsonl_rows(DATA_DIR / tmp_name)
    return (result.returncode == 0 and rows > 0), rows


def promote(source: MakeSource) -> None:
    """Move the successful tmp file over the real target."""
    tmp_path = DATA_DIR / f"{Path(source.file).stem}.tmp.jsonl"
    tmp_path.replace(DATA_DIR / source.file)


def cleanup_tmp(source: MakeSource) -> None:
    tmp_path = DATA_DIR / f"{Path(source.file).stem}.tmp.jsonl"
    if tmp_path.exists():
        tmp_path.unlink()


def run_batch(sources, delay, cooldown, jitter, retries, min_rows_warn, skip_existing, force) -> list[dict]:
    log = []
    for i, source in enumerate(sources):
        target_path = DATA_DIR / source.file
        existing_rows = count_jsonl_rows(target_path)
        if skip_existing and not force and existing_rows > 0:
            print(f"Skipping {source.make} (existing {target_path} has {existing_rows} rows; use --force to re-scrape)")
            log.append({
                "make": source.make, "model": source.model, "file": source.file,
                "status": "skipped_existing", "rows": existing_rows,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            continue

        attempt = 0
        success, rows = False, 0
        while attempt <= retries:
            success, rows = scrape_one(source, delay, jitter)
            if success:
                break
            attempt += 1
            if attempt <= retries:
                backoff = cooldown * 2
                print(f"  Attempt failed (rows={rows}). Backing off {backoff:.0f}s before retry {attempt}/{retries}...")
                time.sleep(backoff)

        if success:
            promote(source)
            status = "ok" if rows >= min_rows_warn else "ok_low_rows"
            if status == "ok_low_rows":
                print(f"  Warning: only {rows} rows for {source.make} - plausible for a low-volume make, but verify.")
            print(f"  Saved {rows} rows to {target_path}")
        else:
            cleanup_tmp(source)
            status = "failed"
            print(f"  FAILED: {source.make} produced no usable data after {retries + 1} attempt(s). Skipping.")

        log.append({
            "make": source.make, "model": source.model, "file": source.file,
            "status": status, "rows": rows,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        if i < len(sources) - 1:
            print(f"  Cooling down {cooldown:.0f}s before next make...")
            time.sleep(cooldown)

    return log


def main():
    parser = argparse.ArgumentParser(description="Batch-scrape multiple makes with resilient retry/cooldown handling")
    parser.add_argument("--makes", nargs="+", help="Only scrape these makes (matched against the make name)")
    parser.add_argument("--include-existing", action="store_true",
                         help="Also (re-)scrape the original 7 makes, not just the new exotic ones")
    parser.add_argument("--delay", type=float, default=3.5, help="Per-page delay passed to scraper.py")
    parser.add_argument("--cooldown", type=float, default=45.0, help="Seconds between different makes")
    parser.add_argument("--jitter", action="store_true", default=True, help="Enable jittered delays (default: on)")
    parser.add_argument("--no-jitter", dest="jitter", action="store_false")
    parser.add_argument("--retries", type=int, default=1, help="Retries per make on failure/empty result")
    parser.add_argument("--min-rows-warn", type=int, default=5, help="Warn (but still keep) if fewer rows than this")
    parser.add_argument("--force", action="store_true", help="Re-scrape even if the target file already has data")
    args = parser.parse_args()

    sources = ALL_SOURCES if args.include_existing else NEW_EXOTIC_SOURCES
    if args.makes:
        wanted = {m.lower() for m in args.makes}
        sources = [s for s in sources if s.make.lower() in wanted]
        if not sources:
            print("No sources matched --makes", file=sys.stderr)
            sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    log = run_batch(
        sources, delay=args.delay, cooldown=args.cooldown, jitter=args.jitter,
        retries=args.retries, min_rows_warn=args.min_rows_warn,
        skip_existing=True, force=args.force,
    )

    log_path = DATA_DIR / "scrape_run_log.json"
    existing_log = []
    if log_path.exists():
        with open(log_path) as f:
            existing_log = json.load(f)
    with open(log_path, "w") as f:
        json.dump(existing_log + log, f, indent=2)

    print("\n=== Batch summary ===")
    for entry in log:
        print(f"  {entry['make']:20s} {entry['status']:16s} rows={entry['rows']}")
    n_failed = sum(1 for e in log if e["status"] == "failed")
    if n_failed:
        print(f"\n{n_failed} make(s) failed - see {log_path} for details, retry them individually with --makes.")


if __name__ == "__main__":
    main()
