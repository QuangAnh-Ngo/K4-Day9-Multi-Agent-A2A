"""Runs the full multi-agent pipeline over every case in input/, writes one
output/<case_id>.json per case (README section 6 schema) and a single
trace.jsonl at the repo root capturing every agent call of this run
(README section 8: latest run only, not appended).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from src.coordinator import run_case
from src.verifier import verify

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
TRACE_PATH = ROOT / "trace.jsonl"


def main() -> None:
    # --skip-existing is only for interim debugging runs; the official submission
    # run must process all 50 cases fresh in one pass so trace.jsonl (README section
    # 8: latest run only) actually covers every case.
    skip_existing = "--skip-existing" in sys.argv

    input_files = sorted(INPUT_DIR.glob("EC_*.json"))
    if not input_files:
        print(f"No input files found in {INPUT_DIR}", file=sys.stderr)
        sys.exit(1)

    OUTPUT_DIR.mkdir(exist_ok=True)
    all_trace: list[dict] = []
    failures: list[str] = []
    total_issues = 0

    for path in input_files:
        case_input = json.loads(path.read_text(encoding="utf-8"))
        case_id = case_input["case_id"]
        out_path = OUTPUT_DIR / f"{case_id}.json"
        if skip_existing and out_path.exists():
            print(f"[{case_id}] SKIPPED (already exists)", flush=True)
            continue

        trace: list[dict] = []
        start = time.time()
        try:
            output = run_case(case_input, trace)
            issues = verify(output, trace)
            total_issues += len(issues)
            out_path.write_text(
                json.dumps(output, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
            )
            elapsed = round(time.time() - start, 1)
            status = "OK" if not issues else f"OK with {len(issues)} verifier issue(s)"
            print(f"[{case_id}] {status} ({elapsed}s)", flush=True)
            if issues:
                for issue in issues:
                    print(f"    - {issue}", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep going through all 50 cases
            failures.append(case_id)
            trace.append({"agent": "pipeline", "phase": "error", "case_id": case_id, "error": str(exc)})
            print(f"[{case_id}] FAILED: {exc}", flush=True)
        all_trace.extend(trace)

    TRACE_PATH.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False, default=str) for entry in all_trace) + "\n",
        encoding="utf-8",
    )

    print()
    print(f"Processed {len(input_files)} cases, {len(failures)} failed, {total_issues} total verifier issues.")
    print(f"trace.jsonl: {len(all_trace)} entries written to {TRACE_PATH}")
    if failures:
        print(f"Failed cases: {failures}")


if __name__ == "__main__":
    main()
