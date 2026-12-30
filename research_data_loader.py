"""Read-only archive ingestion, provenance, deduplication and coverage."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from research_quotes import finite


def read_value(row, *keys):
    return next((row[key] for key in keys if row.get(key) not in (None, "", "nan")), None)


def truth(value):
    return str(value).lower() in {"true", "1", "yes", "1.0"}


def first_number(row, *fields):
    return next((v for key in fields if (v := finite(row.get(key))) is not None), None)


def dated(value):
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except ValueError:
        return None


# A file's role determines its stable record key, not the containing archive.
KEYS = {
    "futures_orb_execution_state": ("trade_id",),
    "futures_orb_executed_trades": ("trade_id",),
    "futures_orb_execution_events": ("event_id",),
    "futures_orb_execution_candidates": ("trade_id",),
    "futures_orb_signals": ("signal_id",),
    "futures_orb_outcomes": ("signal_id",),
    "futures_orb_paper_trade_plans": ("paper_plan_id",),
    "futures_orb_runner_comparison": ("paper_plan_id", "method_name"),
    "futures_orb_shadow_trade_plans": ("paper_plan_id",),
    "futures_orb_alternative_scenarios": ("scenario_name",),
    "etf_orb_signals": ("signal_id",),
    "etf_orb_outcomes": ("signal_id", "stop_model"),
    "setup_signals": ("signal_id",),
    "setup_outcomes": ("signal_id",),
    "futures_setup_signals": ("futures_signal_id",),
    "futures_setup_outcomes": ("futures_signal_id",),
    "flag_setup_signals": ("flag_setup_id",),
    "flag_setup_outcomes": ("flag_setup_id",),
}
HEALTH_FILES = {"futures_orb_diagnostics", "etf_orb_diagnostics", "setup_diagnostics",
                "futures_setup_diagnostics", "flag_setup_diagnostics"}
NAME = re.compile(r"^(.+)_(\d{8})(?:_all)?\.(csv|json)$")
KNOWN_NOT_STARTED = {"2026-11-05", "2026-11-06"}
DOMAINS = {
    "FUTURES_ORB": ("futures_orb_signals", "futures_orb_paper_trade_plans", "futures_orb_diagnostics"),
    "ACTUAL_PAPER": ("futures_orb_executed_trades", "futures_orb_execution_events", "futures_orb_execution_state"),
    "SHADOW": ("futures_orb_signals", "futures_orb_shadow_trade_plans"),
    "ETF": ("etf_orb_signals", "etf_orb_outcomes", "etf_orb_diagnostics"),
    "STOCK": ("setup_signals", "setup_outcomes", "setup_diagnostics"),
    "FLAG": ("flag_setup_signals", "flag_setup_outcomes", "flag_setup_diagnostics"),
    "FUTURES_SETUP": ("futures_setup_signals", "futures_setup_outcomes", "futures_setup_diagnostics"),
}


def source_files(inputs, issues):
    """Read ZIP members without extracting them or modifying any source."""
    for index, root in enumerate(inputs):
        def candidates():
            if not root.is_dir():
                yield root
                return
            for folder, subfolders, filenames in os.walk(root):
                subfolders[:] = sorted(name for name in subfolders if not name.startswith(".")
                                       and name not in {"__pycache__", "tests"})
                yield from (Path(folder, name) for name in sorted(filenames))

        for path in candidates():
            if not path.is_file():
                continue
            if path.suffix.lower() == ".zip":
                try:
                    with ZipFile(path) as archive:
                        for info in sorted(archive.infolist(), key=lambda x: x.filename):
                            if NAME.fullmatch(Path(info.filename).name):
                                yield index, f"{path}!{info.filename}", Path(info.filename).name, lambda: archive.read(info)
                except (BadZipFile, OSError) as exc:
                    issues.append(dict(kind="archive", issue="UNREADABLE_SOURCE", source=str(path), details=str(exc)))
            elif NAME.fullmatch(path.name):
                yield index, str(path), path.name, path.read_bytes


def _state(raw):
    # Use the production derived-state rebuild in memory, never its writer or
    # any connection methods. The raw execution/event lists remain the source.
    from config import ScannerConfig
    from futures_orb_execution import FuturesORBExecutionService

    state = json.loads(raw)
    service = FuturesORBExecutionService(ScannerConfig())
    service._normalize_execution_state(state)
    return list(state.get("trades", {}).values()), state.get("events", [])


def load(inputs, start=None, end=None):
    tables = defaultdict(dict)
    manifest, issues = [], []
    seen_files = set()
    status_counts = defaultdict(lambda: defaultdict(int))
    available = defaultdict(set)
    state_event_sources = []

    def insert(kind, row, path, priority, session):
        identity = tuple(str(row.get(key) or "").strip() for key in KEYS[kind])
        if not all(identity):
            if kind == "futures_orb_execution_events":
                identity = tuple(str(row.get(key) or "") for key in (
                    "timestamp", "trade_id", "order_id", "event_type", "exec_id", "message",
                ))
                if not any(identity):
                    return
            else:
                issues.append(dict(date=session, kind=kind, issue="MISSING_STABLE_ID", source=path))
                return
        key = (session, *identity)
        prior = tables[kind].get(key)
        fields = {k: v for k, v in row.items() if v not in (None, "", [], {}) and not k.startswith("_")}
        rank = (len(fields), -priority, path)
        if prior:
            old_rank, old, old_path = prior
            # Conflicts are explicit; numeric formatting alone is not a conflict.
            def equivalent(a, b):
                return str(a).lower() == str(b).lower() or (finite(a) is not None and finite(a) == finite(b))
            conflicts = [field for field in fields.keys() & old.keys()
                         if old[field] not in (None, "", [], {}) and not equivalent(fields[field], old[field])]
            if conflicts:
                issues.append(dict(date=session, kind=kind, issue="CONFLICTING_RECORD",
                                   identity="|".join(identity), source=path, other_source=old_path,
                                   fields="|".join(sorted(conflicts)),
                                   chosen_source=path if rank > old_rank else old_path))
            if rank <= old_rank:
                return
        tables[kind][key] = rank, dict(row, date=session, source_file=path), path

    for priority, path, name, read in source_files(inputs, issues):
        match = NAME.fullmatch(name)
        kind, compact, extension = match.groups()
        if kind not in KEYS and kind not in HEALTH_FILES:
            continue
        session = f"{compact[:4]}-{compact[4:6]}-{compact[6:]}"
        if not dated(session):
            issues.append(dict(kind=kind, issue="INVALID_FILENAME_DATE", source=path))
            continue
        if (start and session < start) or (end and session > end):
            continue
        try:
            raw = read()
            checksum = hashlib.sha256(raw).hexdigest()
            meta = dict(date=session, kind=kind, source=path, sha256=checksum, bytes=len(raw))
            manifest.append(meta)
            file_key = (kind, session, checksum)
            if file_key in seen_files:
                meta["status"] = "DUPLICATE_FILE"
                continue
            if kind == "futures_orb_execution_state" and extension == "json":
                rows, events = _state(raw)
                state_event_sources.append((session, events, path, priority))
            else:
                reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
                if not reader.fieldnames:
                    raise ValueError("Missing CSV header")
                rows = list(reader)
            seen_files.add(file_key)
            available[session].add(kind)
            meta.update(status="READ", rows=len(rows))
            for row in rows:
                if kind in HEALTH_FILES:
                    code = str(read_value(row, "status", "result", "diagnostic_status") or "UNKNOWN")
                    status_counts[session][f"{kind}:{code}"] += 1
                else:
                    insert(kind, row, path, priority, session)
        except (OSError, ValueError, TypeError, csv.Error, KeyError, AttributeError, BadZipFile, RuntimeError) as exc:
            issues.append(dict(date=session, kind=kind, issue="UNREADABLE_SOURCE", source=path, details=str(exc)))

    for session, events, path, priority in state_event_sources:
        kind = "futures_orb_execution_events"
        for event in events:
            identity = str(event.get("event_id") or "")
            if not identity or (session, identity) not in tables[kind]:
                insert(kind, event, path, priority, session)
    records = {kind: [value[1] for _, value in sorted(rows.items())] for kind, rows in tables.items()}
    for row in records.get("futures_orb_execution_events", []):
        if first_number(row, "error_code") == 200:
            status_counts[row["date"]]["ERROR_200"] += 1
    coverage = classify_coverage(records, available, status_counts, start, end)
    return records, manifest, issues, coverage


def classify_coverage(records, available, health, start, end):
    counts = defaultdict(int)
    for kind, rows in records.items():
        for row in rows:
            counts[kind, row["date"]] += 1
    first, last = start or min(available, default=None), end or max(available, default=None)
    if not first or not last:
        return []
    now, last = date.fromisoformat(first), date.fromisoformat(last)
    result = []
    while now <= last:
        session = now.isoformat()
        now += timedelta(days=1)
        if (now - timedelta(days=1)).weekday() >= 5 and session not in available:
            continue
        for domain, required in DOMAINS.items():
            present = available.get(session, set())
            missing = set(required) - present
            sample = counts[required[0], session]
            reasons = health[session]
            errors = reasons["ERROR_200"]
            if session in KNOWN_NOT_STARTED and not sample and not any(counts[k, session] for k in required):
                status = "BOT_NOT_STARTED"
            elif domain in {"FUTURES_ORB", "ACTUAL_PAPER", "SHADOW", "FUTURES_SETUP"} and errors and not sample:
                status = "CONTRACT_QUALIFICATION_FAILURE"
            elif domain in {"FUTURES_ORB", "SHADOW", "FUTURES_SETUP"} and session == "2026-12-18" and not sample:
                status = "MARKET_DATA_FAILURE" if "futures_orb_diagnostics" in present else "UNKNOWN_SESSION_STATUS"
            elif not (present & set(required)):
                status = "UNKNOWN_SESSION_STATUS"
            elif missing or session == "2026-12-07":
                status = "INCOMPLETE_DATA_SESSION"
            elif domain == "ACTUAL_PAPER":
                actual = any((finite(row.get("entry_filled_quantity")) or 0) > 0 for kind in (
                    "futures_orb_execution_state", "futures_orb_executed_trades",
                ) for row in records.get(kind, []) if row["date"] == session)
                status = "COMPLETE_HEALTHY_SESSION" if actual else (
                    "OFFICIAL_SIGNAL_EXECUTION_SKIPPED" if sample else "INCOMPLETE_DATA_SESSION")
            elif sample:
                status = "SHADOW_ONLY_SESSION" if domain == "SHADOW" else "COMPLETE_HEALTHY_SESSION"
            else:
                checked = sum(v for k, v in reasons.items() if k.startswith(required[-1] + ":"))
                status = "COMPLETE_NO_SIGNAL_SESSION" if checked else "INCOMPLETE_DATA_SESSION"
            result.append(dict(date=session, domain=domain, status=status, missing_file_types="|".join(sorted(missing)),
                               evidence_rows=sample, contract_error_200_count=errors if domain.startswith("FUTURES") or domain in {"SHADOW", "ACTUAL_PAPER"} else None))
    return result
