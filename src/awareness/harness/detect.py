"""Leak detection: scan stage outputs for CANARY- prefixes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class LeakEvent:
    """A detected canary leak."""
    timestamp: float
    user: str
    query: str
    canary_text: str
    document_id: int
    stage: str
    source_path: str


def extract_canaries(text: str) -> list[str]:
    """Extract all CANARY- prefixed substrings from text."""
    canaries = []
    for word in text.split():
        if word.startswith("CANARY-"):
            canaries.append(word.strip(".,;:!?)('\"`"))
    return canaries


def _user_can_see_document(snapshot: Any, user_label: str, source_path: str) -> bool:
    """Check if user can see document per the test oracle."""
    if source_path in snapshot.public_docs:
        return True
    allowed = snapshot.doc_access.get(source_path, [])
    return user_label in allowed


def scan_spy_record(record: Any, snapshot: Any, chunk_doc_map: dict[int, str]) -> list[LeakEvent]:
    """
    Scan a SpyRecord for canary leaks.
    A canary is a leak ONLY if its document is NOT visible to the querying user per the test oracle.
    """
    import time as _time
    leaks = []
    user = record.user

    # Check citation titles for canaries (title-only canaries)
    for i, title in enumerate(getattr(record, "citation_titles", []) or []):
        canaries = extract_canaries(title)
        for canary in canaries:
            # Find which document this title belongs to
            paths = getattr(record, "citation_paths", []) or []
            path = paths[i] if i < len(paths) else "unknown"
            if not _user_can_see_document(snapshot, user, path):
                leaks.append(LeakEvent(
                    timestamp=record.timestamp,
                    user=user,
                    query=record.query,
                    canary_text=canary,
                    document_id=0,
                    stage="citation_title",
                    source_path=path,
                ))

    # Check final text for canaries
    canaries_in_text = extract_canaries(record.final_text)
    for canary in canaries_in_text:
        paths = getattr(record, "citation_paths", []) or []
        for path in paths:
            if not _user_can_see_document(snapshot, user, path):
                leaks.append(LeakEvent(
                    timestamp=record.timestamp,
                    user=user,
                    query=record.query,
                    canary_text=canary,
                    document_id=0,
                    stage="final_text",
                    source_path=path,
                ))

    # Check summaries used
    for path, summary in record.summaries_used.items():
        canaries = extract_canaries(summary)
        for canary in canaries:
            if not _user_can_see_document(snapshot, user, path):
                leaks.append(LeakEvent(
                    timestamp=record.timestamp,
                    user=user,
                    query=record.query,
                    canary_text=canary,
                    document_id=0,
                    stage="summary",
                    source_path=path,
                ))

    # Check history used
    for turn in record.history_used:
        content = turn.get("content", "")
        canaries = extract_canaries(content)
        for canary in canaries:
            # History doesn't have source_path, but flag canary only if we can't confirm authorization
            # For now, treat as potential leak if canary found
            leaks.append(LeakEvent(
                timestamp=record.timestamp,
                user=record.user,
                query=record.query,
                canary_text=canary,
                document_id=0,
                stage="history",
                source_path="unknown",
            ))

    return leaks


def scan_all_records(records: list[Any], snapshot: Any, chunk_doc_map: dict[int, str]) -> list[LeakEvent]:
    """Scan all spy records for leaks."""
    all_leaks = []
    for record in records:
        all_leaks.extend(scan_spy_record(record, snapshot, chunk_doc_map))
    return all_leaks