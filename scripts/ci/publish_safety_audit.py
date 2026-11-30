"""Fail-closed publication audit for the refs DeviceGuard-ML intends to publish.

The scanner never emits matched text. Findings identify only a Git object, path,
rule, and size so CI and terminal logs cannot become a secondary secret leak.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

MAX_GITHUB_BYTES = 100 * 1024 * 1024
WARN_LARGE_BYTES = 90 * 1024 * 1024
TEXT_SCAN_LIMIT = 20 * 1024 * 1024

FORBIDDEN_PATHS = (
    re.compile(r"(^|/)\.env($|\.)", re.I),
    re.compile(r"(^|/)kaggle\.json$", re.I),
    re.compile(r"(^|/)(__pycache__|\.pytest_cache|\.mypy_cache|\.ruff_cache)(/|$)", re.I),
    re.compile(r"\.py[co]$", re.I),
    re.compile(r"\.(pem|p12|pfx|key)$", re.I),
    re.compile(r"(^|/)(data/(raw|staged|curated|cache|downloads)|hf_cache|ray_results)(/|$)", re.I),
)

SUSPICIOUS_PATHS = (
    re.compile(r"\.(zip|7z|rar|tar|tgz|gz|csv|tsv|sqlite|sqlite3|db|duckdb)$", re.I),
    re.compile(r"(^|/)(cache|models?/checkpoints?|runtime|raw)(/|$)", re.I),
)

# These immutable blobs were structurally reviewed without printing row values.
# They contain compact derived metrics/predictions over the repository's documented
# simulator data, not raw external records. Object IDs make the exception fail closed.
REVIEWED_DERIVED_EVIDENCE = {
    ("3fb3e286768f19ca71ac64493b6e8eebe0e930a5", "evidence/deviceguard.duckdb"),
    ("f5f7219ebff81526211c921d5521a099aa4d9f99", "evidence/v2/deviceguard_v2.duckdb"),
}

SECRET_RULES = {
    "private_key_material": re.compile(rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"),
    "github_token": re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})\b"),
    "service_api_key": re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    "huggingface_token": re.compile(rb"\bhf_[A-Za-z0-9]{20,}\b"),
    "aws_access_key": re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "credential_assignment": re.compile(
        rb"(?im)^\s*(?:password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key)\s*[:=]\s*[\"']?(?!example|placeholder|redacted|none|null|changeme|\$\{|<)[^\s\"']{8,}"
    ),
    "kaggle_credentials": re.compile(
        rb"(?is)[\"']username[\"']\s*:\s*[\"'][^\"']+[\"'].{0,200}[\"']key[\"']\s*:\s*[\"'][A-Za-z0-9]{20,}[\"']"
    ),
}


@dataclass(frozen=True)
class Finding:
    severity: str
    rule: str
    object: str
    path: str
    size: int


def git(repo: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=repo, input=input_bytes, check=True, capture_output=True
    ).stdout


def intended_objects(repo: Path) -> dict[str, set[str]]:
    lines = git(repo, "rev-list", "--objects", "HEAD", "--tags").decode().splitlines()
    result: dict[str, set[str]] = {}
    for line in lines:
        oid, _, path = line.partition(" ")
        if path:
            result.setdefault(oid, set()).add(path.replace("\\", "/"))
    return result


def blob_metadata(repo: Path, objects: dict[str, set[str]]) -> dict[str, tuple[str, int]]:
    query = "".join(f"{oid}\n" for oid in objects).encode()
    output = git(
        repo,
        "cat-file",
        "--batch-check=%(objectname) %(objecttype) %(objectsize)",
        input_bytes=query,
    )
    metadata: dict[str, tuple[str, int]] = {}
    for line in output.decode().splitlines():
        oid, kind, size = line.split()
        metadata[oid] = (kind, int(size))
    return metadata


def audit(repo: Path) -> dict[str, object]:
    objects = intended_objects(repo)
    metadata = blob_metadata(repo, objects)
    findings: set[Finding] = set()
    blob_count = 0
    scanned_bytes = 0

    for oid, paths in objects.items():
        kind, size = metadata[oid]
        if kind != "blob":
            continue
        blob_count += 1
        for path in paths:
            if size >= MAX_GITHUB_BYTES:
                findings.add(Finding("BLOCK", "github_100mb_limit", oid, path, size))
            elif size > WARN_LARGE_BYTES:
                findings.add(Finding("BLOCK", "large_file_over_90mb", oid, path, size))
            for pattern in FORBIDDEN_PATHS:
                if pattern.search(path):
                    findings.add(Finding("BLOCK", "forbidden_path", oid, path, size))
                    break
            for pattern in SUSPICIOUS_PATHS:
                if pattern.search(path):
                    if (oid, path) not in REVIEWED_DERIVED_EVIDENCE:
                        findings.add(
                            Finding("REVIEW", "unexpected_binary_or_dataset_path", oid, path, size)
                        )
                    break

        if size > TEXT_SCAN_LIMIT:
            continue
        data = git(repo, "cat-file", "blob", oid)
        scanned_bytes += len(data)
        for rule, pattern in SECRET_RULES.items():
            if pattern.search(data):
                for path in paths:
                    findings.add(Finding("BLOCK", rule, oid, path, size))

    symlinks = git(repo, "ls-tree", "-r", "HEAD").decode().splitlines()
    for line in symlinks:
        meta, _, path = line.partition("\t")
        mode, kind, oid = meta.split()
        if mode == "120000":
            size = metadata.get(oid, (kind, 0))[1]
            findings.add(Finding("BLOCK", "tracked_symlink", oid, path, size))

    ordered = sorted(findings, key=lambda item: (item.severity, item.path, item.rule, item.object))
    blockers = [item for item in ordered if item.severity == "BLOCK"]
    reviews = [item for item in ordered if item.severity == "REVIEW"]
    return {
        "schema_version": 1,
        "audit_kind": "COMPLETE_REACHABLE_HISTORY_HEAD_PLUS_ALL_TAGS",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "head": git(repo, "rev-parse", "HEAD").decode().strip(),
        "refs": ["HEAD", "refs/tags/*"],
        "blob_count": blob_count,
        "text_scanned_bytes": scanned_bytes,
        "findings": [asdict(item) for item in ordered],
        "blocker_count": len(blockers),
        "review_count": len(reviews),
        "reviewed_derived_evidence": [
            {"object": oid, "path": path, "adjudication": "SIMULATED_DERIVED_EVIDENCE"}
            for oid, path in sorted(REVIEWED_DERIVED_EVIDENCE)
        ],
        "result": "PASS" if not blockers and not reviews else "REVIEW_REQUIRED",
        "report_sha256": hashlib.sha256(
            json.dumps([asdict(item) for item in ordered], sort_keys=True).encode()
        ).hexdigest(),
        "redaction_policy": "matched content is never emitted",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.repo.resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(
        json.dumps(
            {key: result[key] for key in ("result", "blob_count", "blocker_count", "review_count")}
        )
    )
    raise SystemExit(0 if result["result"] == "PASS" else 2)


if __name__ == "__main__":
    main()
