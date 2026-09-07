"""Render the technical report to standalone HTML."""

from __future__ import annotations

import json
from pathlib import Path

import markdown


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    source = repo / "reports" / "TECHNICAL_REPORT.md"
    target = repo / "reports" / "TECHNICAL_REPORT.html"
    body = markdown.markdown(
        source.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code", "toc"],
    )
    css = """
    body { max-width: 900px; margin: 2rem auto; padding: 0 1rem;
           font: 16px/1.55 system-ui, sans-serif; color: #18212b; }
    h1, h2 { color: #12395b; } img { max-width: 100%; }
    table { border-collapse: collapse; } th, td { border: 1px solid #bbb; padding: .4rem; }
    code { background: #f1f3f5; padding: .1rem .25rem; }
    """
    target.write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>DeviceGuard-ML "
        f"Technical Report</title><style>{css}</style></head><body>{body}</body></html>\n",
        encoding="utf-8",
    )
    status = {
        "markdown": str(source.relative_to(repo)),
        "html": str(target.relative_to(repo)),
        "pdf": "BLOCKED_TOOLING: no pandoc/TeX/wkhtmltopdf/LibreOffice/Typst executable",
    }
    (repo / "artifacts" / "report_build_status.json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
