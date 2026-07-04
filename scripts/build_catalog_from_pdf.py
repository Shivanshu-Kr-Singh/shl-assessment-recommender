#!/usr/bin/env python3
"""
Build the application catalog (app/catalog/data/catalog.json) from the official
SHL product-catalog PDF.

The provided PDF (shl_product_catalog.pdf) is a 176-page pretty-printed render
of the source shl_product_catalog.json (377 products). PDF text extraction
introduces three artifacts that this script removes deterministically:

1. A date/URL header line in each page's top margin (word.top < 28).
2. A URL + "N/176" footer line in each page's bottom margin (word.bottom > 815).
3. A "Pretty print" button drawn at the top of every page. It frequently
   renders on the SAME visual line as real JSON content, interleaving with it
   (e.g. the top line reads 'P r e tt"ya dparpitnitve": "no",' which is the
   button text "Pretty print" interleaved with the JSON '"adaptive": "no",').
   We strip the ordered subsequence "Pretty print" from each page's top
   content line, keeping whatever JSON characters remain.

Long string values (links, descriptions, raw lists) wrap across rows/pages; a
small state machine rejoins them (URL/hyphen wraps with nothing, prose with a
single space). The reconstructed JSON is then mapped to the app schema.

Usage:
    python -m scripts.build_catalog_from_pdf --pdf /path/to/shl_product_catalog.pdf

Requires: pdfplumber (see requirements-dev or install ad hoc).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

HEADER_TOP_MAX = 28.0
FOOTER_BOTTOM_MIN = 815.0
DEFAULT_OUTPUT = Path(__file__).parent.parent / "app" / "catalog" / "data" / "catalog.json"


def decode_pretty_print(text: str) -> str:
    """Remove the ordered subsequence 'Pretty print' from text, returning the
    remaining (JSON) characters."""
    target = "Pretty print"
    ti = 0
    kept = []
    for ch in text:
        if ti < len(target) and ch == target[ti]:
            ti += 1
        else:
            kept.append(ch)
    return "".join(kept)


def page_lines(page) -> list[str]:
    """Return a page's content lines (header/footer dropped, button decoded)."""
    words = page.extract_words()
    if not words:
        return []
    words.sort(key=lambda w: (w["top"], w["x0"]))
    lines, cur, cur_top = [], [words[0]], words[0]["top"]
    for w in words[1:]:
        if abs(w["top"] - cur_top) <= 5:
            cur.append(w)
        else:
            lines.append(cur)
            cur, cur_top = [w], w["top"]
    lines.append(cur)

    result = []
    for ws in lines:
        ws.sort(key=lambda w: w["x0"])
        top = min(w["top"] for w in ws)
        bottom = max(w["bottom"] for w in ws)
        if top < HEADER_TOP_MAX or bottom > FOOTER_BOTTOM_MIN:
            continue
        result.append(" ".join(w["text"] for w in ws))
    if result:
        result[0] = decode_pretty_print(result[0])
    return result


def reconstruct_json(lines: list[str]) -> str:
    """Rebuild compact valid JSON, rejoining strings wrapped across lines."""
    text = "\n".join(lines)
    out, in_str, esc, cur = [], False, False, []
    for ch in text:
        if in_str:
            if esc:
                out.append(ch); cur.append(ch); esc = False; continue
            if ch == "\\":
                out.append(ch); cur.append(ch); esc = True; continue
            if ch == '"':
                out.append(ch); in_str = False; cur = []; continue
            if ch == "\n":
                s = "".join(cur)
                if s.startswith("http") or s.endswith("-") or s.endswith("/"):
                    pass
                else:
                    out.append(" "); cur.append(" ")
                continue
            out.append(ch); cur.append(ch)
        else:
            if ch == '"':
                in_str = True; out.append(ch); cur = []; continue
            if ch in " \t\r\n":
                continue
            out.append(ch)
    return "".join(out)


def yn(value: str):
    v = (value or "").strip().lower()
    return {"yes": "Yes", "no": "No"}.get(v)


def to_app_schema(record: dict) -> dict:
    seen, keys = set(), []
    for k in (record.get("keys") or []):
        if k not in seen:
            seen.add(k)
            keys.append(k)
    return {
        "name": record["name"].strip(),
        "url": record["link"].strip(),
        "test_type": ", ".join(keys) if keys else "Assessment",
        "description": (record.get("description") or "").strip(),
        "duration": (record.get("duration") or "").strip() or None,
        "remote_testing": yn(record.get("remote", "")),
        "adaptive": yn(record.get("adaptive", "")),
        "job_levels": record.get("job_levels") or [],
        "languages": record.get("languages") or [],
    }


def build(pdf_path: Path, output_path: Path) -> int:
    import pdfplumber  # imported lazily so the app doesn't depend on it

    lines: list[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            lines.extend(page_lines(page))

    records = json.loads(reconstruct_json(lines))
    assessments = sorted(
        (to_app_schema(r) for r in records), key=lambda x: x["name"].lower()
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(assessments, f, indent=2, ensure_ascii=False)
    return len(assessments)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path, help="Path to shl_product_catalog.pdf")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output catalog.json path")
    args = parser.parse_args()

    if not args.pdf.exists():
        raise SystemExit(f"PDF not found: {args.pdf}")

    count = build(args.pdf, args.output)
    print(f"Wrote {count} assessments to {args.output}")


if __name__ == "__main__":
    main()
