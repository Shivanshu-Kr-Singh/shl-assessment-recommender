"""Rebuild catalog.json from the official SHL product catalog JSON.

This script reads the raw shl_product_catalog.json (the authoritative source)
and converts it into the format expected by our app's Assessment model.

Key mapping:
  - link → url (exact URL from source, no modification)
  - keys → test_type (comma-joined category names)
  - job_levels → job_levels (array, kept as-is)
  - languages → languages (array, kept as-is)
  - duration → duration (string, kept as-is)
  - remote → remote_testing ("yes"/"no" → "Yes"/"No")
  - adaptive → adaptive ("yes"/"no" → "Yes"/"No")
  - description → description (kept as-is)
  - name → name (kept as-is)
"""

import json
import sys
from pathlib import Path


def convert_catalog(source_path: Path, output_path: Path) -> None:
    """Convert official SHL JSON to our app's catalog.json format."""
    with open(source_path, "r", encoding="utf-8") as f:
        content = f.read()
    # Handle invalid control characters (common in scraped JSON)
    raw_data = json.loads(content, strict=False)

    print(f"Source has {len(raw_data)} entries")

    catalog = []
    skipped = 0

    for item in raw_data:
        # Skip items without a valid link or name
        name = item.get("name", "").strip()
        link = item.get("link", "").strip()

        if not name or not link:
            skipped += 1
            continue

        # Skip items with non-ok status
        if item.get("status") != "ok":
            skipped += 1
            continue

        # Map keys array to comma-separated test_type string
        keys = item.get("keys", [])
        test_type = ", ".join(keys) if keys else "Unknown"

        # Map remote/adaptive from lowercase to capitalized
        remote_raw = item.get("remote", "no")
        adaptive_raw = item.get("adaptive", "no")
        remote_testing = "Yes" if remote_raw == "yes" else "No"
        adaptive = "Yes" if adaptive_raw == "yes" else "No"

        # Duration — keep as-is (string)
        duration = item.get("duration", "") or ""

        # Job levels — keep as array
        job_levels = item.get("job_levels", [])

        # Languages — keep as array
        languages = item.get("languages", [])

        # Description — keep as-is
        description = item.get("description", "") or ""

        catalog.append({
            "name": name,
            "url": link,  # EXACT URL from official source
            "test_type": test_type,
            "description": description,
            "duration": duration if duration else None,
            "remote_testing": remote_testing,
            "adaptive": adaptive,
            "job_levels": job_levels,
            "languages": languages,
        })

    # Save output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    print(f"Output: {len(catalog)} assessments written to {output_path}")
    print(f"Skipped: {skipped} entries (no name/link or non-ok status)")


if __name__ == "__main__":
    # Default paths
    project_root = Path(__file__).parent.parent
    source = project_root.parent / "shl_product_catalog.json"
    output = project_root / "app" / "catalog" / "data" / "catalog.json"

    # Allow override via CLI args
    if len(sys.argv) > 1:
        source = Path(sys.argv[1])
    if len(sys.argv) > 2:
        output = Path(sys.argv[2])

    if not source.exists():
        print(f"ERROR: Source file not found: {source}")
        sys.exit(1)

    convert_catalog(source, output)
    print("Done.")
