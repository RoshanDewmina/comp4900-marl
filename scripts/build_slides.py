"""Build slides/index.html from slides/template.html by inlining the result data.

Data sources (all produced by scripts, never typed by hand):
  results/summary/slide_data.json        from scripts/analyze.py
  results/summary/reference_policies.json from scripts/reference_policies.py
  results/summary/pilot_selection.json   from scripts/pilot_select.py
  slides/headlines.json                  short slide titles written after reading the results

Usage: uv run python scripts/build_slides.py
"""

import json
from pathlib import Path

PLACEHOLDER = "/*__SLIDE_DATA__*/null"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    data = load_json(Path("results/summary/slide_data.json"))
    data["reference_policies"] = load_json(Path("results/summary/reference_policies.json"))
    data["headlines"] = load_json(Path("slides/headlines.json"))
    data["pilot_selection"] = load_json(Path("results/summary/pilot_selection.json"))
    template = Path("slides/template.html").read_text()
    assert template.count(PLACEHOLDER) == 1, "template must contain the data placeholder exactly once"
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    Path("slides/index.html").write_text(template.replace(PLACEHOLDER, payload))
    print(f"wrote slides/index.html ({len(payload):,} bytes of data)")


if __name__ == "__main__":
    main()
