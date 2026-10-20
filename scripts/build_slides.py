"""Build slides/index.html from slides/template.html by inlining the result data.

Data sources (all produced by scripts, never typed by hand):
  results/summary/slide_data.json        from scripts/analyze.py
  results/summary/reference_policies.json from scripts/reference_policies.py
  results/summary/pilot_selection.json   from scripts/pilot_select.py
  slides/headlines.json                  short slide titles written after reading the results
                                         (slides/defence-headlines.json for the defence deck)

Usage: uv run python scripts/build_slides.py            # proposal deck: template.html -> index.html
       uv run python scripts/build_slides.py defence    # final defence: defence-template.html -> defence.html
"""

import json
import sys
from pathlib import Path

PLACEHOLDER = "/*__SLIDE_DATA__*/null"
DECKS = {
    "proposal": ("slides/template.html", "slides/headlines.json", "slides/index.html"),
    "defence": ("slides/defence-template.html", "slides/defence-headlines.json", "slides/defence.html"),
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    template_path, headlines_path, out_path = DECKS[sys.argv[1] if len(sys.argv) > 1 else "proposal"]
    data = load_json(Path("results/summary/slide_data.json"))
    data["reference_policies"] = load_json(Path("results/summary/reference_policies.json"))
    data["headlines"] = load_json(Path(headlines_path))
    data["pilot_selection"] = load_json(Path("results/summary/pilot_selection.json"))
    template = Path(template_path).read_text()
    assert template.count(PLACEHOLDER) == 1, "template must contain the data placeholder exactly once"
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    Path(out_path).write_text(template.replace(PLACEHOLDER, payload))
    print(f"wrote {out_path} ({len(payload):,} bytes of data)")


if __name__ == "__main__":
    main()
