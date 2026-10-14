"""Render docs/proposal.md to docs/proposal.html and print it to docs/proposal.pdf with headless Chrome.

No LaTeX or pandoc needed: Python-Markdown for HTML, then the Chrome installed on the Windows host
(or a `chrome`/`chromium` on PATH) prints the PDF.

Usage: uv run python scripts/build_pdf.py [docs/proposal.md]
"""

import shutil
import subprocess
import sys
from pathlib import Path

import markdown

CSS = """
@page { size: Letter; margin: 2cm 2.1cm; }
body { font-family: "Palatino Linotype", Palatino, "Book Antiqua", Georgia, serif; font-size: 10.5pt;
       line-height: 1.45; color: #1f1b16; }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 6pt; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 1px solid #d8ccb8; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; }
p, li { margin: 4pt 0; }
table { border-collapse: collapse; margin: 6pt 0 8pt; font-family: "Segoe UI", Arial, sans-serif; font-size: 8.8pt; }
th, td { border-bottom: 1px solid #d8ccb8; padding: 3pt 7pt; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #8a8174; }
code { font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 8.8pt; background: #f3eee4; padding: 0 2pt; }
blockquote { margin: 8pt 0; padding: 4pt 10pt; border-left: 3px solid #a3401b; background: #faf5ec; }
img { max-width: 100%; }
"""

CHROME_CANDIDATES = [
    "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
    "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "chrome", "chromium", "chromium-browser", "google-chrome",
]


def find_chrome() -> str | None:
    for candidate in CHROME_CANDIDATES:
        if Path(candidate).exists() or shutil.which(candidate):
            return candidate
    return None


def to_browser_path(path: Path, chrome: str) -> str:
    if chrome.startswith("/mnt/"):
        return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()
    return str(path.resolve())


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/proposal.md")
    html_path, pdf_path = source.with_suffix(".html"), source.with_suffix(".pdf")
    body = markdown.markdown(source.read_text(), extensions=["tables", "sane_lists"])
    html_path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{source.stem}</title>"
                         f"<style>{CSS}</style></head><body>{body}</body></html>")
    chrome = find_chrome()
    if chrome is None:
        print(f"wrote {html_path}; no Chrome found, open it in a browser and print to PDF")
        return
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={to_browser_path(pdf_path, chrome)}", to_browser_path(html_path, chrome)],
                   check=True, capture_output=True, timeout=120)
    print(f"wrote {html_path} and {pdf_path}")


if __name__ == "__main__":
    main()
