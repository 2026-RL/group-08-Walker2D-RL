"""
build_report.py - print report.html to the two-page PDF with an installed Edge or Chrome.

  python -B report/make_figures.py
  python -B report/build_report.py --out report/Group08_Walker2D_Report.pdf

Needs no extra Python package. An existing PDF is never overwritten.
"""

import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BROWSERS = (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(HERE, "Group08_Walker2D_Report.pdf"))
    parser.add_argument("--browser", help="path of an Edge or Chrome executable")
    args = parser.parse_args()
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        sys.exit(f"[error] {out} exists; choose another --out")
    browser = args.browser or next((b for b in BROWSERS if os.path.isfile(b)), None)
    if not browser:
        sys.exit("[error] No Edge or Chrome found; pass --browser")
    source = pathlib.Path(HERE, "report.html").as_uri()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([browser, "--headless", "--disable-gpu", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", f"--print-to-pdf={out}", source],
                       check=True, timeout=120, capture_output=True)
    with open(out, "rb") as f:
        pages = len(re.findall(rb"/Type\s*/Page\b", f.read()))
    print(f"{out}: {pages} pages")
    if pages != 2:
        sys.exit("[error] The report must be exactly 2 pages")


if __name__ == "__main__":
    main()
