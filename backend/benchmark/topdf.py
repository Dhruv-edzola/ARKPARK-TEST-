"""
HTML → PDF via a headless Chromium browser's print pipeline.

Chosen over a document library because the report is already HTML with inline SVG:
reusing it means the print document and the on-screen document cannot drift, and
``@page``/``break-inside`` give proper pagination control. Edge and Chrome are both
Chromium and both accept ``--print-to-pdf``.

**A unique ``--user-data-dir`` per invocation is mandatory, not hygiene.** Without it a
second invocation delegates to an already-running browser instance, exits 0, and writes
nothing at all — a silent no-op that looks like success. This was hit during
development; the profile directory is what prevents it.
"""

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

# Ordered by preference; the first that exists wins.
_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/usr/bin/microsoft-edge",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


class PdfError(RuntimeError):
    """Raised when no browser is available or the conversion produces nothing."""


def find_browser() -> str | None:
    """Locate a Chromium-family browser, or None."""
    for env_var in ("BENCH_PDF_BROWSER", "CHROME_PATH"):
        p = os.getenv(env_var)
        if p and Path(p).exists():
            return p
    for name in ("msedge", "chrome", "chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    for path in _CANDIDATES:
        if Path(path).exists():
            return path
    return None


def _wait_for_stable(path: Path, *, min_bytes: int = 1024,
                     settle: float = 0.4, limit: float = 30.0) -> bool:
    """Wait until ``path`` exists, exceeds ``min_bytes``, and stops growing."""
    import time

    deadline = time.monotonic() + limit
    last = -1
    while time.monotonic() < deadline:
        if path.exists():
            size = path.stat().st_size
            if size >= min_bytes and size == last:
                return True
            last = size
        time.sleep(settle)
    return path.exists() and path.stat().st_size >= min_bytes


def html_to_pdf(html_path, pdf_path, *, timeout: int = 180,
                browser: str | None = None) -> str:
    """Convert ``html_path`` to ``pdf_path``. Returns the PDF path.

    Raises PdfError rather than returning quietly if the browser is missing or produced
    no output, so a run cannot report a PDF it did not create.
    """
    html_path, pdf_path = Path(html_path).resolve(), Path(pdf_path).resolve()
    if not html_path.exists():
        raise PdfError(f"{html_path} does not exist")
    exe = browser or find_browser()
    if not exe:
        raise PdfError(
            "No Chromium-family browser found for PDF conversion. Install Edge or "
            "Chrome, or set BENCH_PDF_BROWSER to its executable. The HTML report at "
            f"{html_path} is complete and can be printed to PDF manually."
        )

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if pdf_path.exists():
        pdf_path.unlink()

    # A throwaway profile per invocation — see the module docstring.
    with tempfile.TemporaryDirectory(prefix="bench-pdf-") as profile:
        cmd = [
            exe, "--headless=new", "--disable-gpu", "--no-sandbox",
            "--no-first-run", "--no-default-browser-check",
            f"--user-data-dir={profile}",
            "--virtual-time-budget=20000",       # let inline SVG and fonts settle
            "--print-to-pdf-no-header",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        logger.info("Rendering PDF via %s", Path(exe).name)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    # The launcher process exits before the PDF is finished being written, so checking
    # the file immediately reports a missing or truncated result on a run that actually
    # succeeded. Wait for the size to appear and then stop growing.
    if not _wait_for_stable(pdf_path):
        raise PdfError(
            f"PDF conversion produced no usable output (exit {proc.returncode}).\n"
            f"{(proc.stderr or '')[-1200:]}"
        )
    logger.info("Wrote %s (%.1f MB)", pdf_path, pdf_path.stat().st_size / 1e6)
    return str(pdf_path)


def page_count(pdf_path) -> int | None:
    """Count pages by scanning for page objects. Good enough to sanity-check a build."""
    try:
        data = Path(pdf_path).read_bytes()
    except OSError:
        return None
    n = data.count(b"/Type /Page") - data.count(b"/Type /Pages")
    if n <= 0:
        n = data.count(b"/Type/Page") - data.count(b"/Type/Pages")
    return n if n > 0 else None
