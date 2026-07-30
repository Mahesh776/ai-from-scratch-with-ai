"""
Tiny Shakespeare dataset loader.

Downloads the ~1 MB concatenated Shakespeare text used in
Andrej Karpathy's "char-rnn" tutorial.  If the download fails
(for example on an air-gapped machine) we fall back to a small
embedded sample so the pipeline never breaks.
"""

import urllib.request
from pathlib import Path
from typing import Optional

# URL for the canonical Tiny Shakespeare dataset
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)

# ── Embedded fallback ─────────────────────────────────────────────────────
_FALLBACK_TEXT = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.
"""


def download_tiny_shakespeare(data_dir: Path | str) -> Path:
    """Download Tiny Shakespeare and return the path to the raw text file.

    Parameters
    ----------
    data_dir : Path | str
        Directory where the file should be stored.

    Returns
    -------
    Path
        Absolute path to ``input.txt``.

    Notes
    -----
    If the file already exists it is *not* re-downloaded.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    dest = data_dir / "input.txt"

    if dest.exists():
        print(f"[dataset] Found existing file at {dest} — skipping download.")
        return dest

    try:
        print(f"[dataset] Downloading Tiny Shakespeare from:\n  {SHAKESPEARE_URL}")
        urllib.request.urlretrieve(SHAKESPEARE_URL, dest)
        print(f"[dataset] Saved to {dest}")
    except Exception as exc:
        print(f"[dataset] Download failed ({exc}).  Using embedded fallback.")
        dest.write_text(_FALLBACK_TEXT, encoding="utf-8")

    return dest
