"""Collect the files of a release: ``python tools/package_release.py build/exe/cktsim.exe build/release``.

Writes the Windows zip, a copy of the one-file program, and the release notes
with their version and checksums filled in.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cktsim import __version__  # noqa: E402

# what PyInstaller puts inside cktsim.exe, besides Python itself
LIBRARIES = ("PySide6", "shiboken6", "numpy", "scipy", "pyqtgraph", "colorama", "pyinstaller")
QT_NOTE = """\
Qt and PySide6 (Copyright (C) The Qt Company Ltd. and other contributors) are
used here under the GNU GPL, version 3, whose text is in LICENSE.txt.
Their source code is at https://download.qt.io/official_releases/ and
https://code.qt.io/cgit/pyside/pyside-setup.git
"""


def third_party_licenses() -> str:
    parts = ["cktsim.exe contains the following software besides cktsim and schemcap.\n"]
    for name in LIBRARIES:
        dist = metadata.distribution(name)
        parts.append(f"{'=' * 78}\n{name} {dist.version}\n{'=' * 78}\n")
        texts = [f for f in dist.files or [] if f.suffix not in (".py", ".pyc")
                 and any(word in f.name.upper() for word in ("LICENSE", "COPYING"))]
        if name in ("PySide6", "shiboken6"):
            parts.append(QT_NOTE)
        elif not texts:
            raise SystemExit(f"{name} has no license file to include")
        for file in texts:
            parts.append(f"--- {file}\n\n{file.locate().read_text(encoding='utf-8', errors='replace')}\n")
    parts.append(f"{'=' * 78}\nPython {sys.version.split()[0]}\n{'=' * 78}\n")
    python = next((p for p in (Path(sys.base_prefix) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE") if p.exists()), None)
    parts.append(python.read_text(encoding="utf-8", errors="replace") if python
                 else "Python Software Foundation License: https://docs.python.org/3/license.html\n")
    return "\n".join(parts)


def main() -> int:
    exe, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    folder = f"cktsim-{__version__}"
    bundle = out / f"{folder}-windows.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(exe, f"{folder}/cktsim.exe")
        z.write(ROOT / "LICENSE", f"{folder}/LICENSE.txt")
        z.write(ROOT / "docs" / "user-guide.md", f"{folder}/user-guide.md")
        z.writestr(f"{folder}/THIRD-PARTY-LICENSES.txt", third_party_licenses())
        for file in sorted(f for f in (ROOT / "examples").iterdir() if f.suffix in (".schx", ".cir", ".s2p")):
            z.write(file, f"{folder}/examples/{file.name}")
    script = Path(shutil.copy(ROOT / "dist" / "cktsim_app.py", out / "cktsim_app.py"))
    sums = "\n".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}" for f in (bundle, script))
    notes = (ROOT / "docs" / "release-notes.md").read_text(encoding="utf-8").replace("VERSION", __version__, 1)
    (out / "notes.md").write_text(f"{notes}\nSHA-256:\n\n```\n{sums}\n```\n", encoding="utf-8")
    print(f"wrote {bundle}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
