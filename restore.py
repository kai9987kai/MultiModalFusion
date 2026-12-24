"""Run 'python restore.py' to recover the original ZIP and HTML offline."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

DIST = Path(__file__).resolve().parent / "dist"
ARCHIVE = DIST / "ObservatoryV5-Source.zip"
APP = DIST / "ObservatoryV5.html"
ZIP_HASH = "59bf1c2c9b4ee595c0238e4070e6e801e6fb18e7fd0228daaf3cde4069f189e7"
HTML_HASH = "9b6f6dd98f1cc4776a737d25463c9586a96931d83e10db0160f39b469de6e832"


def read_part(index, size):
    path = DIST / f"{ARCHIVE.name}.{index:03d}"
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or invalid {path.name}. Expected {size} bytes.")
    return path.read_bytes()


def restore():
    if DIST.is_symlink() or not DIST.is_dir():
        raise ValueError("Expected a local dist directory next to restore.py.")
    sizes = (8_000_000, 8_000_000, 8_000_000, 4_899_386)
    archive = b"".join(read_part(i, n) for i, n in enumerate(sizes, start=1))
    if sha256(archive).hexdigest() != ZIP_HASH:
        raise ValueError("Archive SHA-256 mismatch. Check the four parts.")
    with ZipFile(BytesIO(archive)) as source:
        html = source.read("ObservatoryV5/dist/ObservatoryV5.html")
    if sha256(html).hexdigest() != HTML_HASH:
        raise ValueError("HTML SHA-256 mismatch.")

    # Resolve conflicts for both outputs before creating either file.
    pending = []
    for path, data in ((ARCHIVE, archive), (APP, html)):
        if path.is_symlink() or (path.exists() and (
                not path.is_file() or path.stat().st_size != len(data)
                or path.read_bytes() != data)):
            raise ValueError(f"Move the existing {path.name} first. It differs from the release.")
        if not path.exists():
            pending.append((path, data))
    for path, data in pending:
        with path.open("xb") as output:
            try:
                output.write(data)
                output.flush()
            except OSError:
                output.close()
                path.unlink(missing_ok=True)
                raise
    print(f"Verified both files. Open {APP}")


if __name__ == "__main__":
    try:
        restore()
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        raise SystemExit(f"Restore failed. {error}") from None
