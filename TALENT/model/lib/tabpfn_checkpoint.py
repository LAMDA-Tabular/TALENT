"""Transport and staging checks shared by the two bundled TabPFN loaders."""

from pathlib import Path
from zipfile import is_zipfile

from TALENT.benchmark.checkpoint import atomic_file


def checkpoint_available(path: Path) -> bool:
    # PyTorch also supports legacy non-ZIP checkpoints. Reject short headers
    # and incomplete ZIPs without deserializing the contents.
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        header = stream.read(4)
        return len(header) == 4 and (header != b"PK\x03\x04" or is_zipfile(stream))


def save_checkpoint_response(path: Path, content: bytes, headers) -> None:
    size = headers.get("Content-Length")
    if isinstance(size, (str, int)) and not headers.get("Content-Encoding") and int(size) != len(content):
        raise OSError("Incomplete checkpoint response")
    if str(headers.get("Content-Type", "")).lower().startswith("text/html"):
        raise OSError("Expected a binary checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path) as tmp:
        tmp.write(content)
        tmp.flush()
        if not checkpoint_available(Path(tmp.name)):
            raise OSError("Incomplete checkpoint")
