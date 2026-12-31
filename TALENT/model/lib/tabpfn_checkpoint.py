"""Transport and staging checks for TabPFN and HyperFast PyTorch checkpoints."""

import pickle
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from torch.serialization import MAGIC_NUMBER, PROTOCOL_VERSION

from TALENT.benchmark.checkpoint import atomic_file

# Seconds per connection and per idle read, independent of checkpoint size.
CHECKPOINT_READ_TIMEOUT = 120
CHECKPOINT_TIMEOUT = (10, CHECKPOINT_READ_TIMEOUT)


# Legacy torch.save writes these two integers before the checkpoint payload.
# Compare their encoded bytes without unpickling anything from the file.
_LEGACY_HEADERS = tuple(
    pickle.dumps(MAGIC_NUMBER, protocol) + pickle.dumps(PROTOCOL_VERSION, protocol)
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
)


def checkpoint_available(path: Path) -> bool:
    """Check the serialization container, without loading the weights."""
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        header = stream.read(max(map(len, _LEGACY_HEADERS)) + 1)
        if not header.startswith(b"PK\x03\x04"):
            return any(header.startswith(prefix) and len(header) > len(prefix) for prefix in _LEGACY_HEADERS)
        try:
            with ZipFile(stream) as archive:
                return any(entry.filename.endswith("/data.pkl") and entry.file_size > 0
                           for entry in archive.infolist())
        except BadZipFile:
            return False


def save_checkpoint_response(path: Path, content: bytes, headers) -> None:
    size = headers.get("Content-Length")
    if isinstance(size, (str, int)) and not headers.get("Content-Encoding") and int(size) != len(content):
        raise OSError("Incomplete checkpoint response")
    mime = str(headers.get("Content-Type", "")).split(";", 1)[0].strip().lower()
    if mime.startswith("text/") or mime in ("application/json", "application/xml") or mime.endswith("+json"):
        raise OSError("Expected a binary checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(path) as tmp:
        tmp.write(content)
        tmp.flush()
        if not checkpoint_available(Path(tmp.name)):
            raise OSError("Invalid or incomplete PyTorch checkpoint")
