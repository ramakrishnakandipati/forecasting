"""Console logging plus append-only JSONL event logs under output/logs/."""
import json
import logging
import sys
import threading
from datetime import datetime, timezone

from src.config import LOGS_DIR

_LOCK = threading.Lock()


def get_logger(name: str = "hdf") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(filename: str, event: str, **fields) -> None:
    """Append one JSON record to output/logs/<filename>."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event, **fields}
    with _LOCK, open(LOGS_DIR / filename, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=float) + "\n")


def read_events(filename: str, limit: int = 200) -> list[dict]:
    path = LOGS_DIR / filename
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a concurrent writer can leave a partial last line
    return out
