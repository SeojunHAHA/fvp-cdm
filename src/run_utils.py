import json
from datetime import datetime
from pathlib import Path
from typing import Any

from data.dataset import resolve_path


def make_run_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d/%H-%M-%S")


def log_event(message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def build_output_dir(
    base_dir: str,
    project_root: Path,
    timestamp: bool,
    run_stamp: str | None = None,
) -> tuple[Path, str]:
    stamp = run_stamp or make_run_stamp()
    output_dir = Path(resolve_path(base_dir, project_root))
    if timestamp:
        output_dir = output_dir / stamp
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, stamp


def write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
