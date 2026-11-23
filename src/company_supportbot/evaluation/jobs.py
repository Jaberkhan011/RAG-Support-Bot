"""Tiny single-slot background job runner for long eval tasks."""

import threading
import time
import traceback
from typing import Callable

_lock = threading.Lock()

_state = {
    "running": False,
    "kind": None,       # "run" | "retrieval"
    "phase": "idle",
    "done": 0,
    "total": 0,
    "error": None,
    "started_at": None,
    "finished_at": None,
}


def snapshot() -> dict:
    with _lock:
        return dict(_state)


def start(kind: str, target: Callable) -> None:
    """Run target(progress) in a thread. Raises RuntimeError if one is running."""
    with _lock:
        if _state["running"]:
            raise RuntimeError(f"A '{_state['kind']}' job is already running.")
        _state.update(
            running=True, kind=kind, phase="starting", done=0, total=0,
            error=None, started_at=time.time(), finished_at=None,
        )

    def progress(done: int, total: int, phase: str) -> None:
        with _lock:
            _state.update(done=done, total=total, phase=phase)

    def worker():
        try:
            target(progress)
            with _lock:
                _state["phase"] = "finished"
        except Exception as exc:
            traceback.print_exc()
            with _lock:
                _state["error"] = str(exc)
                _state["phase"] = "failed"
        finally:
            with _lock:
                _state["running"] = False
                _state["finished_at"] = time.time()

    threading.Thread(target=worker, daemon=True).start()
