"""Start or reveal the local product without opening a terminal window."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path.home() / "venvs" / "national-grid" / "bin" / "python"
RUNTIME = PROJECT / ".runtime"
PORTS = range(8766, 8786)
#: Folders that are not loaded by the server, so a change in them needs no restart.
NOT_LOADED = {"build", "data", "tests", "docs", "scripts", "__pycache__"}
LOADED = {".py", ".html", ".css", ".js"}


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/v1/health", timeout=0.8
        ) as response:
            payload = json.loads(response.read())
        return response.status == 200 and payload.get("status") == "ok"
    except (OSError, ValueError, urllib.error.URLError):
        return False


def available(port: int) -> bool:
    with socket.socket() as probe:
        # As the server does, so a port that was only just closed counts as free.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def newest_change() -> float:
    """When a file the server loads was last changed."""
    newest = 0.0
    for folder, folders, names in os.walk(PROJECT):
        folders[:] = [name for name in folders
                      if name not in NOT_LOADED and not name.startswith(".")]
        for name in names:
            if Path(name).suffix in LOADED:
                newest = max(newest, os.stat(os.path.join(folder, name)).st_mtime)
    return newest


def outdated(port: int) -> int | None:
    """The process on this port, if this launcher started it before the last change.

    The server reads its pages once, when it starts, so it shows old ones until
    it is restarted. A server started by anything else is left alone.
    """
    record = RUNTIME / "server.pid"
    try:
        pid = int(record.read_text(encoding="utf-8"))
        if int((RUNTIME / "server.port").read_text(encoding="utf-8")) != port:
            return None
        if newest_change() <= record.stat().st_mtime:
            return None
    except (OSError, ValueError):
        return None
    command = subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                             capture_output=True, text=True, check=False).stdout
    return pid if f"app.serve --port {port}" in command else None


def stop(pid: int, port: int) -> bool:
    """Stop the server. A training run is its own process and carries on."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for _ in range(50):
        if not healthy(port) and available(port):
            return True
        time.sleep(0.1)
    return False


def reveal(port: int) -> None:
    subprocess.run(["open", f"http://localhost:{port}"], check=True)


def notify(message: str) -> None:
    escaped = message.replace('"', '\\"')
    subprocess.run([
        "osascript", "-e",
        f'display notification "{escaped}" with title "AI Energy"',
    ], check=False)


def main() -> int:
    # The browser keeps the jobs for each port, so a restart uses the same one.
    wanted = list(PORTS)
    for port in PORTS:
        if healthy(port):
            old = outdated(port)
            if old is not None and stop(old, port):
                wanted.insert(0, port)
                break
            reveal(port)
            return 0

    if not PYTHON.exists():
        notify(f"Python environment not found at {PYTHON}")
        return 1

    port = next((candidate for candidate in wanted if available(candidate)), None)
    if port is None:
        notify("No local port is available between 8766 and 8785")
        return 1

    RUNTIME.mkdir(parents=True, exist_ok=True)
    log_path = RUNTIME / "server.log"
    with log_path.open("ab", buffering=0) as log:
        process = subprocess.Popen(
            [str(PYTHON), "-m", "app.serve", "--port", str(port), "--no-open"],
            cwd=PROJECT,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (RUNTIME / "server.pid").write_text(str(process.pid), encoding="utf-8")
    (RUNTIME / "server.port").write_text(str(port), encoding="utf-8")

    for _ in range(100):
        if healthy(port):
            reveal(port)
            return 0
        if process.poll() is not None:
            break
        time.sleep(0.1)
    notify(f"The server did not start. See {log_path}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
