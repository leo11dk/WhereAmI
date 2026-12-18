"""Connect to services already running on the team's GPU machine."""
import atexit
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from urllib.parse import urlsplit

_lock = threading.Lock()
_tunnels = {}


def _close(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)


def forwarded_port(remote_port):
    """Share a private forward within this process. Never stop an existing session."""
    with _lock:
        if remote_port in _tunnels:
            process, port = _tunnels[remote_port]
            if process.poll() is None:
                return port
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        hosts = Path(__file__).with_name("team_gpu_known_hosts")
        command = [
            "ssh", "-N", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", f'UserKnownHostsFile="{hosts}"',
            "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=8",
            "-o", "ControlPath=none", "-o", "ServerAliveInterval=15",
            "-L", f"127.0.0.1:{port}:127.0.0.1:{remote_port}", "gpu-team14",
        ]
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 12
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.25):
                        pass
                except OSError:
                    time.sleep(.1)
                    continue
                if proc.poll() is None:
                    _tunnels[remote_port] = proc, port
                    atexit.register(_close, proc)
                    return port
            raise RuntimeError("Check gpu-team14 SSH access and the team GPU service")
        except BaseException:
            _close(proc)
            raise


def local_port(url, *, paths):
    """Only accept an explicit local forward, never a provider URL or redirect."""
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost")
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path.rstrip("/") not in paths
            or not parsed.port):
        raise ValueError("Use a loopback HTTP port forwarded to the team GPU")
    return parsed.port


def chat(payload, *, timeout, override=""):
    model = payload["model"].strip()
    if not model or "cloud" in model.lower() or "/" in model:
        raise ValueError("Select a locally installed Ollama model on the team GPU")
    if override:
        port = local_port(override, paths=("", "/api/chat", "/v1/chat/completions"))
    else:
        port = forwarded_port(11446)
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/api/chat", body=json.dumps(payload).encode(),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Team Ollama returned HTTP {response.status} for {model}")
        text = json.load(response)["message"]["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Empty model reply")
        return text
    except (OSError, HTTPException, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Check the team GPU Ollama service and model {model}") from exc
    finally:
        conn.close()
