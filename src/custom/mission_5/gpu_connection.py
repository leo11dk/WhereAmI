"""One SSH session per Panda mission. No background service or local listening port."""

import os
from pathlib import Path
import select
import shlex
import signal
import subprocess
import time

import numpy as np

from .gpu_worker import READY, REQUEST


def ssh_command():
    worker = Path(__file__).with_name("gpu_worker.py").read_text(encoding="utf-8")
    remote = (
        'set -e; case "$HOME" in */gpu-share/teams/team14) cd "$HOME/assignment10" ;; '
        '*/irteam) cd "$HOME/gpu-share/teams/team14/assignment10" ;; '
        '*) echo "Expected the Team 14 SSH home" >&2; exit 2 ;; esac; '
        'case "$(pwd -P)" in */gpu-share/teams/team14/assignment10) ;; *) exit 2 ;; esac; '
        'export HF_LEROBOT_HOME="$PWD/lerobot" OPENPI_DATA_HOME="$PWD/openpi-cache" '
        "XLA_PYTHON_CLIENT_PREALLOCATE=false; "
        "cd src/openpi; exec .venv/bin/python -u -c " + shlex.quote(worker)
    )
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
            "gpu-team14", remote]


def wait_fd(stream, deadline, writing=False):
    delay = deadline - time.monotonic()
    if delay <= 0:
        raise TimeoutError("GPU deadline expired")
    reads, writes, _ = select.select([] if writing else [stream],
                                     [stream] if writing else [], [], delay)
    if not (reads or writes):
        raise TimeoutError("No response from Team 14 GPU before deadline")


class GpuPolicy:
    def __init__(self):
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            ssh_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            bufsize=0, start_new_session=True,
        )
        try:
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
            # Some clusters print an SSH banner. Discard only startup text.
            deadline = time.monotonic() + 150.
            response = bytearray()
            while not response.endswith(READY):
                response += self._read(1, deadline)
                if len(response) > 8192:
                    raise RuntimeError("Unexpected SSH startup response")
            return self
        except BaseException:
            self.close()
            raise

    def _read(self, size, deadline):
        stream = self.process.stdout
        result = bytearray()
        while len(result) < size:
            wait_fd(stream, deadline)
            try:
                block = os.read(stream.fileno(), size - len(result))
            except BlockingIOError:
                continue
            if not block:
                raise ConnectionError("GPU worker exited. See the preceding SSH or OpenPI diagnostics.")
            result.extend(block)
        return result

    def infer(self, observation, deadline):
        desk, wrist, state = observation
        for image in (desk, wrist):
            if image.shape != (256, 256, 3) or image.dtype != np.uint8:
                raise ValueError("Expected two 256x256 RGB frames")
        state = np.asarray(state, dtype="<f4")
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("Expected eight finite Panda state values")
        data = memoryview(desk.tobytes() + wrist.tobytes() + state.tobytes())
        if len(data) != REQUEST:
            raise ValueError("Invalid policy request size")
        stream = self.process.stdin
        while data:
            wait_fd(stream, deadline, writing=True)
            try:
                n = os.write(stream.fileno(), data)
            except BlockingIOError:
                continue
            if n <= 0:
                raise ConnectionError("Could not send observation")
            data = data[n:]
        result = np.frombuffer(self._read(10 * 7 * 8, deadline), "<f8").reshape(10, 7)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite policy output")
        return result

    def close(self):
        proc, self.process = self.process, None
        if proc is None:
            return
        proc.stdin.close()
        proc.stdout.close()
        # EOF allows the remote worker to release its model and exit.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                proc.wait(timeout=3.)
                return
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    pass
        proc.wait(timeout=2.)

    def __exit__(self, *exc):
        self.close()
