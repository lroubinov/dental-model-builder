"""Manage one on-demand GPU subprocess for an STL batch."""

from collections import deque
import json
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import monotonic

from .pipeline import ModelBuildError


class GpuWorkerUnavailable(RuntimeError):
    """The persistent worker stopped responding."""


class GpuBatchWorker:
    def __init__(self, cancelled):
        self.cancelled = cancelled
        self.process = None
        self.reader = None
        self.responses = Queue()
        self.log = deque(maxlen=6)
        self.disabled = False

    def _read(self, stream):
        marker = "DENTAL_RESULT "
        try:
            for line in stream:
                if line.startswith(marker):
                    self.responses.put(json.loads(line[len(marker):]))
                elif line.strip():
                    self.log.append(line.strip())
        except (OSError, ValueError) as error:
            self.log.append(str(error))
        finally:
            self.responses.put(None)

    def predict(self, command, env, timeout=1200):
        if self.cancelled():
            raise ModelBuildError("Batch cancelled.")
        if self.disabled:
            raise GpuWorkerUnavailable()
        try:
            if self.process is None:
                self.process = subprocess.Popen(
                    [*command[:2], "--serve"], env=env, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    encoding="utf-8", errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.reader = Thread(target=self._read, args=(self.process.stdout,), daemon=True)
                self.reader.start()
            self.process.stdin.write(json.dumps(command[2:]) + "\n")
            self.process.stdin.flush()
        except OSError as error:
            self.disabled = True
            self.close()
            raise GpuWorkerUnavailable(str(error)) from error

        deadline = monotonic() + timeout
        while monotonic() < deadline and not self.cancelled():
            try:
                response = self.responses.get(timeout=0.25)
            except Empty:
                continue
            if response is None:
                break
            if "error" in response:
                raise ModelBuildError(f"Tooth recognition failed on GPU.\n{response['error']}")
            return

        self.disabled = True
        self.close()
        if self.cancelled():
            raise ModelBuildError("Batch cancelled.")
        raise GpuWorkerUnavailable("\n".join(self.log) or "The persistent GPU worker stopped responding.")

    def close(self):
        if self.process is None:
            return
        process = self.process
        try:
            # No requests remain when a batch ends, and an in-flight request
            # must release its CUDA resources promptly on cancellation.
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
            if self.reader is not None:
                self.reader.join(timeout=5)
            process.stdout.close()
            self.process = None
