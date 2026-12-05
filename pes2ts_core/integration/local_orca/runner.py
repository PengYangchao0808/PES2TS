"""Local ORCA executor -- the ONLY module allowed to launch the ORCA binary.

Two argv-only launchers (never ``shell=True``) behind one small abstraction:

* :class:`NativeLauncher` (``sys.platform == "linux"``): ``Popen([orca, inp],
  start_new_session=True)``; on timeout/cancel the whole process group is
  killed with ``os.killpg(pgid, SIGKILL)``.
* :class:`WslLauncher` (Windows host): ``Popen(["wsl", "-d", "Ubuntu", "--",
  "bash", "-c", <script>])``; the script ``cd``s into a private scratch dir in
  the WSL filesystem (``<scratch root>/<request>/``, tmpfs), starts ORCA under
  ``setsid`` (``job.pgid`` holds the process-group id) and writes ``job.exit``.
  On timeout the group is killed with ``wsl -d Ubuntu -- kill -KILL -- -<pgid>``
  and ``pgrep -g <pgid>`` verifies that nothing is left over.

Hard rules for both: ``OMP/MKL/OPENBLAS/NUMEXPR/ORCA_NUM_THREADS=1``; one thread;
per-step private scratch dir (never ``/mnt/e``); results are fetched, parsed
and the scratch dir deleted immediately.  CPU time comes from
``/usr/bin/time -f "%U %S"`` (user+sys) when available, else ``None``.
A bounded semaphore (``max_workers``) decouples QC concurrency from the
rollout batch size.  Exit code 0 is never interpreted as success here.
"""

from __future__ import annotations

import io
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

from pes2ts_core.integration.local_orca.request_builder import (
    JOB_BASENAME,
    RESULT_FILES,
    THREAD_ENV,
)

ORCA_PATH: Final[str] = "/opt/orca_6_1_1/orca"
WSL_DISTRO: Final[str] = "Ubuntu"
#: Per-step tmpfs scratch (owner ruling 2026-12-05: ``/dev/shm/pes2ts_v7_scratch``); the
#: environment may override the root (``PES2TS_ORCA_SCRATCH_ROOT``).  Each request
#: gets a private sub-directory that is deleted right after its results are fetched.
SCRATCH_ROOT: Final[str] = "/dev/shm/pes2ts_v7_scratch"
WSL_SCRATCH_ROOT: Final[str] = os.environ.get("PES2TS_ORCA_SCRATCH_ROOT", SCRATCH_ROOT)
NATIVE_SCRATCH_ROOT: Final[str] = os.environ.get("PES2TS_ORCA_SCRATCH_ROOT", SCRATCH_ROOT)
TIME_BIN: Final[str] = "/usr/bin/time"

#: Inner script run under ``setsid``; ``{time}``, ``{orca}``, ``{job}`` substituted.
#: ``job.pgid`` (written by the session leader) *is* the process-group id;
#: ``job.exit`` holds ORCA's own exit code (the time wrapper passes it through).
_INNER: Final[str] = (
    "echo $$ > {job}.pgid; "
    "{time}{orca} {job}.inp > {job}.out 2>&1; "
    "echo $? > {job}.exit"
)
#: Outer script executed by ``bash -c``; threads pinned to 1 for the whole tree.
#: ``setsid -w`` waits for the new session even when ``setsid`` itself forks
#: (process-group-leader case), so the scratch dir is never removed under a
#: running job.
_OUTER: Final[str] = (
    "set -u; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 "    "ORCA_NUM_THREADS=1; "
    "cd {dir} || exit 97; "
    "setsid -w bash -c '{inner}'"
)


@dataclass(frozen=True, slots=True)
class RawRun:
    exit_code: int | None
    stdout: str
    files: dict[str, bytes]
    wall_seconds: float
    cpu_seconds: float | None
    timed_out: bool
    leftover_processes: bool
    error: dict[str, str] | None


class Launcher(Protocol):
    name: str

    def available(self) -> bool: ...

    def run(self, scratch_name: str, inp_text: str, *, timeout_s: float) -> RawRun: ...


def _time_wrapper(time_ok: bool, job: str) -> str:
    # double quotes: the inner script is itself wrapped in single quotes
    return f'{TIME_BIN} -f "%U %S" -o {job}.cpu ' if time_ok else ""


def _parse_cpu(raw: bytes | None) -> float | None:
    if not raw:
        return None
    try:
        user, sys_ = (float(v) for v in raw.decode("utf-8", "replace").split()[-2:])
        return user + sys_
    except (ValueError, IndexError):
        return None


def _launch_error(stage: str, code: str, detail: str) -> dict[str, str]:
    return {"stage": stage, "code": code, "detail": detail, "source": "runner"}


class NativeLauncher:
    """Direct POSIX launch of the ORCA binary (Linux hosts)."""

    name = "native"

    def __init__(self, *, orca_path: str = ORCA_PATH, scratch_root: str = NATIVE_SCRATCH_ROOT,
                 time_path: str = TIME_BIN) -> None:
        self.orca_path = orca_path
        self.scratch_root = scratch_root
        self.time_path = time_path

    def available(self) -> bool:
        return sys.platform.startswith("linux") and os.path.exists(self.orca_path)

    def run(self, scratch_name: str, inp_text: str, *, timeout_s: float) -> RawRun:
        scratch = Path(self.scratch_root) / scratch_name
        scratch.mkdir(parents=True, exist_ok=True)
        (scratch / f"{JOB_BASENAME}.inp").write_text(inp_text, encoding="utf-8")
        env = {**os.environ, **THREAD_ENV}
        time_ok = bool(self.time_path) and os.path.exists(self.time_path)
        argv = ([self.time_path, "-f", "%U %S", "-o", f"{JOB_BASENAME}.cpu"] if time_ok else []) \
            + [self.orca_path, f"{JOB_BASENAME}.inp"]
        t0, timed_out, leftover = time.monotonic(), False, False
        proc = subprocess.Popen(
            argv, cwd=str(scratch), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill_group(proc)
            out, _ = proc.communicate()
            leftover = self._group_alive(proc)
        files = {n: (scratch / n).read_bytes() for n in RESULT_FILES if (scratch / n).exists()}
        shutil.rmtree(scratch, ignore_errors=True)
        error = _launch_error("launch", "TIMEOUT", "wall budget exceeded") if timed_out else None
        return RawRun(proc.returncode, out or "", files, time.monotonic() - t0,
                      _parse_cpu(files.get(f"{JOB_BASENAME}.cpu")), timed_out, leftover, error)

    @staticmethod
    def _kill_group(proc: subprocess.Popen) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()

    @staticmethod
    def _group_alive(proc: subprocess.Popen) -> bool:
        try:
            os.killpg(os.getpgid(proc.pid), 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False


class WslLauncher:
    """ORCA inside WSL (distro ``Ubuntu``) driven from a Windows host."""

    name = "wsl"

    def __init__(self, *, wsl_exe: str = "wsl", distro: str = WSL_DISTRO, orca_path: str = ORCA_PATH,
                 scratch_root: str = WSL_SCRATCH_ROOT, time_path: str = TIME_BIN) -> None:
        self.wsl_exe, self.distro, self.orca_path = wsl_exe, distro, orca_path
        self.scratch_root, self.time_path = scratch_root, time_path
        self._time_ok = False

    def available(self) -> bool:
        if not sys.platform.startswith("win"):
            return False
        for attempt in range(2):  # a cold WSL instance may fail the first wsl.exe call
            try:
                probe = self._wsl(["bash", "-c", f"test -x {self.orca_path} && echo ok; "
                                                f"test -x {self.time_path} && echo time"])
            except (OSError, subprocess.TimeoutExpired):
                if attempt:
                    return False
                continue
            out = probe.stdout.decode("utf-8", "replace").split()
            self._time_ok = "time" in out
            if probe.returncode == 0 and "ok" in out:
                return True
        return False

    def _wsl(self, args: list[str], *, input_bytes: bytes | None = None,
             timeout_s: float = 60.0) -> subprocess.CompletedProcess[bytes]:
        argv = [self.wsl_exe, "-d", self.distro, "--", *args]
        return subprocess.run(
            argv, input=input_bytes, capture_output=True, timeout=timeout_s, check=False)

    def _dir(self, scratch_name: str) -> str:
        return f"{self.scratch_root}/{scratch_name}"

    def run(self, scratch_name: str, inp_text: str, *, timeout_s: float) -> RawRun:
        d, job = self._dir(scratch_name), JOB_BASENAME
        self._wsl(["bash", "-c", f"mkdir -p {d}"], input_bytes=b"")
        self._wsl(["bash", "-c", f"cat > {d}/{job}.inp"], input_bytes=inp_text.encode("utf-8"))
        inner = _INNER.format(job=job, orca=self.orca_path, time=_time_wrapper(self._time_ok, job))
        script = _OUTER.format(dir=d, job=job, inner=inner)
        env = {**os.environ, **THREAD_ENV}
        t0, timed_out, leftover = time.monotonic(), False, False
        proc = subprocess.Popen(
            [self.wsl_exe, "-d", self.distro, "--", "bash", "-c", script], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            leftover = self._kill_group(d, proc)
            out, _ = proc.communicate()
        files = self._fetch(d)
        self._wsl(["rm", "-rf", d])
        error = _launch_error("launch", "TIMEOUT", "wall budget exceeded") if timed_out else None
        if leftover:
            base = error or _launch_error("launch", "KILL_UNVERIFIED", "no pgid recorded for the job")
            error = {**base, "detail": base["detail"] + "; processes may remain in the job group"}
        return RawRun(proc.returncode, out.decode("utf-8", "replace"), files, time.monotonic() - t0,
                      _parse_cpu(files.get(f"{job}.cpu")), timed_out, leftover, error)

    def _kill_group(self, d: str, proc: subprocess.Popen) -> bool:
        """SIGKILL the job's process group inside WSL; True if anything may survive."""
        pgid = self._wsl(["cat", f"{d}/{JOB_BASENAME}.pgid"]).stdout.decode("utf-8", "replace").strip()
        if pgid.isdigit():
            self._wsl(["kill", "-KILL", "--", f"-{pgid}"])
        proc.kill()
        if not pgid.isdigit():
            return True  # cannot verify -> report conservatively
        return bool(self._wsl(["pgrep", "-g", pgid]).stdout.strip())

    def _fetch(self, d: str) -> dict[str, bytes]:
        names = list(RESULT_FILES)
        packed = self._wsl(["tar", "-C", d, "--ignore-failed-read", "-cf", "-", *names]).stdout
        files: dict[str, bytes] = {}
        try:
            with tarfile.open(fileobj=io.BytesIO(packed), mode="r|") as tar:
                for member in tar:
                    if member.isfile():
                        files[Path(member.name).name] = tar.extractfile(member).read()  # type: ignore[union-attr]
        except tarfile.TarError:
            return files
        return files


@dataclass
class OrcaSemaphore:
    """Bounded QC concurrency (``max_workers``), decoupled from the rollout batch size."""

    max_workers: int = 4
    _sem: threading.BoundedSemaphore = field(init=False)

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self._sem = threading.BoundedSemaphore(self.max_workers)

    def __enter__(self) -> "OrcaSemaphore":
        self._sem.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self._sem.release()


def default_launcher() -> Launcher:
    """Pick the launcher for this host (WSL on Windows, native on Linux)."""
    return WslLauncher() if sys.platform.startswith("win") else NativeLauncher()


def launch_summary(run: RawRun) -> dict[str, Any]:
    return {"exit_code": run.exit_code, "wall_seconds": run.wall_seconds,
            "cpu_seconds": run.cpu_seconds, "timed_out": run.timed_out,
            "leftover_processes": run.leftover_processes, "files": sorted(run.files)}


__all__ = [
    "NATIVE_SCRATCH_ROOT",
    "ORCA_PATH",
    "RESULT_FILES",
    "SCRATCH_ROOT",
    "THREAD_ENV",
    "WSL_DISTRO",
    "WSL_SCRATCH_ROOT",
    "Launcher",
    "NativeLauncher",
    "OrcaSemaphore",
    "RawRun",
    "WslLauncher",
    "default_launcher",
    "launch_summary",
]
