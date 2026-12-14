"""MBPP+ execution. Adapted from the HumanEval harness (https://github.com/openai/human-eval, MIT; see NOTICE)."""
from __future__ import annotations

import contextlib
import faulthandler
import io
import multiprocessing
import os
import signal
import tempfile
from concurrent.futures import ThreadPoolExecutor

# The MBPP+ tests import numpy. It has to be loaded before the reliability guard removes the os functions that
# importing it needs, so the (forked) child processes inherit it from here.
import numpy  # noqa: F401
from tqdm import tqdm


class _Timeout(Exception):
    pass


def evaluate(tasks: dict[str, dict], solutions: dict[str, str], num_workers: int, timeout: float = 60.0) -> dict[str, bool]:
    def run(tid: str) -> bool:
        return check(f"{solutions[tid]}\n{tasks[tid]['test']}", timeout) == "passed"

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        outcomes = list(tqdm(pool.map(run, tasks), total=len(tasks), desc="Evaluating", unit="task"))
    return dict(zip(tasks, outcomes))


def check(program: str, timeout: float = 60.0) -> str:
    """Execute ``program`` in a child process; returns "passed", "timed out" or "failed: ..."."""
    with multiprocessing.Manager() as manager:
        result = manager.list()
        process = multiprocessing.get_context("fork").Process(target=_unsafe_execute, args=(program, result, timeout))
        process.start()
        process.join(timeout=timeout + 1)
        if process.is_alive():
            process.kill()
            process.join()
        return result[0] if len(result) else "timed out"


def _unsafe_execute(program: str, result, timeout: float) -> None:
    import shutil

    with tempfile.TemporaryDirectory() as workdir:
        # Needed by TemporaryDirectory's clean-up after the guard removed them.
        saved = shutil.rmtree, os.rmdir, os.chdir, os.unlink, os.getcwd
        cwd = os.getcwd()
        os.chdir(workdir)
        _reliability_guard()
        try:
            with _swallow_io(), _time_limit(timeout):
                exec(program, {})
            result.append("passed")
        except _Timeout:
            result.append("timed out")
        except BaseException as e:
            result.append(f"failed: {e}")
        shutil.rmtree, os.rmdir, os.chdir, os.unlink, os.getcwd = saved
        os.chdir(cwd)


@contextlib.contextmanager
def _time_limit(seconds: float):
    def handler(signum, frame):
        raise _Timeout

    signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


class _WriteOnlyIO(io.StringIO):
    def read(self, *args, **kwargs):
        raise OSError

    readline = readlines = read

    def readable(self, *args, **kwargs):
        return False


class _redirect_stdin(contextlib._RedirectStream):
    _stream = "stdin"


@contextlib.contextmanager
def _swallow_io():
    stream = _WriteOnlyIO()
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream), _redirect_stdin(stream):
        yield


def _reliability_guard() -> None:
    """Disable functions that could interfere with the evaluation. NOT a security sandbox."""
    import builtins
    import shutil
    import subprocess
    import sys

    faulthandler.disable()
    os.environ["OMP_NUM_THREADS"] = "1"

    builtins.exit = builtins.quit = builtins.help = None
    for name in (
        "kill system putenv remove removedirs rmdir fchdir setuid fork forkpty killpg rename renames truncate "
        "replace unlink fchmod fchown chmod chown chroot lchflags lchmod lchown getcwd chdir"
    ).split():
        setattr(os, name, None)
    shutil.rmtree = shutil.move = shutil.chown = None
    subprocess.Popen = None
    for name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[name] = None
