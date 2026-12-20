"""Read bounded GitHub Actions log streams and retain only pytest timings."""

import os
import re
import selectors
import subprocess
from concurrent.futures import ThreadPoolExecutor
import time
from datetime import datetime

from tqdm import tqdm

_MAX_BYTES = 64 * 1024 * 1024
_TIMEOUT = 30
_MAX_LINE = 8192
_MAX_SUMMARIES = 256
_MAX_SLOW = 20
_STAMP = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}(?:\.[0-9]+)?Z) +(.*)")
_COLOR = re.compile(r"\x1b\[[0-9;]*m")
_BUILD = re.compile(r"^(?:#[0-9]+ +[0-9.]+ +|[a-zA-Z0-9._-]+ +\| +)")
_OUTCOME = (
    r"[0-9]{1,12} (?:passed|failed|skipped|deselected|xfailed|xpassed|"
    r"errors?|warnings?|rerun|subtests? passed)"
)
_SUMMARY = re.compile(
    rf"(?:no tests ran|{_OUTCOME}(?:, {_OUTCOME})*) in ([0-9]{{1,12}}(?:\.[0-9]+)?)s"
    r"(?: \([0-9:]+\))?"
)
_SLOW = re.compile(
    r"([0-9]{1,12}(?:\.[0-9]+)?)s +(setup|call|teardown) +"
    r"([\w./-]+\.py(?:::[\w.-]+)+)(?:\[.*\])?",
    re.ASCII,
)


def _lines(pipe, deadline):
    """Cap total bytes and discard oversized lines without buffering them."""
    pending = b""
    remaining = _MAX_BYTES
    with selectors.DefaultSelector() as selector:
        selector.register(pipe, selectors.EVENT_READ)
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or not selector.select(left):
                raise TimeoutError
            chunk = os.read(pipe.fileno(), 65536)
            remaining -= len(chunk)
            if remaining < 0:
                raise OverflowError
            if not chunk:
                if pending:
                    yield pending
                return
            parts = chunk.split(b"\n")
            for part in parts[:-1]:
                if pending is not None and len(pending) + len(part) <= _MAX_LINE:
                    yield pending + part
                pending = b""
            if pending is not None:
                pending = (
                    pending + parts[-1]
                    if len(pending) + len(parts[-1]) <= _MAX_LINE
                    else None
                )


def _timings(lines):
    slow = None
    observations = []
    for raw in lines:
        stamp = _STAMP.fullmatch(raw.decode("utf-8", errors="replace").strip())
        if not stamp:
            continue
        line = _BUILD.sub("", _COLOR.sub("", stamp[2])).strip(" =")
        if re.fullmatch(r"slowest (?:[0-9]+ )?durations", line):
            slow = []
        elif slow is not None and (row := _SLOW.fullmatch(line)):
            if len(slow) < _MAX_SLOW and len(row[3]) <= 512:
                slow.append(
                    {"seconds": float(row[1]), "phase": row[2], "nodeid": row[3]}
                )
        elif summary := _SUMMARY.fullmatch(line):
            try:
                datetime.fromisoformat(stamp[1])
            except ValueError:
                continue
            if len(observations) >= _MAX_SUMMARIES:
                raise OverflowError
            passed = re.search(r"(?:^|, )([0-9]+) passed(?:,| )", line)
            observations.append(
                {
                    "passed": int(passed[1]) if passed else 0,
                    "seconds": float(summary[1]),
                    "ended_at": stamp[1],
                    "slow": slow or [],
                }
            )
            slow = None
    return observations


def _read(endpoint):
    deadline = time.monotonic() + _TIMEOUT
    with subprocess.Popen(
        ["gh", "api", "--allow-escape-sequences", endpoint],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        try:
            observations = _timings(_lines(process.stdout, deadline))
            if process.wait(timeout=max(0, deadline - time.monotonic())):
                raise OSError
            return observations
        finally:
            if process.returncode is None:
                process.kill()


def collect_logs(owner, runs) -> list[str]:
    """Attach summaries to jobs. Errors contain only job identifiers and categories."""
    errors = []
    jobs = [(run["repo"], job) for run in runs for job in run["jobs"]]

    def read(pair):
        repo, job = pair
        job["pytest"] = []
        if not all(
            re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]*", part)
            for part in (owner, repo)
        ) or not re.fullmatch(r"[0-9]+", str(job.get("id"))):
            errors.append("Invalid job identifier")
            return
        identifier = f"{owner}/{repo}/actions/jobs/{job['id']}"
        try:
            job["pytest"] = _read(f"repos/{identifier}/logs")
        except (TimeoutError, subprocess.TimeoutExpired):
            errors.append(f"{identifier}: log timeout")
        except OverflowError:
            errors.append(f"{identifier}: log exceeds limit")
        except OSError:
            errors.append(f"{identifier}: log unavailable")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            tqdm(
                pool.map(read, jobs),
                total=len(jobs),
                desc="Reading job timings",
                unit="job",
            )
        )
    return sorted(errors)
