"""Read GitHub Actions run and step metadata through authenticated gh requests."""

import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from tqdm import tqdm

_FIELDS = ("path", "event", "id", "run_started_at", "updated_at", "head_sha")


def _get(endpoint, *, pages=False):
    command = ["gh", "api", "--method", "GET", endpoint]
    if pages:
        command.extend(["--paginate", "--slurp"])
    try:
        response = subprocess.run(
            command, capture_output=True, text=True, timeout=90, check=True
        )
        return json.loads(response.stdout)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{endpoint}: {error.stderr.strip() or error}") from error
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        raise RuntimeError(f"{endpoint}: {error}") from error


def _repositories(owner):
    login = owner.casefold()
    if _get(f"users/{owner}")["type"] == "Organization":
        routes = [f"orgs/{owner}/repos?type=all"]
    elif _get("user")["login"].casefold() == login:
        routes = ["user/repos?affiliation=owner"]
    else:
        routes = [f"users/{owner}/repos?type=owner", "user/repos?visibility=private"]
    return {
        repo["name"]: repo
        for route in routes
        for page in _get(f"{route}&per_page=100", pages=True)
        for repo in page
        if repo["owner"]["login"].casefold() == login
    }


def _recent(repo, since, samples, errors):
    endpoint = f"repos/{repo['full_name']}/actions/runs"
    pages = _get(
        f"{endpoint}?status=success&created=%3E%3D{quote(since)}&per_page=100",
        pages=True,
    )
    if pages and pages[0]["total_count"] > 1000:
        errors.append(f"{endpoint}: GitHub limits filtered results to 1000 runs")
    groups = defaultdict(dict)
    for page in pages:
        for run in page["workflow_runs"]:
            if run["conclusion"] != "success" or run["run_attempt"] != 1:
                continue
            event = run["event"]
            if event == "pull_request" or (
                event == "push" and run["head_branch"] == repo["default_branch"]
            ):
                groups[run["path"], event][run["id"]] = run
    return [
        {"repo": repo["name"], **{key: run[key] for key in _FIELDS}}
        for group in groups.values()
        for run in sorted(
            group.values(), key=lambda r: (r["run_started_at"], r["id"]), reverse=True
        )[:samples]
    ]


def collect(owner, since, samples):
    """Sample per workflow and event, recording failures alongside successful reads."""
    if samples < 1:
        raise ValueError("samples must be positive")
    try:
        repos = _repositories(owner)
    except RuntimeError as error:
        return {"repositories": 0, "errors": [str(error)], "runs": []}
    errors = []

    def select(repo):
        if repo.get("disabled"):
            errors.append(f"{repo['full_name']}: disabled")
            return []
        try:
            return _recent(repo, since, samples, errors)
        except RuntimeError as error:
            errors.append(str(error))
            return []

    def hydrate(run):
        name = repos[run["repo"]]["full_name"]
        endpoint = f"repos/{name}/actions/runs/{run['id']}/attempts/1/jobs?per_page=100"
        try:
            run["jobs"] = [
                job for page in _get(endpoint, pages=True) for job in page["jobs"]
            ]
        except RuntimeError as error:
            errors.append(str(error))
            return None
        return run

    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = tqdm(
            pool.map(select, repos.values()), total=len(repos), desc="Repositories"
        )
        selected = [run for group in groups for run in group]
        hydrated = tqdm(pool.map(hydrate, selected), total=len(selected), desc="Runs")
        runs = [run for run in hydrated if run is not None]
    return {"repositories": len(repos), "errors": sorted(errors), "runs": runs}
