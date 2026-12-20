"""Exercise API request selection against paged GitHub metadata."""

import json
import subprocess

import pytest

from pyteastrainer.github import collect


def _repo(name, owner="Ada", **flags):
    return {
        "owner": {"login": owner},
        "name": name,
        "full_name": f"{owner}/{name}",
        "default_branch": "stable",
        **flags,
    }


def _run(number, **changes):
    return {
        "id": number,
        "event": "push",
        "path": "ci.yml",
        "run_started_at": f"2026-12-{number:02d}T00:00:00Z",
        "updated_at": f"2026-12-{number:02d}T00:02:00Z",
        "head_sha": str(number),
        "head_branch": "stable",
        "run_attempt": 1,
        "conclusion": "success",
        **changes,
    }


def _mock(monkeypatch, responses):
    def request(command, *, capture_output, text, timeout, check):
        assert command[:4] == ["gh", "api", "--method", "GET"]
        assert capture_output and text and timeout > 0 and check
        value = responses[command[4]]
        if isinstance(value, Exception):
            raise value
        assert command[5:] == (
            ["--paginate", "--slurp"] if isinstance(value, list) else []
        )
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(value))

    monkeypatch.setattr(subprocess, "run", request)


def test_first_attempts_across_pages(monkeypatch):
    jobs = [{"steps": [{"name": "test"}]}, {"steps": [{"name": "build"}]}]
    responses = {
        "user": {"login": "ada"},
        "users/Ada": {"type": "User"},
        "user/repos?affiliation=owner&per_page=100": [
            [_repo("secret", private=True, archived=True)],
            [_repo("old", disabled=True)],
        ],
        "repos/Ada/secret/actions/runs?status=success&created=%3E%3D2026-12-01&per_page=100": [
            {
                "total_count": 1001,
                "workflow_runs": [
                    _run(1),
                    _run(4, path="build.yml"),
                    _run(5, head_branch="other"),
                    _run(6, run_attempt=2),
                    _run(7, event="schedule"),
                    _run(8, conclusion="failure"),
                ],
            },
            {
                "workflow_runs": [
                    _run(2),
                    _run(3, event="pull_request", head_branch="other"),
                    _run(2),
                ]
            },
        ],
    }
    for number in (2, 3, 4):
        responses[
            f"repos/Ada/secret/actions/runs/{number}/attempts/1/jobs?per_page=100"
        ] = [{"jobs": [job]} for job in jobs]
    _mock(monkeypatch, responses)
    result = collect("Ada", "2026-12-01", 1)
    assert result["repositories"] == 2
    assert len(result["errors"]) == 2
    assert "disabled" in result["errors"][0]
    assert "1000" in result["errors"][1]
    assert sorted(run["id"] for run in result["runs"]) == [2, 3, 4]
    assert all(
        run["repo"] == "secret" and run["jobs"] == jobs for run in result["runs"]
    )


def test_other_users_private_repos_and_failures(monkeypatch):
    query = "actions/runs?status=success&created=%3E%3D2026-01-01&per_page=100"
    timeout = subprocess.TimeoutExpired("gh", 90)
    denied = subprocess.CalledProcessError(1, "gh", stderr="forbidden")
    _mock(
        monkeypatch,
        {
            "user": {"login": "other"},
            "users/Ada": {"type": "User"},
            "users/Ada/repos?type=owner&per_page=100": [[_repo("pub")]],
            "user/repos?visibility=private&per_page=100": [
                [_repo("outside", "other"), _repo("hidden")]
            ],
            f"repos/Ada/pub/{query}": timeout,
            f"repos/Ada/hidden/{query}": [
                {"total_count": 2, "workflow_runs": [_run(8), _run(9)]}
            ],
            "repos/Ada/hidden/actions/runs/8/attempts/1/jobs?per_page=100": denied,
            "repos/Ada/hidden/actions/runs/9/attempts/1/jobs?per_page=100": [
                {"jobs": [{"id": 10}]}
            ],
        },
    )
    result = collect("Ada", "2026-01-01", 2)
    assert result["repositories"] == 2
    assert len(result["errors"]) == 2
    assert "forbidden" in result["errors"][0]
    assert "timed out" in result["errors"][1]
    assert [run["id"] for run in result["runs"]] == [9]


def test_org_lookup(monkeypatch):
    _mock(
        monkeypatch,
        {
            "user": {"login": "other"},
            "users/Ada": {"type": "Organization"},
            "orgs/Ada/repos?type=all&per_page=100": FileNotFoundError("missing gh"),
        },
    )
    assert "missing gh" in collect("Ada", "2026-01-01", 3)["errors"][0]
    with pytest.raises(ValueError):
        collect("Ada", "2026-01-01", 0)
