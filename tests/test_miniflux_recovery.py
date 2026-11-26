
from subprocess import CompletedProcess
from urllib.parse import urlsplit

from veritas.execution import miniflux_recovery as recovery


def completed(stdout=b"", stderr=b"", returncode=0):
    return CompletedProcess(
        args=[],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def setup_docker(monkeypatch, *, state, probe):
    """Replace Docker calls with predictable test responses."""

    monkeypatch.setattr(
        recovery,
        "compose",
        lambda *args: b"container-123\n"
        if "ps" in args
        else b"",
    )

    def fake_command(args, **kwargs):
        if args[:2] == ["docker", "inspect"]:
            if "com.docker.compose.project" in args[3]:
                return completed(b"veritas-exp-test\n")
            return completed(state)

        if args[:2] == ["docker", "run"]:
            return probe

        raise AssertionError(f"Unexpected command: {args}")

    monkeypatch.setattr(recovery, "command", fake_command)
    monkeypatch.setattr(recovery.time, "sleep", lambda _: None)


def test_database_url_encodes_special_characters():
    url = recovery.application_database_url("abc@/:%def")

    parsed = urlsplit(url)

    assert parsed.hostname == "db"
    assert parsed.port == 5432
    assert parsed.password == "abc%40%2F%3A%25def"


def test_application_exits(monkeypatch):
    setup_docker(
        monkeypatch,
        state=b"exited 1\n",
        probe=completed(),
    )

    observation = recovery.verify_miniflux_readiness(
        "veritas-exp-test", {}, "password"
    )

    assert observation.status == "failed"
    assert observation.reason == "application_exited"
    assert observation.container_exit_code == 1


def test_application_becomes_ready(monkeypatch):
    setup_docker(
        monkeypatch,
        state=b"running 0\n",
        probe=completed(b"200"),
    )

    observation = recovery.verify_miniflux_readiness(
        "veritas-exp-test", {}, "password"
    )

    assert observation.status == "ready"
    assert observation.reason == "http_200"
    assert observation.http_status == 200


def test_probe_execution_failure(monkeypatch):
    setup_docker(
        monkeypatch,
        state=b"running 0\n",
        probe=completed(returncode=125),
    )

    observation = recovery.verify_miniflux_readiness(
        "veritas-exp-test", {}, "password"
    )

    assert observation.status == "indeterminate"
    assert observation.reason == "probe_execution_failed"
    assert observation.probe_exit_code == 125
