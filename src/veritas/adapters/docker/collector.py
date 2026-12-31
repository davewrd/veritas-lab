"""AI Engineering: Trusted operational tool execution.

Collects bounded Docker observations from explicitly authorised
container identities.

Docker commands are constructed by trusted application code,
never supplied directly by the investigator.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector
from time import monotonic

COMMAND_TIMEOUT_SECONDS = 5
MAX_OUTPUT_BYTES = 65_536


class DockerObservationError(RuntimeError):
    """A trusted Docker observation could not be completed."""


@dataclass(frozen=True)
class DockerServiceBinding:
    """Trusted identity of an authorised operational resource."""

    service: str
    project: str
    container_id: str
    image: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.container_id):
            raise ValueError("Full Docker container identity is required")


_STATE_FORMAT = (
    '{"id":{{json .Id}},'
    '"service":{{json (index .Config.Labels "com.docker.compose.service")}},'
    '"project":{{json (index .Config.Labels "com.docker.compose.project")}},'
    '"image":{{json .Config.Image}},'
    '"status":{{json .State.Status}},'
    '"health":{{with index .State "Health"}}'
    "{{json .Status}}{{else}}null{{end}}}"
)


class DockerCollector:
    """Bounded read-only access to a local Docker environment."""

    def __init__(
        self,
        *,
        socket_path: Path,
    ) -> None:
        executable = shutil.which("docker")

        if executable is None:
            raise ValueError("Docker executable is unavailable")

        if not socket_path.is_absolute() or not socket_path.is_socket():
            raise ValueError("A local Docker socket is required")

        self._executable = str(Path(executable).resolve())
        self._host = f"unix://{socket_path}"

    def inspect_service(
        self,
        *,
        binding: DockerServiceBinding,
        include_state: bool,
        include_processes: bool,
        process_signatures: Mapping[str, re.Pattern[str]] | None = None,
    ) -> dict:
        """Collect selected observations of an authorised service."""

        payload = self._inspect_identity(binding)

        observations = {}

        if include_state:
            observations["state"] = {
                "status": payload["status"],
                "health": payload["health"],
                "image": payload["image"],
            }

        if include_processes:
            observations["processes"] = self._run(
                "container",
                "top",
                binding.container_id,
                "-eo",
                "pid,ppid,comm",
            )
            if process_signatures:
                observations["process_signature_matches"] = self._count_processes(
                    binding, process_signatures
                )

        return observations

    def _count_processes(
        self,
        binding: DockerServiceBinding,
        signatures: Mapping[str, re.Pattern[str]],
    ) -> dict[str, int]:
        """Match trusted signatures without returning process arguments."""

        output = self._run("container", "top", binding.container_id, "-eo", "pid,args")
        lines = output.splitlines()
        # A header alone cannot establish that the consumer is absent.
        if len(lines) < 2 or lines[0].split() != ["PID", "COMMAND"]:
            raise DockerObservationError("Invalid Docker process listing")

        counts = dict.fromkeys(signatures, 0)
        for line in lines[1:]:
            fields = line.split(maxsplit=1)
            if len(fields) != 2 or not fields[0].isdigit():
                raise DockerObservationError("Invalid Docker process listing")
            for name, signature in signatures.items():
                if signature.match(fields[1]):
                    counts[name] += 1

        return counts

    def bind_service(
        self,
        *,
        project: str,
        service: str,
    ) -> DockerServiceBinding | None:
        """Resolve one Compose service to a full local container identity."""

        matches = self._run(
            "container",
            "ls",
            "--all",
            "--quiet",
            "--no-trunc",
            "--filter",
            f"label=com.docker.compose.project={project}",
            "--filter",
            f"label=com.docker.compose.service={service}",
            "--filter",
            "label=com.docker.compose.oneoff=False",
        ).splitlines()

        if not matches:
            return None

        if len(matches) != 1 or not re.fullmatch(r"[0-9a-f]{64}", matches[0]):
            raise DockerObservationError(
                f"Cannot bind a unique container for {service}"
            )

        container_id = matches[0]
        payload = self._inspect_container(container_id)
        if (
            payload.get("id") != container_id
            or payload.get("project") != project
            or payload.get("service") != service
            or not isinstance(payload.get("image"), str)
        ):
            raise DockerObservationError(
                "Docker resource identity does not match service"
            )

        return DockerServiceBinding(service, project, container_id, payload["image"])

    def read_logs(self, *, binding: DockerServiceBinding, tail: int) -> str:
        """Read timestamped recent logs from an authorised container."""

        self._inspect_identity(binding)
        return self._run(
            "container",
            "logs",
            "--since",
            "10m",
            "--tail",
            str(tail),
            "--timestamps",
            binding.container_id,
            include_stderr=True,
        )

    def verify_bind_mount(
        self,
        *,
        binding: DockerServiceBinding,
        source: Path,
        destination: str,
    ) -> None:
        """Ensure the lab directory is mounted into the bound container."""

        self._inspect_identity(binding)
        mount_format = (
            '{{range .Mounts}}{{if and (eq .Type "bind") (eq .Destination '
            + json.dumps(destination)
            + ")}}{{json .Source}}{{end}}{{end}}"
        )
        actual = self._run(
            "container", "inspect", "--format", mount_format, binding.container_id
        )
        try:
            actual_source = json.loads(actual)
        except ValueError:
            actual_source = None

        expected_sources = [str(source)]

        if sys.platform == "darwin" and source.is_absolute():
            expected_sources.append(f"/host_mnt{source}")

        if actual_source not in expected_sources:
            raise DockerObservationError(
                "Docker bind mount does not match the expected host directory"
            )

    def _inspect_container(
        self,
        container_id: str,
    ) -> dict:
        output = self._run(
            "container",
            "inspect",
            "--format",
            _STATE_FORMAT,
            container_id,
        )

        try:
            payload = json.loads(output)

        except ValueError:
            raise DockerObservationError("Invalid Docker inspection response") from None

        if not isinstance(payload, dict):
            raise DockerObservationError("Invalid Docker inspection response")

        if not isinstance(payload.get("status"), str) or "health" not in payload:
            raise DockerObservationError("Incomplete Docker state observation")

        return payload

    def _inspect_identity(self, binding: DockerServiceBinding) -> dict:
        payload = self._inspect_container(binding.container_id)
        if (
            payload.get("id") != binding.container_id
            or payload.get("service") != binding.service
            or payload.get("project") != binding.project
            or payload.get("image") != binding.image
        ):
            raise DockerObservationError(
                "Docker resource identity does not match binding"
            )

        return payload

    def _run(self, *arguments: str, include_stderr: bool = False) -> str:
        """Execute a fixed Docker operation with bounded output."""

        deadline = monotonic() + COMMAND_TIMEOUT_SECONDS
        output = bytearray()

        try:
            with subprocess.Popen(
                [
                    self._executable,
                    "--host",
                    self._host,
                    *arguments,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if include_stderr else subprocess.DEVNULL,
                shell=False,
                env={
                    "HOME": str(Path.home()),
                    "PATH": os.defpath,
                },
            ) as process:
                try:
                    if process.stdout is None:
                        raise DockerObservationError("Docker output is unavailable")

                    with DefaultSelector() as selector:
                        selector.register(process.stdout, EVENT_READ)

                        while True:
                            remaining = deadline - monotonic()

                            if remaining <= 0:
                                raise DockerObservationError(
                                    "Docker observation timed out"
                                )

                            if not selector.select(remaining):
                                raise DockerObservationError(
                                    "Docker observation timed out"
                                )

                            chunk = os.read(
                                process.stdout.fileno(),
                                8192,
                            )

                            if not chunk:
                                break

                            output.extend(chunk)

                            if len(output) > MAX_OUTPUT_BYTES:
                                raise DockerObservationError(
                                    "Docker output exceeded size limit"
                                )

                    process.wait(timeout=max(0, deadline - monotonic()))

                    if process.returncode != 0:
                        raise DockerObservationError("Docker operation failed")

                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()

        except (OSError, subprocess.SubprocessError) as error:
            raise DockerObservationError(
                f"Docker observation failed: {type(error).__name__}"
            ) from None

        try:
            return output.decode("utf-8").strip()

        except UnicodeError:
            raise DockerObservationError("Docker returned invalid text") from None
