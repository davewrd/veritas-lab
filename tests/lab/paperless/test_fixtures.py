"""Qualification of synthetic operational workloads."""

from uuid import UUID

import pytest

from veritas.lab.paperless.fixtures import (
    DocumentProbe,
    deliver_probe,
)


def test_probes_have_unique_identifiers():
    first = DocumentProbe()
    second = DocumentProbe()

    assert first.probe_id != second.probe_id
    assert first.filename != second.filename


def test_probe_contains_unique_marker():
    probe = DocumentProbe(
        probe_id=UUID("12345678-1234-5678-1234-567812345678"),
    )

    assert probe.marker == ("veritasprobe12345678123456781234567812345678")

    assert probe.filename == f"{probe.marker}.txt"
    assert f"Probe identifier: {probe.marker}" in probe.content


def test_probe_is_delivered_to_intake(tmp_path):
    intake = tmp_path / "consume"
    intake.mkdir()

    probe = DocumentProbe()

    destination = deliver_probe(
        probe=probe,
        intake_directory=intake,
    )

    assert destination == intake / probe.filename
    assert destination.read_text() == probe.content
    assert tuple(intake.iterdir()) == (destination,)

    assert not list(tmp_path.glob(".veritas-probe-*"))


def test_missing_intake_directory_is_rejected(tmp_path):
    with pytest.raises(
        FileNotFoundError,
        match="Intake directory does not exist",
    ):
        deliver_probe(
            probe=DocumentProbe(),
            intake_directory=tmp_path / "missing",
        )


def test_existing_probe_is_not_overwritten(tmp_path):
    intake = tmp_path / "consume"
    intake.mkdir()

    probe = DocumentProbe()

    existing = intake / probe.filename
    existing.write_text("Existing content")

    with pytest.raises(FileExistsError):
        deliver_probe(
            probe=probe,
            intake_directory=intake,
        )

    assert existing.read_text() == "Existing content"
    assert not list(tmp_path.glob(".veritas-probe-*"))
