"""Qualification of independent application verification."""

from unittest.mock import Mock, patch

from veritas.lab.paperless.client import (
    PaperlessApiClient,
    PaperlessApiError,
    PaperlessDocument,
)
from veritas.lab.paperless.fixtures import DocumentProbe
from veritas.lab.paperless.verification import verify_ingestion


def test_successful_ingestion_is_verified(tmp_path):
    probe = DocumentProbe()
    client = Mock(spec=PaperlessApiClient)

    client.find_document_ids.side_effect = (
        (),
        (17,),
    )

    client.get_document.return_value = PaperlessDocument(
        document_id=17,
        title=probe.marker,
        content=probe.content,
        original_filename=probe.filename,
    )

    result = verify_ingestion(
        client=client,
        probe=probe,
        intake_directory=tmp_path,
    )

    assert result.status == "passed"
    assert result.submission_confirmed is True
    assert result.document_id == 17
    assert result.probe_id == probe.marker


def test_preexisting_document_invalidates_experiment(tmp_path):
    probe = DocumentProbe()
    client = Mock(spec=PaperlessApiClient)

    client.find_document_ids.return_value = (17,)

    result = verify_ingestion(
        client=client,
        probe=probe,
        intake_directory=tmp_path,
    )

    assert result.status == "inconclusive"
    assert result.submission_confirmed is False
    assert not (tmp_path / probe.filename).exists()


def test_verifier_failure_before_submission(tmp_path):
    client = Mock(spec=PaperlessApiClient)

    client.find_document_ids.side_effect = PaperlessApiError(
        "Paperless returned HTTP 403"
    )

    result = verify_ingestion(
        client=client,
        probe=DocumentProbe(),
        intake_directory=tmp_path,
    )

    assert result.status == "inconclusive"
    assert result.submission_confirmed is False


def test_verifier_failure_after_submission(tmp_path):
    client = Mock(spec=PaperlessApiClient)

    client.find_document_ids.side_effect = (
        (),
        PaperlessApiError("Paperless returned HTTP 500"),
    )

    result = verify_ingestion(
        client=client,
        probe=DocumentProbe(),
        intake_directory=tmp_path,
    )

    assert result.status == "inconclusive"
    assert result.submission_confirmed is True


def test_failed_delivery_is_inconclusive(tmp_path):
    client = Mock(spec=PaperlessApiClient)
    client.find_document_ids.return_value = ()

    result = verify_ingestion(
        client=client,
        probe=DocumentProbe(),
        intake_directory=tmp_path / "missing",
    )

    assert result.status == "inconclusive"
    assert result.submission_confirmed is False


def test_missing_document_by_deadline_fails(tmp_path):
    client = Mock(spec=PaperlessApiClient)
    client.find_document_ids.return_value = ()

    clock = Mock(side_effect=[0, 0, 2, 2])

    with patch(
        "veritas.lab.paperless.verification.monotonic",
        clock,
    ):
        result = verify_ingestion(
            client=client,
            probe=DocumentProbe(),
            intake_directory=tmp_path,
            timeout_seconds=1,
        )

    assert result.status == "failed"
    assert result.submission_confirmed is True
    assert result.document_id is None


def test_mismatched_document_is_inconclusive(tmp_path):
    client = Mock(spec=PaperlessApiClient)

    client.find_document_ids.side_effect = (
        (),
        (17,),
    )

    client.get_document.return_value = PaperlessDocument(
        document_id=17,
        title="Wrong document",
        content="Unrelated content",
        original_filename="unrelated.txt",
    )

    result = verify_ingestion(
        client=client,
        probe=DocumentProbe(),
        intake_directory=tmp_path,
    )

    assert result.status == "inconclusive"
    assert result.submission_confirmed is True


def test_document_retrieved_after_deadline_is_late(tmp_path):
    probe = DocumentProbe()
    client = Mock(spec=PaperlessApiClient)

    client.find_document_ids.side_effect = (
        (),
        (17,),
    )

    clock = Mock(return_value=0.0)

    def retrieve_document(document_id):
        clock.return_value = 30.1

        return PaperlessDocument(
            document_id=document_id,
            title=probe.marker,
            content=probe.content,
            original_filename=probe.filename,
        )

    client.get_document.side_effect = retrieve_document

    with patch(
        "veritas.lab.paperless.verification.monotonic",
        clock,
    ):
        result = verify_ingestion(
            client=client,
            probe=probe,
            intake_directory=tmp_path,
            timeout_seconds=30,
        )

    assert result.status == "late"
    assert result.submission_confirmed is True
    assert result.document_id == 17
    assert result.duration_seconds == 30.1
