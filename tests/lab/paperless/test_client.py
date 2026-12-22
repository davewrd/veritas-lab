"""Qualification of the trusted Paperless API adapter."""

import json
from unittest.mock import Mock, patch

import pytest

from veritas.lab.paperless.client import (
    MAX_RESPONSE_BYTES,
    PaperlessApiClient,
    PaperlessApiError,
)


def _response(payload, *, status=200):
    response = Mock()

    response.status = status
    response.read.return_value = json.dumps(payload).encode()

    return response


def test_search_returns_candidate_document_ids():
    client = PaperlessApiClient(token="example-token")

    with patch("veritas.lab.paperless.client.HTTPConnection") as connection:
        connection.return_value.getresponse.return_value = _response(
            {
                "results": [{"id": 17}],
                "next": None,
            }
        )

        assert client.find_document_ids("veritasprobe123") == (17,)

    connection.return_value.request.assert_called_once_with(
        "GET",
        "/api/documents/?title_search=veritasprobe123",
        headers={
            "Authorization": "Token example-token",
            "Accept": "application/json",
        },
    )

    connection.return_value.close.assert_called_once()


def test_empty_search_returns_no_candidates():
    client = PaperlessApiClient(token="example-token")

    with patch("veritas.lab.paperless.client.HTTPConnection") as connection:
        connection.return_value.getresponse.return_value = _response(
            {
                "results": [],
                "next": None,
            }
        )

        assert client.find_document_ids("missing-probe") == ()


def test_retrieves_structured_document():
    client = PaperlessApiClient(token="example-token")

    with patch("veritas.lab.paperless.client.HTTPConnection") as connection:
        connection.return_value.getresponse.return_value = _response(
            {
                "id": 17,
                "title": "example-probe",
                "content": "Synthetic content",
                "original_file_name": "example-probe.txt",
            }
        )

        document = client.get_document(17)

    assert document.document_id == 17
    assert document.title == "example-probe"
    assert document.content == "Synthetic content"
    assert document.original_filename == "example-probe.txt"


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_unsuccessful_request_is_not_an_observation(status):
    client = PaperlessApiClient(token="example-token")

    with patch("veritas.lab.paperless.client.HTTPConnection") as connection:
        connection.return_value.getresponse.return_value = _response({}, status=status)

        with pytest.raises(
            PaperlessApiError,
            match=f"HTTP {status}",
        ):
            client.get_document(17)


def test_incomplete_search_is_rejected():
    client = PaperlessApiClient(token="example-token")

    with patch("veritas.lab.paperless.client.HTTPConnection") as connection:
        connection.return_value.getresponse.return_value = _response(
            {
                "results": [{"id": 17}],
                "next": "another-page",
            }
        )

        with pytest.raises(
            PaperlessApiError,
            match="Incomplete document search",
        ):
            client.find_document_ids("example-probe")


def test_oversized_response_is_rejected():
    client = PaperlessApiClient(token="example-token")

    with patch("veritas.lab.paperless.client.HTTPConnection") as connection:
        response = Mock()
        response.status = 200

        response.read.return_value = b"x" * (MAX_RESPONSE_BYTES + 1)

        connection.return_value.getresponse.return_value = response

        with pytest.raises(
            PaperlessApiError,
            match="exceeded size limit",
        ):
            client.get_document(17)


def test_network_failure_does_not_expose_sensitive_error():
    client = PaperlessApiClient(token="example-token")

    with patch("veritas.lab.paperless.client.HTTPConnection") as connection:
        connection.return_value.request.side_effect = TimeoutError(
            "SENSITIVE_ERROR_CANARY"
        )

        with pytest.raises(PaperlessApiError) as error:
            client.get_document(17)

    assert "TimeoutError" in str(error.value)
    assert "SENSITIVE_ERROR_CANARY" not in str(error.value)
