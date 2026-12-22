"""Trusted read-only Paperless operational API adapter.

Encapsulates authentication, bounded HTTP requests and
validation of application observations.

Credentials remain exclusively within the trusted runtime.
"""

import json
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from urllib.parse import urlencode

MAX_RESPONSE_BYTES = 1_048_576


class PaperlessApiError(RuntimeError):
    """ "An application observation could not be retrieved."""


@dataclass(frozen=True)
class PaperlessDocument:
    """Document observation retrieved from the application."""

    document_id: int
    title: str
    content: str
    original_filename: str


class PaperlessApiClient:
    """Restricted read-only client for the local laboratory."""

    def __init__(
        self,
        *,
        token: str,
        port: int = 8001,
    ) -> None:
        if not token.strip():
            raise ValueError("Paperless API token is required")

        self._token = token
        self._port = port

    def find_document_ids(
        self,
        marker: str,
    ) -> tuple[int, ...]:
        """Find candidate documents associated with a probe."""

        query = urlencode({"title_search": marker})

        payload = self._get(f"/api/documents/?{query}")

        results = payload.get("results")

        if not isinstance(results, list):
            raise PaperlessApiError("Invalid docuent search response")

        if "next" not in payload or payload["next"] is not None:
            raise PaperlessApiError("Incomplete document search result")

        document_ids: list[int] = []

        for result in results:
            if not isinstance(result, dict):
                raise PaperlessApiError("Invalid document search result")

            document_id = result.get("id")

            if type(document_id) is not int or document_id < 1:
                raise PaperlessApiError("Invalid document identifier")

            document_ids.append(document_id)

        return tuple(document_ids)

    def get_document(
        self,
        document_id: int,
    ) -> PaperlessDocument:
        """Retrieve a specific application document."""

        if type(document_id) is not int or document_id < 1:
            raise ValueError("Invalid document identifier")

        payload = self._get(f"/api/documents/{document_id}/")

        title = payload.get("title")
        content = payload.get("content")
        filename = payload.get("original_file_name")

        if (
            type(payload.get("id")) is not int
            or payload["id"] != document_id
            or not isinstance(title, str)
            or not isinstance(content, str)
            or not isinstance(filename, str)
        ):
            raise PaperlessApiError("Invalid document response")

        return PaperlessDocument(
            document_id=document_id,
            title=title,
            content=content,
            original_filename=filename,
        )

    def _get(self, path: str) -> dict:
        """Execute a bounded, authenticated read-only request."""

        connection = HTTPConnection(
            "127.0.0.1",
            self._port,
            timeout=5,
        )

        try:
            connection.request(
                "GET",
                path,
                headers={
                    "Authorization": f"Token {self._token}",
                    "Accept": "application/json",
                },
            )

            response = connection.getresponse()

            if response.status != 200:
                raise PaperlessApiError(f"Paperless returned HTTP {response.status}")

            body = response.read(MAX_RESPONSE_BYTES + 1)

            if len(body) > MAX_RESPONSE_BYTES:
                raise PaperlessApiError("Paperless response exceeded size limit")

            payload = json.loads(body)

        except (OSError, HTTPException, ValueError) as error:
            raise PaperlessApiError(
                f"Paperless request failed: {type(error).__name__}"
            ) from None

        finally:
            connection.close()

        if not isinstance(payload, dict):
            raise PaperlessApiError("Invalid Paperless API response")

        return payload
