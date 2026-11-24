"""
Unit tests for create_drive_shortcut tool.
"""

import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from gdrive.drive_helpers import (
    SHORTCUT_MIME_TYPE,
    _create_drive_shortcut_impl as _raw_create_drive_shortcut,
)


def _make_service(created_response):
    execute = MagicMock(return_value=created_response)
    create = MagicMock()
    create.return_value.execute = execute
    files = MagicMock()
    files.return_value.create = create
    service = MagicMock()
    service.files = files
    return service, create


@pytest.mark.asyncio
async def test_create_shortcut_sends_target_and_parent():
    api_response = {
        "id": "shortcut-id",
        "name": "Shared Doc",
        "webViewLink": "https://drive.google.com/file/d/shortcut-id/view",
        "shortcutDetails": {
            "targetId": "target-id",
            "targetMimeType": "application/vnd.google-apps.document",
        },
    }
    service, create = _make_service(api_response)

    with patch(
        "gdrive.drive_helpers.resolve_folder_id",
        new_callable=AsyncMock,
        return_value="resolved-folder",
    ) as mock_resolve:
        result = await _raw_create_drive_shortcut(
            service,
            user_google_email="user@example.com",
            target_id="target-id",
            folder_id="folder-shortcut",
        )

    mock_resolve.assert_awaited_once_with(service, "folder-shortcut")
    body = create.call_args.kwargs["body"]
    assert body["mimeType"] == SHORTCUT_MIME_TYPE
    assert body["parents"] == ["resolved-folder"]
    assert body["shortcutDetails"] == {"targetId": "target-id"}
    assert "name" not in body  # Drive defaults the name to the target's
    assert create.call_args.kwargs["supportsAllDrives"] is True
    assert "shortcut-id" in result
    assert "target-id" in result


@pytest.mark.asyncio
async def test_create_shortcut_custom_name():
    service, create = _make_service({"id": "s", "name": "Renamed"})

    with patch(
        "gdrive.drive_helpers.resolve_folder_id",
        new_callable=AsyncMock,
        return_value="root",
    ):
        result = await _raw_create_drive_shortcut(
            service,
            user_google_email="user@example.com",
            target_id="t",
            name="Renamed",
        )

    assert create.call_args.kwargs["body"]["name"] == "Renamed"
    assert "Renamed" in result
