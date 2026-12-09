"""Unit tests for Firecrawl v2 scrape client (mocked HTTP)."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from src.acquisition.firecrawl_client import (
    FirecrawlScraper,
    _FIRECRAWL_BASE,
)


@pytest.fixture
def scraper():
    return FirecrawlScraper(api_key="test-key-not-real")


@pytest.mark.asyncio
async def test_scrape_url_posts_to_v2_and_returns_markdown(scraper, monkeypatch):
    """_scrape_url should hit /v2/scrape and read data.markdown from the v2 body."""
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "success": True,
        "data": {
            "markdown": "# Example Creator\n\n12.5K Followers\n567 Following\n1.2M Likes\n",
            "metadata": {"statusCode": 200, "sourceURL": "https://example.com"},
        },
    }

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.is_closed = False

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr(scraper, "_get_client", fake_get_client)

    markdown = await scraper._scrape_url("https://example.com/profile")

    assert markdown is not None
    assert "12.5K Followers" in markdown
    mock_client.post.assert_awaited_once()
    call_args = mock_client.post.await_args
    assert call_args.args[0] == f"{_FIRECRAWL_BASE}/scrape"
    assert _FIRECRAWL_BASE == "https://api.firecrawl.dev/v2"
    assert "/v1" not in call_args.args[0]
    assert "/v0" not in call_args.args[0]

    headers = call_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer test-key-not-real"
    assert headers["Content-Type"] == "application/json"

    body = call_args.kwargs["json"]
    assert body["url"] == "https://example.com/profile"
    assert body["formats"] == ["markdown"]
    assert body["waitFor"] == 3000
    assert body["maxAge"] == 0


@pytest.mark.asyncio
async def test_scrape_url_http_error_returns_none(scraper, monkeypatch):
    request = httpx.Request("POST", f"{_FIRECRAWL_BASE}/scrape")
    response = httpx.Response(403, request=request)
    error = httpx.HTTPStatusError("forbidden", request=request, response=response)

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=error)
    mock_client.is_closed = False

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr(scraper, "_get_client", fake_get_client)

    assert await scraper._scrape_url("https://example.com") is None


@pytest.mark.asyncio
async def test_scrape_url_generic_error_returns_none(scraper, monkeypatch):
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=RuntimeError("network down"))
    mock_client.is_closed = False

    async def fake_get_client():
        return mock_client

    monkeypatch.setattr(scraper, "_get_client", fake_get_client)

    assert await scraper._scrape_url("https://example.com") is None


@pytest.mark.asyncio
async def test_scrape_instagram_profile_parses_v2_markdown(scraper, monkeypatch):
    async def fake_scrape(url: str):
        assert "instagram.com" in url
        return (
            "# Jane Doe\n\n"
            "1,234 posts\n"
            "12.5K followers\n"
            "567 following\n\n"
            "Creator bio here\n"
        )

    monkeypatch.setattr(scraper, "_scrape_url", fake_scrape)

    profile = await scraper.scrape_instagram_profile("@janedoe")
    assert profile is not None
    assert profile.handle == "janedoe"
    assert profile.followers == 12_500
    assert profile.following == 567
    assert profile.post_count == 1_234


def test_firecrawl_base_is_v2_only():
    assert _FIRECRAWL_BASE == "https://api.firecrawl.dev/v2"
    assert "v1" not in _FIRECRAWL_BASE
    assert "v0" not in _FIRECRAWL_BASE
