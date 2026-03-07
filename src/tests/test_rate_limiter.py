"""
Unit tests for rate limiting.
"""
import pytest
import asyncio
from helpers.rate_limiter import check_rate_limit, cleanup_memory_store


@pytest.mark.asyncio
async def test_rate_limit_allows_requests():
    """Test that requests within limit are allowed."""
    key = "test_user:test_project"
    
    # First 30 requests should be allowed
    for i in range(30):
        allowed, retry_after = await check_rate_limit(key, max_requests=30, window_seconds=60)
        assert allowed is True
        assert retry_after is None


@pytest.mark.asyncio
async def test_rate_limit_blocks_excess():
    """Test that requests exceeding limit are blocked."""
    key = "test_user2:test_project"
    
    # Make 30 requests (at limit)
    for i in range(30):
        allowed, _ = await check_rate_limit(key, max_requests=30, window_seconds=60)
        assert allowed is True
    
    # 31st request should be blocked
    allowed, retry_after = await check_rate_limit(key, max_requests=30, window_seconds=60)
    assert allowed is False
    assert retry_after is not None
    assert retry_after > 0


@pytest.mark.asyncio
async def test_rate_limit_different_keys():
    """Test that different keys have separate rate limits."""
    key1 = "user1:project1"
    key2 = "user2:project1"
    
    # Exhaust limit for key1
    for i in range(30):
        await check_rate_limit(key1, max_requests=30, window_seconds=60)
    
    # key1 should be blocked
    allowed1, _ = await check_rate_limit(key1, max_requests=30, window_seconds=60)
    assert allowed1 is False
    
    # key2 should still be allowed
    allowed2, _ = await check_rate_limit(key2, max_requests=30, window_seconds=60)
    assert allowed2 is True


@pytest.mark.asyncio
async def test_rate_limit_with_burst():
    """Test rate limiting with burst allowance."""
    key = "test_user3:test_project"
    
    # Make requests up to limit + burst
    max_total = 30 + 5  # 30 regular + 5 burst
    
    for i in range(max_total):
        allowed, _ = await check_rate_limit(key, max_requests=max_total, window_seconds=60)
        assert allowed is True
    
    # Next request should be blocked
    allowed, retry_after = await check_rate_limit(key, max_requests=max_total, window_seconds=60)
    assert allowed is False
    assert retry_after is not None


def test_cleanup_memory_store():
    """Test cleanup of old rate limit entries."""
    # This is a simple test - in practice, cleanup would be called periodically
    # We just verify the function doesn't crash
    try:
        cleanup_memory_store(max_age_seconds=3600)
        assert True  # Function executed without error
    except Exception as e:
        pytest.fail(f"cleanup_memory_store raised {e}")
