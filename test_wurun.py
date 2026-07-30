import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
from openai import NOT_GIVEN, APIStatusError, AuthenticationError, RateLimitError

from wurun import Wurun

try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    from dotenv import load_dotenv

    HAS_DOTENV = True
except ImportError:
    HAS_DOTENV = False

# Check if .env file exists
HAS_ENV_FILE = os.path.exists(".env")


@pytest_asyncio.fixture
async def setup_wurun():
    """Setup Wurun for testing."""
    if HAS_DOTENV:
        load_dotenv()
    endpoint = os.getenv("OPENAI_ENDPOINT", "https://test.api.com/v1")
    api_key = os.getenv("OPENAI_API_KEY", "test-key")
    deployment = os.getenv("OPENAI_DEPLOYMENT", "test-model")
    await Wurun.setup(endpoint=endpoint, api_key=api_key, deployment_name=deployment, http2=False)
    yield
    await Wurun.close()


@pytest.mark.asyncio
async def test_setup_and_close():
    """Test basic setup and teardown."""
    if HAS_DOTENV:
        load_dotenv()
    endpoint = os.getenv("OPENAI_ENDPOINT", "https://test.api.com/v1")
    api_key = os.getenv("OPENAI_API_KEY", "test-key")
    deployment = os.getenv("OPENAI_DEPLOYMENT", "test-model")

    await Wurun.setup(endpoint=endpoint, api_key=api_key, deployment_name=deployment, http2=False)
    assert Wurun._client is not None
    assert Wurun._deployment == deployment

    await Wurun.close()
    assert Wurun._client is None
    assert Wurun._deployment is None


@pytest.mark.asyncio
async def test_ask_without_setup():
    """Test error when asking without setup."""
    with pytest.raises(RuntimeError, match="Wurun.setup"):
        await Wurun.ask([{"role": "user", "content": "test"}])


@pytest.mark.asyncio
async def test_ask_success(setup_wurun):
    """Test successful ask call."""
    with patch("wurun.Wurun._chat_once", return_value="test response"):
        result = await Wurun.ask([{"role": "user", "content": "test"}])
        assert result == "test response"


@pytest.mark.asyncio
async def test_ask_with_meta(setup_wurun):
    """Test ask with metadata return."""
    with patch("wurun.Wurun._chat_once", return_value="test response"):
        result, meta = await Wurun.ask([{"role": "user", "content": "test"}], return_meta=True)
        assert result == "test response"
        assert "latency" in meta
        assert "retries" in meta


@pytest.mark.asyncio
async def test_retry_on_rate_limit(setup_wurun):
    """Test retry behavior on rate limit."""
    mock_response = MagicMock()
    mock_response.request = MagicMock()

    with patch("wurun.Wurun._chat_once") as mock_create:
        mock_create.side_effect = [RateLimitError("rate limited", response=mock_response, body=None), "success"]

        result = await Wurun.ask([{"role": "user", "content": "test"}], attempts=2, initial_backoff=0.01)
        assert result == "success"
        assert mock_create.call_count == 2


@pytest.mark.asyncio
async def test_max_retries_exceeded(setup_wurun):
    """Test behavior when max retries exceeded."""
    mock_response = MagicMock()
    mock_response.request = MagicMock()

    with patch("wurun.Wurun._chat_once") as mock_create:
        mock_create.side_effect = RateLimitError("rate limited", response=mock_response, body=None)

        result = await Wurun.ask([{"role": "user", "content": "test"}], attempts=2, initial_backoff=0.01)
        assert "[ERROR] RateLimitError" in result


@pytest.mark.asyncio
async def test_run_gather(setup_wurun):
    """Test batch processing with gather."""
    with patch("wurun.Wurun._chat_once", return_value="response"):
        messages_list = [[{"role": "user", "content": "test1"}], [{"role": "user", "content": "test2"}]]
        results = await Wurun.run_gather(messages_list, concurrency=2)
        assert len(results) == 2
        assert all(r == "response" for r in results)


@pytest.mark.asyncio
async def test_run_as_completed(setup_wurun):
    """Test batch processing with as_completed returns every index exactly once."""
    with patch("wurun.Wurun._chat_once", return_value="response"):
        messages_list = [[{"role": "user", "content": f"test{i}"}] for i in range(4)]
        results = await Wurun.run_as_completed(messages_list, concurrency=4)

        assert len(results) == 4
        assert sorted(idx for idx, _ in results) == [0, 1, 2, 3]
        assert all(answer == "response" for _, answer in results)


@pytest.mark.asyncio
async def test_run_as_completed_yields_in_completion_order(setup_wurun):
    """Slowest prompt must come back last, regardless of input position."""

    async def variable_delay(*, messages, **kwargs):
        # messages[0]["content"] is "test0".."test2"; make index 0 the slowest.
        idx = int(messages[0]["content"][-1])
        await asyncio.sleep(0.05 * (3 - idx))
        return f"answer{idx}"

    with patch("wurun.Wurun._chat_once", side_effect=variable_delay):
        messages_list = [[{"role": "user", "content": f"test{i}"}] for i in range(3)]
        results = await Wurun.run_as_completed(messages_list, concurrency=3)

        assert [idx for idx, _ in results] == [2, 1, 0]
        assert [answer for _, answer in results] == ["answer2", "answer1", "answer0"]


@pytest.mark.asyncio
async def test_run_as_completed_cancels_stragglers_on_failure(setup_wurun):
    """An unexpected exception must not leave sibling tasks running."""
    started = []

    async def boom_or_hang(*, messages, **kwargs):
        idx = int(messages[0]["content"][-1])
        started.append(idx)
        if idx == 0:
            # TypeError is not in ask()'s caught set - e.g. a malformed messages payload.
            raise TypeError("unexpected, not caught by ask()")
        await asyncio.sleep(10)
        return "never"

    with patch("wurun.Wurun._chat_once", side_effect=boom_or_hang):
        messages_list = [[{"role": "user", "content": f"test{i}"}] for i in range(3)]
        with pytest.raises(TypeError):
            await Wurun.run_as_completed(messages_list, concurrency=3)

    assert started == [0, 1, 2]

    # All siblings were cancelled rather than left pending.
    pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
    assert pending == []


@pytest.mark.asyncio
async def test_semaphore_concurrency(setup_wurun):
    """Test semaphore limits concurrency."""
    call_times = []

    async def mock_create(*args, **kwargs):
        call_times.append(asyncio.get_event_loop().time())
        await asyncio.sleep(0.1)  # Simulate API delay
        return "response"

    with patch("wurun.Wurun._chat_once", side_effect=mock_create):
        messages_list = [{"role": "user", "content": f"test{i}"} for i in range(3)]
        await Wurun.run_gather([[msg] for msg in messages_list], concurrency=1)

        # With concurrency=1, calls should be sequential
        assert len(call_times) == 3
        for i in range(1, len(call_times)):
            assert call_times[i] >= call_times[i - 1] + 0.09  # Allow small timing variance


@pytest.mark.asyncio
async def test_print_methods(setup_wurun, capsys):
    """Test print convenience methods."""
    with patch("wurun.Wurun._chat_once", return_value="test answer"):
        messages_list = [[{"role": "user", "content": "test question"}]]

        await Wurun.print_qna_ordered(messages_list)
        captured = capsys.readouterr()
        assert "Q: test question" in captured.out
        assert "A: test answer" in captured.out


@pytest.mark.skipif(not HAS_PANDAS, reason="pandas not available")
@pytest.mark.asyncio
async def test_run_dataframe(setup_wurun):
    """Test DataFrame processing."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "messages": [
                [{"role": "user", "content": "test1"}],
                [{"role": "user", "content": "test2"}],
                [{"role": "user", "content": "test3"}],
            ],
        }
    )

    with patch("wurun.Wurun._chat_once", return_value="response"):
        results = await Wurun.run_dataframe(df, "messages", concurrency=2)
        assert len(results) == 3
        assert all(r == "response" for r in results)


@pytest.mark.skipif(not HAS_PANDAS, reason="pandas not available")
@pytest.mark.asyncio
async def test_run_dataframe_with_meta(setup_wurun):
    """Test DataFrame processing with metadata."""
    df = pd.DataFrame({"messages": [[{"role": "user", "content": "test"}]]})

    with patch("wurun.Wurun._chat_once", return_value="response"):
        results = await Wurun.run_dataframe(df, "messages", return_meta=True)
        assert len(results) == 1
        result, meta = results[0]
        assert result == "response"
        assert "latency" in meta
        assert "retries" in meta


@pytest.mark.skipif(not HAS_PANDAS or not HAS_ENV_FILE, reason="pandas or .env file not available")
@pytest.mark.asyncio
async def test_run_dataframe_with_parameters(setup_wurun):
    """Test DataFrame processing with max_tokens and temperature parameters."""
    df = pd.DataFrame(
        {
            "messages": [
                [
                    {"role": "system", "content": "You are a classifier. Return probabilities 0.00-1.00."},
                    {"role": "user", "content": "Evaluate: test sentence 1"},
                ],
                [
                    {"role": "system", "content": "You are a classifier. Return probabilities 0.00-1.00."},
                    {"role": "user", "content": "Evaluate: test sentence 2"},
                ],
            ]
        }
    )

    with patch("wurun.Wurun._chat_once", return_value="response") as mock_chat:
        results = await Wurun.run_dataframe(df, "messages", max_tokens=512, temperature=0.7, concurrency=1)
        assert len(results) == 2
        assert all(r == "response" for r in results)

        # Verify parameters were passed to _chat_once
        assert mock_chat.call_count == 2
        for call in mock_chat.call_args_list:
            assert call.kwargs["max_tokens"] == 512
            assert call.kwargs["temperature"] == 0.7


@pytest.mark.skipif(
    not HAS_DOTENV or not HAS_PANDAS or not HAS_ENV_FILE,
    reason="dotenv, pandas, and .env file required for real DataFrame testing",
)
@pytest.mark.asyncio
async def test_real_dataframe_with_parameters(setup_wurun):
    """Test DataFrame processing with real API calls and parameters."""
    df = pd.DataFrame(
        {
            "messages": [
                [
                    {"role": "system", "content": "You are a helpful assistant. Respond briefly."},
                    {"role": "user", "content": "Say 'Test 1' and nothing else."},
                ],
                [
                    {"role": "system", "content": "You are a helpful assistant. Respond briefly."},
                    {"role": "user", "content": "Say 'Test 2' and nothing else."},
                ],
            ]
        }
    )

    # No mocking - real API call
    results = await Wurun.run_dataframe(df, "messages", temperature=0.1, concurrency=1)

    # Check real responses
    for i, result in enumerate(results, 1):
        assert isinstance(result, str)
        assert len(result) > 0
        print(f"Real API Response {i}: {result}")


@pytest.mark.asyncio
async def test_run_dataframe_no_pandas(setup_wurun):
    """Test DataFrame function without pandas installed."""
    with patch("wurun.pd", None):
        with pytest.raises(ImportError, match="pandas is required"):
            await Wurun.run_dataframe({}, "messages")


@pytest.mark.skipif(not HAS_PANDAS, reason="pandas not available")
@pytest.mark.asyncio
async def test_run_dataframe_missing_column(setup_wurun):
    """A wrong column name should fail loudly, not with a bare KeyError from pandas."""
    df = pd.DataFrame({"messages": [[{"role": "user", "content": "test"}]]})

    with pytest.raises(KeyError, match="not found in DataFrame"):
        await Wurun.run_dataframe(df, "prompts")


# ---------- timeout handling ----------


def _status_error(cls, status_code):
    """Build an openai APIStatusError subclass instance with a given status code."""
    request = httpx.Request("POST", "https://test.api.com/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return cls("boom", response=response, body=None)


@pytest.mark.asyncio
async def test_timeout_none_is_not_forwarded_to_sdk(setup_wurun):
    """timeout=None must inherit the client timeout, not disable it.

    Passing an explicit None to the OpenAI SDK counts as "given" and turns the timeout off
    entirely, so a hung request would block a semaphore slot forever.
    """
    with patch.object(Wurun._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content="ok"))])

        await Wurun.ask([{"role": "user", "content": "test"}])

        assert mock_create.call_args.kwargs["timeout"] is NOT_GIVEN


@pytest.mark.asyncio
async def test_explicit_timeout_is_forwarded(setup_wurun):
    """An explicit per-request timeout still overrides the client default."""
    with patch.object(Wurun._client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content="ok"))])

        await Wurun.ask([{"role": "user", "content": "test"}], timeout=12.5)

        assert mock_create.call_args.kwargs["timeout"] == 12.5


@pytest.mark.asyncio
async def test_default_setup_timeout_is_usable():
    """The default timeout must be long enough for a real completion."""
    await Wurun.setup(endpoint="https://test.api.com/v1", api_key="k", deployment_name="m", http2=False)
    try:
        assert Wurun._http_client.timeout.read >= 30.0
    finally:
        await Wurun.close()


# ---------- retry classification & error metadata ----------


@pytest.mark.asyncio
async def test_attempts_must_be_positive(setup_wurun):
    """attempts=0 used to crash with a TypeError on unpacking None."""
    with pytest.raises(ValueError, match="attempts must be >= 1"):
        await Wurun.ask([{"role": "user", "content": "test"}], attempts=0)


@pytest.mark.asyncio
async def test_non_retryable_status_fails_fast(setup_wurun):
    """A 401 will fail identically on retry, so it must not burn the retry budget."""
    with patch("wurun.Wurun._chat_once") as mock_create:
        mock_create.side_effect = _status_error(AuthenticationError, 401)

        result, meta = await Wurun.ask(
            [{"role": "user", "content": "test"}], attempts=5, initial_backoff=0.01, return_meta=True
        )

        assert mock_create.call_count == 1
        assert meta["retries"] == 0
        assert meta["error"] is True
        assert meta["error_type"] == "AuthenticationError"
        assert "[ERROR] AuthenticationError" in result


@pytest.mark.asyncio
async def test_server_error_is_retried(setup_wurun):
    """5xx is transient and must be retried."""
    with patch("wurun.Wurun._chat_once") as mock_create:
        mock_create.side_effect = [_status_error(APIStatusError, 503), "success"]

        result = await Wurun.ask([{"role": "user", "content": "test"}], attempts=3, initial_backoff=0.01)

        assert result == "success"
        assert mock_create.call_count == 2


@pytest.mark.asyncio
async def test_meta_marks_success(setup_wurun):
    """A successful call must report error=False so callers can filter reliably."""
    with patch("wurun.Wurun._chat_once", return_value="fine"):
        _, meta = await Wurun.ask([{"role": "user", "content": "test"}], return_meta=True)

        assert meta["error"] is False
        assert meta["error_type"] is None


@pytest.mark.asyncio
async def test_meta_marks_exhausted_retries(setup_wurun):
    """Exhausting retries must be reported as an error, not just an [ERROR] string."""
    with patch("wurun.Wurun._chat_once") as mock_create:
        mock_create.side_effect = RateLimitError("rate limited", response=MagicMock(request=MagicMock()), body=None)

        _, meta = await Wurun.ask(
            [{"role": "user", "content": "test"}], attempts=2, initial_backoff=0.01, return_meta=True
        )

        assert meta["error"] is True
        assert meta["error_type"] == "RateLimitError"
        assert meta["retries"] == 1


# ---------- setup / pool reuse ----------


@pytest.mark.asyncio
async def test_setup_reuses_pool_when_settings_match():
    """Re-running the setup cell in a notebook must not churn the connection pool."""
    await Wurun.setup(endpoint="https://test.api.com/v1", api_key="k", deployment_name="m", http2=False)
    first_pool = Wurun._http_client
    try:
        await Wurun.setup(endpoint="https://other.api.com/v1", api_key="k2", deployment_name="m2", http2=False)
        assert Wurun._http_client is first_pool
        assert Wurun._deployment == "m2"
    finally:
        await Wurun.close()


@pytest.mark.asyncio
async def test_setup_rebuilds_pool_when_settings_change():
    """Changed pool settings must actually take effect instead of being silently ignored."""
    await Wurun.setup(endpoint="https://test.api.com/v1", api_key="k", deployment_name="m", http2=False, timeout=10.0)
    first_pool = Wurun._http_client
    try:
        await Wurun.setup(
            endpoint="https://test.api.com/v1", api_key="k", deployment_name="m", http2=False, timeout=45.0
        )
        assert Wurun._http_client is not first_pool
        assert first_pool.is_closed
        assert Wurun._http_client.timeout.read == 45.0
    finally:
        await Wurun.close()


@pytest.mark.asyncio
async def test_close_resets_all_state():
    """close() must leave no stale class state behind."""
    await Wurun.setup(endpoint="https://test.api.com/v1", api_key="k", deployment_name="m", http2=False)
    await Wurun.close()

    assert Wurun._http_client is None
    assert Wurun._client is None
    assert Wurun._deployment is None
    assert Wurun._pool_config is None
