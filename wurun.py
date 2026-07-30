import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import NOT_GIVEN, APIConnectionError, APIError, APIStatusError, AsyncOpenAI, RateLimitError

try:
    import pandas as pd
except ImportError:
    pd = None

__version__ = "0.2.2"

__all__ = ["Wurun", "__version__"]

# Status codes worth retrying: request timeout, rate limit, and any server-side failure.
# Everything else (400 bad request, 401 auth, 403, 404 ...) will fail identically on retry.
_RETRYABLE_STATUS = frozenset({408, 429})


def _is_retryable(exc: Exception) -> bool:
    """Return True if retrying `exc` could plausibly succeed."""
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in _RETRYABLE_STATUS or exc.status_code >= 500
    # APIConnectionError covers APITimeoutError; transient by nature.
    if isinstance(exc, APIConnectionError):
        return True
    # Bare APIError without a status (and ValueError) is ambiguous - retry it.
    return isinstance(exc, (APIError, ValueError))


class Wurun:
    _http_client: Optional[httpx.AsyncClient] = None
    _client: Optional[AsyncOpenAI] = None
    _deployment: Optional[str] = None
    _pool_config: Optional[Tuple[float, int, int, bool]] = None

    # ---------- setup / teardown ----------
    @classmethod
    async def setup(
        cls,
        *,
        endpoint: str,
        api_key: str,
        deployment_name: str,
        timeout: float = 60.0,
        max_connections: int = 32,
        max_keepalive: int = 16,
        http2: bool = True,
        max_retries: int = 2,
    ) -> None:
        """
        Initialize shared HTTP/2 pool and AsyncOpenAI client.

        Call once per kernel. Safe to call again: the connection pool is reused when the
        pool settings are unchanged, and rebuilt when `timeout`, `max_connections`,
        `max_keepalive` or `http2` differ from the previous call.

        `timeout` is the per-request cap (seconds) inherited by `ask()`/`run_gather()`
        unless they pass their own. `max_retries` is applied by the OpenAI SDK *underneath*
        `ask(attempts=...)`, so the worst case is `attempts * (max_retries + 1)` requests.
        """
        pool_config = (timeout, max_connections, max_keepalive, http2)

        if cls._http_client is not None and cls._pool_config != pool_config:
            await cls._http_client.aclose()
            cls._http_client = None

        if cls._http_client is None:
            cls._http_client = httpx.AsyncClient(
                http2=http2,
                timeout=timeout,
                limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_keepalive),
            )
            cls._pool_config = pool_config

        cls._client = AsyncOpenAI(
            base_url=endpoint,
            api_key=api_key,
            http_client=cls._http_client,
            max_retries=max_retries,
        )
        cls._deployment = deployment_name

    @classmethod
    async def close(cls) -> None:
        """Close the shared HTTP client when you're done."""
        if cls._http_client is not None:
            await cls._http_client.aclose()
        cls._http_client = None
        cls._client = None
        cls._deployment = None
        cls._pool_config = None

    # ---------- single call (messages are pre-built) ----------
    @classmethod
    async def _chat_once(
        cls,
        *,
        messages: List[Dict[str, Any]],
        timeout: Optional[float] = None,
        max_tokens: int = 1024,
        temperature: float = 0,
    ) -> str:
        """
        Send a single chat.completions call. Expects `messages` as a ready list of
        {'role': 'system'|'user'|'assistant', 'content': '...'} dicts. No modification.

        `timeout=None` means "inherit the client timeout from setup()". Passing an explicit
        None down to the SDK would instead disable the timeout entirely.
        """
        if cls._client is None or cls._deployment is None:
            raise RuntimeError("Wurun.setup(...) must be called before use.")
        resp = await cls._client.chat.completions.create(
            model=cls._deployment,
            messages=messages,  # type: ignore[arg-type]
            timeout=NOT_GIVEN if timeout is None else timeout,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        content = resp.choices[0].message.content
        if content is None:
            return "[ERROR] No content in response"
        return content

    @classmethod
    async def ask(
        cls,
        messages: List[Dict[str, Any]],
        *,
        semaphore: Optional[asyncio.Semaphore] = None,
        attempts: int = 5,
        initial_backoff: float = 0.5,
        max_backoff: float = 8.0,
        timeout: Optional[float] = None,
        return_meta: bool = False,
        max_tokens: int = 1024,
        temperature: float = 0,
    ) -> Any:
        """
        Robust call with optional concurrency guard and retries.
        `messages` must already be built. No system prompt injection.

        Failures are returned as an "[ERROR] ..." string rather than raised. Use
        `return_meta=True` and check `meta["error"]` to detect them reliably; the meta dict
        holds `latency`, `retries`, `error` (bool) and `error_type` (exception name or None).

        Only transient failures are retried - rate limits, connection/timeout errors and 5xx.
        Non-retryable statuses (400, 401, 403, 404 ...) return immediately.
        """
        if attempts < 1:
            raise ValueError(f"attempts must be >= 1, got {attempts}")

        async def _work() -> Tuple[str, Dict[str, Any]]:
            start = time.perf_counter()
            delay = initial_backoff
            for i in range(attempts):
                try:
                    ans = await cls._chat_once(
                        messages=messages, timeout=timeout, max_tokens=max_tokens, temperature=temperature
                    )
                    lat = time.perf_counter() - start
                    return ans, {"latency": lat, "retries": i, "error": False, "error_type": None}
                except (APIError, ValueError) as e:
                    if i == attempts - 1 or not _is_retryable(e):
                        lat = time.perf_counter() - start
                        return (
                            f"[ERROR] {type(e).__name__}: {e}",
                            {"latency": lat, "retries": i, "error": True, "error_type": type(e).__name__},
                        )
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, max_backoff)
            raise AssertionError("unreachable: the loop above always returns")  # pragma: no cover

        if semaphore is None:
            ans, meta = await _work()
        else:
            async with semaphore:
                ans, meta = await _work()

        return (ans, meta) if return_meta else ans

    # ---------- batch: preserve order ----------
    @classmethod
    async def run_gather(
        cls,
        all_messages: List[List[Dict[str, Any]]],
        *,
        concurrency: int = 5,
        timeout: Optional[float] = None,
        return_meta: bool = False,
        max_tokens: int = 1024,
        temperature: float = 0,
    ) -> List[Any]:
        """
        Run a batch and preserve input order. `all_messages` is a list of
        message lists. Returns answers aligned with input order.
        """
        sem = asyncio.Semaphore(concurrency)
        coros = [
            cls.ask(
                msgs,
                semaphore=sem,
                timeout=timeout,
                return_meta=return_meta,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            for msgs in all_messages
        ]
        return await asyncio.gather(*coros)

    # ---------- batch: as-finished (with indices) ----------
    @classmethod
    async def run_as_completed(
        cls,
        all_messages: List[List[Dict[str, Any]]],
        *,
        concurrency: int = 5,
        timeout: Optional[float] = None,
        return_meta: bool = False,
        max_tokens: int = 1024,
        temperature: float = 0,
    ) -> List[Tuple[int, Any]]:
        """
        Run a batch and collect results as they finish.
        Returns a list of (index, answer_or_tuple) in completion order.
        """
        sem = asyncio.Semaphore(concurrency)

        async def _indexed(idx: int, msgs: List[Dict[str, Any]]) -> Tuple[int, Any]:
            res = await cls.ask(
                msgs,
                semaphore=sem,
                timeout=timeout,
                return_meta=return_meta,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return idx, res

        tasks = [asyncio.create_task(_indexed(idx, msgs)) for idx, msgs in enumerate(all_messages)]

        finished: List[Tuple[int, Any]] = []
        try:
            for coro in asyncio.as_completed(tasks):
                finished.append(await coro)
        finally:
            # Never leave stragglers running if a task raised or the caller cancelled us.
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return finished

    # ---------- convenience printers (no prompt mutation) ----------
    @classmethod
    async def print_qna_ordered(
        cls,
        all_messages: List[List[Dict[str, Any]]],
        *,
        concurrency: int = 5,
        timeout: Optional[float] = None,
        max_tokens: int = 1024,
        temperature: float = 0,
    ) -> None:
        answers = await cls.run_gather(
            all_messages, concurrency=concurrency, timeout=timeout, max_tokens=max_tokens, temperature=temperature
        )
        for msgs, a in zip(all_messages, answers):
            # try to display the last user message for readability
            last_user = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "<no user msg>")
            print(f"Q: {last_user}\nA: {a}\n")

    @classmethod
    async def print_as_ready(
        cls,
        all_messages: List[List[Dict[str, Any]]],
        *,
        concurrency: int = 5,
        timeout: Optional[float] = None,
        max_tokens: int = 1024,
        temperature: float = 0,
    ) -> None:
        start = time.perf_counter()
        results = await cls.run_as_completed(
            all_messages, concurrency=concurrency, timeout=timeout, max_tokens=max_tokens, temperature=temperature
        )
        for idx, a in results:
            print(f"[{idx}] A: {a}")
        print(f"\nDone in {time.perf_counter() - start:.2f}s for {len(all_messages)} prompts")

    # ---------- dataframe helper ----------
    @classmethod
    async def run_dataframe(
        cls,
        df,
        messages_column: str,
        *,
        concurrency: int = 5,
        timeout: Optional[float] = None,
        return_meta: bool = False,
        max_tokens: int = 1024,
        temperature: float = 0,
    ) -> List[Any]:
        """
        Process messages from a DataFrame column and return answers in order.

        Args:
            df: DataFrame containing messages
            messages_column: Column name containing List[Dict[str, str]] messages
            concurrency: Number of concurrent requests
            timeout: Request timeout (None inherits the setup() timeout)
            return_meta: Whether to return (answer, meta) tuples instead of bare answers
            max_tokens: Maximum tokens in each response
            temperature: Sampling temperature

        Returns:
            List of answers in same order as DataFrame rows
        """
        if pd is None:
            raise ImportError("pandas is required for DataFrame support. Install with: pip install pandas")

        if messages_column not in df.columns:
            raise KeyError(f"Column {messages_column!r} not found in DataFrame. Available: {list(df.columns)}")

        all_messages = df[messages_column].tolist()
        results = await cls.run_gather(
            all_messages,
            concurrency=concurrency,
            timeout=timeout,
            return_meta=return_meta,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return results
