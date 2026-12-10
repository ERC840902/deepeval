import asyncio
import os

import httpx
import pytest
from agents import add_trace_processor, set_default_openai_client
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from deepeval.openai_agents.callback_handler import DeepEvalTracingProcessor


@pytest.fixture(scope="session", autouse=True)
def _configure_openai_client():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        yield
        return

    # Sync and async SDK runs use different loops within this test suite.
    transport = DefaultAsyncHttpxClient(
        limits=httpx.Limits(max_keepalive_connections=0)
    )
    client = AsyncOpenAI(api_key=api_key, http_client=transport)
    set_default_openai_client(client)
    try:
        yield
    finally:
        asyncio.run(client.close())


@pytest.fixture(scope="session", autouse=True)
def _install_deepeval_tracer():
    # guard in case something else already registered it
    try:
        from openai.agents.provider import trace_processors

        if any(
            isinstance(tp, DeepEvalTracingProcessor) for tp in trace_processors
        ):
            yield
            return
    except Exception:
        pass

    proc = DeepEvalTracingProcessor()
    add_trace_processor(proc)
    yield
    # if the SDK exposes a remove API, you could remove here
