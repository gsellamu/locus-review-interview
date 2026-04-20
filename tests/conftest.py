import os

import pytest

# Force cache mode in all tests — never hit the network, even if the caller exported live/record.
os.environ["LLM_MODE"] = "cache"
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "locus_interview.settings")


@pytest.fixture(autouse=True, scope="session")
def _block_network():
    """Monkeypatch _live_call so any accidental live LLM call fails loudly."""
    import llm.client as _llm_client

    original = _llm_client._live_call

    def _boom(req):
        raise AssertionError(
            f"Test attempted live LLM call (cache_key={req.cache_key!r}). "
            "Tests must not hit the network. Ensure LLM_MODE=cache and fixtures exist."
        )

    _llm_client._live_call = _boom
    yield
    _llm_client._live_call = original


@pytest.fixture
def llm_client():
    from llm.client import LLMClient

    return LLMClient()
