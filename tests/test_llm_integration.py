"""Integration tests for MiniMax LLM provider via sage/llm.py.

These tests make real API calls to the MiniMax API and require MINIMAX_API_KEY to be set.

Dependencies:
pip install pytest
"""

import os

import pytest

from sage.llm import build_llm_via_langchain

pytestmark = pytest.mark.skipif(
    not os.getenv("MINIMAX_API_KEY"),
    reason="MINIMAX_API_KEY not set",
)


class TestMiniMaxIntegration:
    """Integration tests that hit the real MiniMax API."""

    def test_minimax_basic_completion(self):
        """Tests a basic completion with the MiniMax default model."""
        llm = build_llm_via_langchain("minimax", None)
        response = llm.invoke("Say hello in one word.")
        assert response.content
        assert len(response.content) > 0

    def test_minimax_m25_highspeed(self):
        """Tests completion with MiniMax-M2.5-highspeed model."""
        llm = build_llm_via_langchain("minimax", "MiniMax-M2.5-highspeed")
        response = llm.invoke("What is 2+2? Answer with just the number.")
        assert response.content
        assert "4" in response.content

    def test_minimax_streaming(self):
        """Tests streaming with MiniMax provider."""
        llm = build_llm_via_langchain("minimax", None)
        chunks = list(llm.stream("Count from 1 to 3."))
        assert len(chunks) > 0
        full_text = "".join(c.content for c in chunks)
        assert len(full_text) > 0
