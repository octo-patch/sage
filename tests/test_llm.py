"""Unit tests for sage/llm.py.

Dependencies:
pip install pytest
pip install pytest-mock
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from sage.llm import MINIMAX_BASE_URL, MINIMAX_DEFAULT_MODEL, build_llm_via_langchain


class TestBuildLlmViaLangchain:
    """Tests for the build_llm_via_langchain factory function."""

    # --- OpenAI ---

    @patch("sage.llm.ChatOpenAI")
    def test_openai_default_model(self, mock_chat_openai):
        """Tests that OpenAI provider uses gpt-4 as default model."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            build_llm_via_langchain("openai", None)
        mock_chat_openai.assert_called_once_with(model="gpt-4")

    @patch("sage.llm.ChatOpenAI")
    def test_openai_custom_model(self, mock_chat_openai):
        """Tests that OpenAI provider respects custom model."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            build_llm_via_langchain("openai", "gpt-4o")
        mock_chat_openai.assert_called_once_with(model="gpt-4o")

    def test_openai_missing_api_key(self):
        """Tests that OpenAI raises when API key is missing."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("OPENAI_API_KEY", None)
            with pytest.raises(ValueError, match="OPENAI_API_KEY"):
                build_llm_via_langchain("openai", None)

    # --- Anthropic ---

    @patch("sage.llm.ChatAnthropic")
    def test_anthropic_default_model(self, mock_chat_anthropic):
        """Tests that Anthropic provider uses claude-3-opus as default model."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            build_llm_via_langchain("anthropic", None)
        mock_chat_anthropic.assert_called_once_with(model="claude-3-opus-20240229")

    @patch("sage.llm.ChatAnthropic")
    def test_anthropic_custom_model(self, mock_chat_anthropic):
        """Tests that Anthropic provider respects custom model."""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}):
            build_llm_via_langchain("anthropic", "claude-3-5-sonnet-20240620")
        mock_chat_anthropic.assert_called_once_with(model="claude-3-5-sonnet-20240620")

    def test_anthropic_missing_api_key(self):
        """Tests that Anthropic raises when API key is missing."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
                build_llm_via_langchain("anthropic", None)

    # --- MiniMax ---

    @patch("sage.llm.ChatOpenAI")
    def test_minimax_default_model(self, mock_chat_openai):
        """Tests that MiniMax provider uses MiniMax-M2.7 as default model."""
        with patch.dict(os.environ, {"MINIMAX_API_KEY": "test-minimax-key"}):
            build_llm_via_langchain("minimax", None)
        mock_chat_openai.assert_called_once_with(
            model=MINIMAX_DEFAULT_MODEL,
            api_key="test-minimax-key",
            base_url=MINIMAX_BASE_URL,
        )

    @patch("sage.llm.ChatOpenAI")
    def test_minimax_custom_model(self, mock_chat_openai):
        """Tests that MiniMax provider respects a custom model name."""
        with patch.dict(os.environ, {"MINIMAX_API_KEY": "test-minimax-key"}):
            build_llm_via_langchain("minimax", "MiniMax-M2.5-highspeed")
        mock_chat_openai.assert_called_once_with(
            model="MiniMax-M2.5-highspeed",
            api_key="test-minimax-key",
            base_url=MINIMAX_BASE_URL,
        )

    def test_minimax_missing_api_key(self):
        """Tests that MiniMax raises when API key is missing."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("MINIMAX_API_KEY", None)
            with pytest.raises(ValueError, match="MINIMAX_API_KEY"):
                build_llm_via_langchain("minimax", None)

    @patch("sage.llm.ChatOpenAI")
    def test_minimax_uses_correct_base_url(self, mock_chat_openai):
        """Tests that MiniMax provider sets the correct API base URL."""
        with patch.dict(os.environ, {"MINIMAX_API_KEY": "key123"}):
            build_llm_via_langchain("minimax", None)
        call_kwargs = mock_chat_openai.call_args[1]
        assert call_kwargs["base_url"] == "https://api.minimax.io/v1"

    @patch("sage.llm.ChatOpenAI")
    def test_minimax_passes_api_key(self, mock_chat_openai):
        """Tests that MiniMax provider passes the API key from environment."""
        with patch.dict(os.environ, {"MINIMAX_API_KEY": "my-secret-key"}):
            build_llm_via_langchain("minimax", None)
        call_kwargs = mock_chat_openai.call_args[1]
        assert call_kwargs["api_key"] == "my-secret-key"

    @patch("sage.llm.ChatOpenAI")
    def test_minimax_returns_chat_openai_instance(self, mock_chat_openai):
        """Tests that MiniMax provider returns a ChatOpenAI instance."""
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance
        with patch.dict(os.environ, {"MINIMAX_API_KEY": "test-key"}):
            result = build_llm_via_langchain("minimax", None)
        assert result is mock_instance

    # --- Ollama ---

    @patch("sage.llm.ChatOllama")
    def test_ollama_default_model(self, mock_chat_ollama):
        """Tests that Ollama provider uses llama3.1 as default model."""
        build_llm_via_langchain("ollama", None)
        mock_chat_ollama.assert_called_once_with(model="llama3.1")

    @patch("sage.llm.ChatOllama")
    def test_ollama_custom_model(self, mock_chat_ollama):
        """Tests that Ollama provider respects custom model."""
        build_llm_via_langchain("ollama", "mistral")
        mock_chat_ollama.assert_called_once_with(model="mistral")

    # --- Unknown provider ---

    def test_unknown_provider_raises(self):
        """Tests that an unknown provider raises ValueError."""
        with pytest.raises(ValueError, match="Unrecognized LLM provider"):
            build_llm_via_langchain("unknown", None)

    # --- Constants ---

    def test_minimax_base_url_constant(self):
        """Tests that the MiniMax base URL constant is correct."""
        assert MINIMAX_BASE_URL == "https://api.minimax.io/v1"

    def test_minimax_default_model_constant(self):
        """Tests that the MiniMax default model constant is correct."""
        assert MINIMAX_DEFAULT_MODEL == "MiniMax-M2.7"
