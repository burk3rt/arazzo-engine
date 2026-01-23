"""Portkey-based LLM service for workflow analysis and generation.

This module provides an LLM service implementation using the Portkey AI Gateway,
which enables unified API access, observability, and reliability features.
"""

import os
from typing import Any

from ..utils.logging import get_logger
from .base_llm_service import BaseLLMService

logger = get_logger(__name__)


class PortkeyLLMService(BaseLLMService):
    """Portkey-based LLM service for workflow analysis and generation.

    This class provides methods to interact with LLM providers through the Portkey
    AI Gateway, offering features like unified API access, request logging,
    caching, and fallback routing.
    """

    def __init__(
        self,
        portkey_api_key: str | None = None,
        model: str = "claude-sonnet-4-20250514",
        virtual_key: str | None = None,
        config: str | None = None,
        temperature: float = 0.1,
        provider: str = "anthropic",
    ):
        """Initialize the Portkey LLM service.

        Args:
            portkey_api_key: Portkey API key. If not provided, will use PORTKEY_API_KEY env var.
            model: Model name to use (e.g., "claude-sonnet-4-20250514", "gpt-4o").
            virtual_key: Portkey virtual key for the provider. If not provided,
                        will use PORTKEY_VIRTUAL_KEY env var.
            config: Portkey config ID for advanced routing. If not provided,
                   will use PORTKEY_CONFIG env var.
            temperature: Temperature for response generation (0.0-1.0).
            provider: LLM provider name (e.g., "anthropic", "openai").
        """
        try:
            from portkey_ai import Portkey
        except ImportError:
            raise ImportError(
                "portkey-ai package is not installed. "
                "Install it with: pip install portkey-ai"
            )

        self.portkey_api_key = portkey_api_key or os.getenv("PORTKEY_API_KEY")
        self.virtual_key = virtual_key or os.getenv("PORTKEY_VIRTUAL_KEY")
        self.config = config or os.getenv("PORTKEY_CONFIG")
        self.provider = provider
        self.model = model
        self.temperature = temperature

        # Determine which key to use for authentication
        # If no API key but virtual key is provided, use virtual key as the API key
        # This supports org setups where users only have virtual keys
        effective_api_key = self.portkey_api_key
        if not effective_api_key and self.virtual_key:
            effective_api_key = self.virtual_key
            logger.info("Using virtual key as API key (no separate PORTKEY_API_KEY provided)")

        if not effective_api_key:
            logger.warning(
                "No Portkey API key or virtual key provided. "
                "Please set PORTKEY_API_KEY or PORTKEY_VIRTUAL_KEY environment variable."
            )

        # Build Portkey client kwargs
        client_kwargs: dict[str, Any] = {
            "api_key": effective_api_key,
        }

        # Add virtual key separately if both API key and virtual key are provided
        if self.portkey_api_key and self.virtual_key:
            client_kwargs["virtual_key"] = self.virtual_key
            logger.info(f"Using Portkey virtual key for {self.provider}")

        # Add config if provided (for advanced routing configurations)
        if self.config:
            client_kwargs["config"] = self.config
            logger.info(f"Using Portkey config: {self.config}")

        # Initialize Portkey client
        self.client = Portkey(**client_kwargs)

        logger.info(
            f"Initialized Portkey service with model: {self.model} (provider: {self.provider})"
        )

    def is_available(self) -> bool:
        """Check if the Portkey LLM service is available.

        Returns:
            True if the service can make requests, False otherwise.
        """
        # Check if we have any form of authentication
        has_api_key = bool(self.portkey_api_key)
        has_virtual_key = bool(self.virtual_key)
        has_config = bool(self.config)

        # Valid configurations:
        # 1. API key + virtual key (standard setup)
        # 2. API key + config (advanced routing)
        # 3. Virtual key only (org setup where virtual key acts as API key)
        if not has_api_key and not has_virtual_key:
            logger.warning("No Portkey API key or virtual key configured")
            return False

        try:
            # Try a simple completion to test availability
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=1,
            )
            return response is not None and hasattr(response, "choices")
        except Exception as e:
            logger.warning(f"Portkey service not available: {str(e)}")
            return False

    def _make_request(self, prompt: str, log_prefix: str = "request") -> str:
        """Make a request to the LLM through Portkey.

        Args:
            prompt: The prompt to send to the LLM.
            log_prefix: Prefix for log files.

        Returns:
            The LLM response text.
        """
        try:
            logger.info(f"Making Portkey request to {self.model}")

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=8000,
                temperature=self.temperature,
            )

            response_text = response.choices[0].message.content

            # Handle None or empty response content
            if response_text is None:
                logger.warning("Portkey returned None content, attempting retry")

                # Retry with reduced max_tokens
                try:
                    retry_response = self.client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=10000,
                        temperature=self.temperature,
                    )

                    retry_text = retry_response.choices[0].message.content
                    if retry_text is not None:
                        logger.info("Retry successful")
                        response_text = retry_text
                    else:
                        logger.warning("Retry also returned None content")
                        response_text = ""

                    # Log retry usage statistics if available
                    if hasattr(retry_response, "usage") and retry_response.usage:
                        logger.info(
                            f"Retry token usage - Prompt: {retry_response.usage.prompt_tokens}, "
                            f"Completion: {retry_response.usage.completion_tokens}, "
                            f"Total: {retry_response.usage.total_tokens}"
                        )
                except Exception as retry_e:
                    logger.warning(f"Retry failed: {str(retry_e)}")
                    response_text = ""

            # Log usage statistics if available
            if hasattr(response, "usage") and response.usage:
                logger.info(
                    f"Token usage - Prompt: {response.usage.prompt_tokens}, "
                    f"Completion: {response.usage.completion_tokens}, "
                    f"Total: {response.usage.total_tokens}"
                )

            return response_text

        except Exception as e:
            logger.error(f"Portkey request failed: {str(e)}")
            raise Exception(f"Portkey request failed: {str(e)}") from e
