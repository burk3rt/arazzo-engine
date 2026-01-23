"""LiteLLM-based service for enhancing workflow analysis and generation."""

import os
from typing import Any

import litellm
from litellm import completion

from ..utils.config import get_config
from ..utils.logging import get_logger
from .base_llm_service import BaseLLMService, DateTimeEncoder

logger = get_logger(__name__)


class LiteLLMService(BaseLLMService):
    """LiteLLM-based service for enhancing workflow analysis and generation.

    This class provides methods to interact with any LLM provider supported by LiteLLM
    for analyzing OpenAPI endpoints and generating enhanced workflows.
    """

    def __init__(
        self,
        # Default to None to indicate we'll use config values
        llm_model: str | None = None,
        api_key: str | None = None,
        llm_provider: str | None = None,
        temperature: float | None = None,
    ):
        """Initialize the LiteLLM service.

        Args:
            model: Model name to use (e.g., "gemini/gemini-2.5-flash-preview-05-20", "gpt-4o", "claude-3-sonnet-20240229").
                   If not provided, will use the model from config.toml.
            provider: LLM provider to use ("gemini", "anthropic", "openai").
                     If not provided, will use the provider from config.toml.
            temperature: Temperature for response generation (0.0-1.0).
            api_key: API key for the model provider. If not provided, LiteLLM will check
                    environment variables automatically.
        """
        # Get default values from config
        config = get_config()

        if llm_model and not llm_provider:
            raise ValueError("LLM model provided through CLI arg without LLM provider")

        if llm_provider and not llm_model:
            raise ValueError("LLM provider provided through CLI arg without LLM model")

        # Set provider (CLI arg > config)
        self.llm_provider = llm_provider or config.llm.llm_provider

        # Set model (CLI arg > config)
        self.llm_model = llm_model or config.llm.llm_model

        self.temperature = temperature or 0.1

        # Initialize fallback_models to prevent attribute errors
        self.fallback_models = []

        # Get API key from parameter or environment
        self.api_key = api_key or os.getenv(f"{self.llm_provider.upper()}_API_KEY")

        # Configure LiteLLM
        litellm.drop_params = True
        litellm.set_verbose = False

        if self.api_key:
            logger.info(f"Using API key for {self.llm_provider}")
        else:
            # Log warning if no API key is found
            logger.warning(
                f"No API key provided for {self.llm_provider} LLM service. "
                f"Please set the {self.llm_provider.upper()}_API_KEY environment variable."
            )

        logger.info(
            f"Initialized LiteLLM service with model: {self.llm_model} (provider: {self.llm_provider})"
        )

    def is_available(self) -> bool:
        """Check if the LLM service is available.

        Returns:
            True if the service can make requests, False otherwise.
        """
        try:
            # Try a simple completion to test availability
            response = litellm.completion(
                model=self.llm_model,
                messages=[{"role": "user", "content": "Hello"}],
                temperature=0,
                max_tokens=1,  # Use minimal tokens for availability check
                api_key=self.api_key,
            )
            return response is not None
        except Exception as e:
            logger.warning(f"LLM service not available: {str(e)}")
            return False

    def _make_request(self, prompt: str, log_prefix: str = "request") -> str:
        """Make a request to the LLM with fallback support.

        Args:
            prompt: The prompt to send to the LLM.
            log_prefix: Prefix for log files.

        Returns:
            The LLM response text.
        """
        messages = [{"role": "user", "content": prompt}]

        # Try primary model first
        models_to_try = [self.llm_model] + self.fallback_models

        for model in models_to_try:
            try:
                logger.info(f"Making request to {model}")

                response = completion(
                    model=model,
                    messages=messages,
                    temperature=self.temperature,
                    api_key=self.api_key,
                )

                response_text = response.choices[0].message.content

                # Handle None or empty response content
                if response_text is None:
                    logger.warning(
                        f"Model {model} returned None content, attempting retry with lower max_tokens"
                    )

                    # Retry with reduced max_tokens to avoid truncation
                    try:
                        retry_response = completion(
                            model=model,
                            messages=messages,
                            temperature=self.temperature,
                            max_tokens=10000,
                            api_key=self.api_key,
                        )

                        retry_text = retry_response.choices[0].message.content
                        if retry_text is not None:
                            logger.info("Retry successful with reduced max_tokens")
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
                logger.warning(f"Request failed for model {model}: {str(e)}")
                if model == models_to_try[-1]:  # Last model in list
                    raise Exception(f"All models failed. Last error: {str(e)}") from e
                continue
