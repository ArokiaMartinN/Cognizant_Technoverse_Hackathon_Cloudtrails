"""
Configurable LLM Wrapper.
Supports Groq API (cloud), Ollama (local), and AWS Bedrock (cloud) as providers.
Switch via LLM_PROVIDER in config / .env.
"""

import json
import httpx
import logging
from typing import Optional
from utils.config import settings
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class LLMService:
    """Unified LLM interface that routes to Groq, Ollama, or Bedrock."""

    def __init__(self):
        self.provider = settings.LLM_PROVIDER
        logger.info(f"LLM provider initialized: {self.provider}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True
    )
    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None
    ) -> str:
        """
        Generate a response from the configured LLM.

        Args:
            prompt: The user prompt / question.
            system_prompt: System-level instructions for the LLM.
            temperature: Override for generation temperature.

        Returns:
            The raw text response from the LLM.
        """
        temp = temperature if temperature is not None else settings.LLM_TEMPERATURE

        if self.provider == "groq":
            return await self._call_groq(prompt, system_prompt, temp)
        elif self.provider == "ollama":
            return await self._call_ollama(prompt, system_prompt, temp)
        elif self.provider == "bedrock":
            return await self._call_bedrock(prompt, system_prompt, temp)
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

    async def _call_groq(
        self, prompt: str, system_prompt: str, temperature: float
    ) -> str:
        """Call Groq API (OpenAI-compatible endpoint)."""
        if not settings.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set. Please add it to your .env file."
            )

        url = f"{settings.GROQ_BASE_URL}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": settings.GROQ_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4096
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"]
            except httpx.HTTPStatusError as e:
                logger.error(f"Groq API error {e.response.status_code}: {e.response.text}")
                raise
            except Exception as e:
                logger.error(f"Groq call failed: {e}")
                raise

    async def _call_ollama(
        self, prompt: str, system_prompt: str, temperature: float
    ) -> str:
        """Call a local Ollama instance."""
        url = f"{settings.OLLAMA_BASE_URL}/api/generate"
        payload = {
            "model": settings.OLLAMA_MODEL,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 4096
            }
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                response = await client.post(url, json=payload)
                response.raise_for_status()
                result = response.json()
                return result.get("response", "")
            except httpx.ConnectError:
                logger.error(
                    f"Cannot connect to Ollama at {settings.OLLAMA_BASE_URL}. "
                    "Is Ollama running? Start it with: ollama serve"
                )
                raise ConnectionError(
                    f"Ollama is not reachable at {settings.OLLAMA_BASE_URL}. "
                    "Please ensure Ollama is running."
                )
            except Exception as e:
                logger.error(f"Ollama call failed: {e}")
                raise

    async def _call_bedrock(
        self, prompt: str, system_prompt: str, temperature: float
    ) -> str:
        """Call AWS Bedrock (Claude)."""
        try:
            import boto3

            bedrock = boto3.client(
                service_name="bedrock-runtime",
                region_name=settings.AWS_REGION
            )

            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 4096,
                "temperature": temperature,
                "system": system_prompt,
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            })

            response = bedrock.invoke_model(
                modelId=settings.BEDROCK_MODEL_ID,
                contentType="application/json",
                accept="application/json",
                body=body
            )

            result = json.loads(response["body"].read())
            return result["content"][0]["text"]

        except ImportError:
            raise ImportError("boto3 is required for Bedrock. Install: pip install boto3")
        except Exception as e:
            logger.error(f"Bedrock call failed: {e}")
            raise


# Singleton
llm_service = LLMService()
