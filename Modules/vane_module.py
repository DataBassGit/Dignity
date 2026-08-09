import json
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Optional, Dict, Any


class VaneAPIError(Exception):
    """Custom exception for errors returned by the Vane API."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class VaneResponse:
    """Represents the expected response format from Vane's API."""
    answer: str
    sources: list

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'VaneResponse':
        """Safely parses the JSON dictionary into the VaneResponse dataclass."""
        return cls(
            answer=data.get("message", "No response provided."),
            sources=data.get("sources", [])
        )


class VaneApiClient:
    """The primary client used by Dignity to interact with Vane's systems."""

    def __init__(self, api_key: str = "local_dev_key", base_url: str = "http://localhost:3000/api/",
                 timeout: Optional[int] = None):
        """
        Initializes the Vane API client.

        :param api_key: The API key required to authenticate with Vane. Defaults to "local_dev_key" for local environments, but can be overridden for remote secure instances.
        :param base_url: The base URL for Vane's API. Defaults to local Docker instance (http://localhost:3000/api/), but can be overridden for remote secure instances.
        :param timeout: Maximum time (in seconds) to wait for a response. Set to None to wait indefinitely.
        """
        if not api_key or not api_key.strip():
            raise ValueError("API Key must be provided.")

        self.api_key = api_key
        # Ensure base_url always ends with a trailing slash
        self.base_url = base_url if base_url.endswith('/') else f"{base_url}/"
        self.timeout = timeout

        # Setup standard headers for JSON requests
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        # Internal cache for model configuration
        self._chat_provider_id = None
        self._chat_model_key = None
        self._embedding_provider_id = None
        self._embedding_model_key = None

    def get_providers(self, debug: bool = False) -> Dict[str, Any]:
        """
        Retrieves available model providers and their generated UUIDs.
        CRITICAL: You must use the generated 'id' from this payload as your 'providerId'.
        """
        endpoint = f"{self.base_url}providers"
        req = urllib.request.Request(endpoint, headers=self.headers, method='GET')

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                response_data = json.loads(response.read().decode('utf-8'))
                if debug:
                    print(f"[DEBUG] FETCHED PROVIDERS:\n{json.dumps(response_data, indent=2)}\n")
                return response_data
        except Exception as e:
            raise VaneAPIError(f"Failed to fetch providers. Ensure Vane is running. Error: {str(e)}")

    def _ensure_models_loaded(self, debug: bool = False):
        """Automatically discovers and caches the correct provider UUIDs and model keys."""
        if self._chat_provider_id and self._embedding_provider_id:
            return  # Models are already cached, skip fetching

        if debug:
            print("[DEBUG] Auto-discovering providers and precise model keys...")

        providers_data = self.get_providers(debug=False)

        for provider in providers_data.get("providers", []):
            p_name = provider.get("name", "").lower()

            if p_name == "lmstudio":
                self._chat_provider_id = provider.get("id")
                chat_models = provider.get("chatModels", [])
                if chat_models:
                    gemma_model = next((m for m in chat_models if "gemma" in m.get("name", "").lower()), None)
                    self._chat_model_key = gemma_model.get("key") if gemma_model else chat_models[0].get("key")

            if p_name == "transformers":
                self._embedding_provider_id = provider.get("id")
                embed_models = provider.get("embeddingModels", [])
                if embed_models:
                    mini_model = next((m for m in embed_models if "minilm" in m.get("name", "").lower()), None)
                    self._embedding_model_key = mini_model.get("key") if mini_model else embed_models[0].get("key")

        # Fallbacks just in case the auto-detection misses
        if not self._chat_provider_id or not self._chat_model_key:
            for p in providers_data.get("providers", []):
                if p.get("chatModels"):
                    self._chat_provider_id = p.get("id")
                    self._chat_model_key = p.get("chatModels")[0].get("key")
                    break

        if not self._embedding_provider_id or not self._embedding_model_key:
            for p in providers_data.get("providers", []):
                if p.get("embeddingModels"):
                    self._embedding_provider_id = p.get("id")
                    self._embedding_model_key = p.get("embeddingModels")[0].get("key")
                    break

        if not self._chat_provider_id or not self._embedding_provider_id:
            raise VaneAPIError("Failed to auto-discover models. Check your Vane configuration.")

    def _execute_search(self,
                        question: str,
                        focus_mode: str,
                        sources: list,
                        custom_instructions: Optional[str] = None,
                        debug: bool = False) -> VaneResponse:
        """
        The core private search method. Handles loading models and formatting the payload.
        """
        # Ensure UUIDs and Keys are ready before building the payload
        self._ensure_models_loaded(debug=debug)

        endpoint = f"{self.base_url}search"

        payload = {
            "query": question,
            "focusMode": focus_mode,
            "sources": sources,
            "optimizationMode": "balanced",
            "history": [],
            "stream": False,
            "chatModel": {
                "providerId": self._chat_provider_id,
                "key": self._chat_model_key
            },
            "embeddingModel": {
                "providerId": self._embedding_provider_id,
                "key": self._embedding_model_key
            }
        }

        if custom_instructions:
            payload["systemInstructions"] = custom_instructions

        if debug:
            print("\n" + "=" * 50)
            print(f"[DEBUG] TARGET ENDPOINT : {endpoint}")
            print(f"[DEBUG] FOCUS MODE      : {focus_mode}")
            print(f"[DEBUG] JSON PAYLOAD    :\n{json.dumps(payload, indent=2)}")
            print("=" * 50 + "\n")

        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(endpoint, data=data, headers=self.headers, method='POST')

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                response_body = response.read().decode('utf-8')
                return VaneResponse.from_dict(json.loads(response_body))

        except urllib.error.HTTPError as e:
            error_body = e.read().decode('utf-8')
            raise VaneAPIError(f"HTTP {e.code}: {e.reason}. Details: {error_body}", status_code=e.code)
        except urllib.error.URLError as e:
            raise VaneAPIError(f"Network error communicating with Vane API: {e.reason}")
        except json.JSONDecodeError as e:
            raise VaneAPIError(f"Failed to parse the Vane API response: {str(e)}")

    # ====================================================================================
    # PUBLIC AGENT METHODS
    # ====================================================================================

    def web_search(self, question: str, custom_instructions: Optional[str] = None, debug: bool = False) -> VaneResponse:
        """Searches the general web."""
        return self._execute_search(question, "webSearch", ["web"], custom_instructions, debug)

    def academic_search(self, question: str, custom_instructions: Optional[str] = None,
                        debug: bool = False) -> VaneResponse:
        """Searches academic papers, arXiv, and journals."""
        return self._execute_search(question, "academicSearch", ["academic"], custom_instructions, debug)

    def youtube_search(self, question: str, custom_instructions: Optional[str] = None,
                       debug: bool = False) -> VaneResponse:
        """Searches YouTube videos and retrieves transcripts."""
        return self._execute_search(question, "youtubeSearch", ["web"], custom_instructions, debug)

    def reddit_search(self, question: str, custom_instructions: Optional[str] = None,
                      debug: bool = False) -> VaneResponse:
        """Searches Reddit threads and discussions."""
        return self._execute_search(question, "redditSearch", ["discussions"], custom_instructions, debug)

    def wolfram_search(self, question: str, custom_instructions: Optional[str] = None,
                       debug: bool = False) -> VaneResponse:
        """Queries Wolfram Alpha for mathematical calculations and factual data."""
        return self._execute_search(question, "wolframAlphaSearch", ["web"], custom_instructions, debug)

    def writing_assistant(self, question: str, custom_instructions: Optional[str] = None,
                          debug: bool = False) -> VaneResponse:
        """Bypasses web search to talk directly to the LLM (useful for coding/editing)."""
        return self._execute_search(question, "writingAssistant", ["web"], custom_instructions, debug)


# ====================================================================================
# DEMONSTRATION CODE
# ====================================================================================
if __name__ == "__main__":
    print("--- Dignity to Vane Integration Test ---")

    # 1. Initialize Client
    # Note: Model loading is now completely hidden and happens automatically!
    # Using default parameters for local development
    client = VaneApiClient()

    dignity_question = "What is the status of the current deployment matrix?"
    dignity_instructions = (
        "You are Vane, responding to a query from the Dignity system. "
        "Provide answers in a strictly technical and concise format. "
        "Always prefix the response with [DIGNITY-ACK]."
    )

    try:
        print("\n[Sending Web Search Request to Vane...]")

        # 2. Call the targeted agent directly.
        response = client.web_search(
            question=dignity_question,
            custom_instructions=dignity_instructions,
            debug=True
        )

        print("\n[Vane Answered]:\n")
        print(response.answer)
        print(f"\n[Sources Cited]: {len(response.sources)}")
        for source in response.sources:
            metadata = source.get("metadata", {})
            print(f" - {metadata.get('title', 'Unknown Title')} ({metadata.get('url', 'No URL')})")

    except VaneAPIError as ex:
        print(f"\n[API Error Caught]: {ex}")
    except Exception as ex:
        print(f"\n[Unexpected Error Caught]: {ex}")

    print("\n--- End of Execution ---")