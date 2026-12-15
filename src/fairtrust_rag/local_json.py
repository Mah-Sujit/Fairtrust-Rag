
"""Local structured inference through Ollama."""

import json
import urllib.error
import urllib.request


class OllamaJSON:

    def __init__(
        self,
        model="llama3.2:3b",
        base_url="http://localhost:11434",
        timeout_seconds=120,
        opener=None,
    ):

        self.model = model

        self.url = (
            base_url.rstrip("/") + "/api/generate"
        )

        self.timeout_seconds = timeout_seconds

        self.opener = (
            opener or urllib.request.urlopen
        )

    def request(self, system, payload):

        body = {
            "model": self.model,

            "system": system,

            "prompt": json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            ),

            "format": "json",

            "stream": False,

            "options": {
                "temperature": 0,
                "num_ctx": 8192,
                "num_predict": 1024,
            },
        }

        request = urllib.request.Request(
            self.url,

            data=json.dumps(
                body
            ).encode("utf-8"),

            headers={
                "Content-Type": "application/json"
            },

            method="POST",
        )

        try:

            with self.opener(
                request,
                timeout=self.timeout_seconds,
            ) as response:

                envelope = json.loads(
                    response.read().decode("utf-8")
                )

        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as exc:

            # Abort an unavailable-model experiment
            # rather than recording misleading results.
            raise RuntimeError(
                "Ollama inference failed. Verify that "
                "the service and model are available."
            ) from exc

        if not isinstance(envelope, dict):
            raise ValueError("Invalid Ollama response")

        raw = envelope.get("response")

        if not isinstance(raw, str):
            raise ValueError("Missing model response")

        result = json.loads(raw)

        if not isinstance(result, dict):
            raise ValueError(
                "Expected a JSON object"
            )

        return result
