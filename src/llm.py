from google import genai
from google.genai import errors, types

from config.settings import get_settings
from src.observability import logger


def make_gemini_client(api_key: str) -> genai.Client:
    """Gemini client that retries transient failures.

    With no retry_options the SDK makes a single attempt, so one
    503 ("high demand") fails the whole question. Timeouts and 5xx
    are retried with exponential backoff and jitter. 429 is not:
    the free tier's quota is per day, so retrying only delays the
    error.
    """

    settings = get_settings()

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=settings.gemini_retry_attempts,
                initial_delay=2.0,
                max_delay=20.0,
                http_status_codes=[408, 500, 502, 503, 504],
            ),
        ),
    )


def _should_fall_back(exc: errors.APIError) -> bool:
    # 5xx: the model is overloaded or down. 429: free-tier quota
    # is per model, so another model may still have some. Anything
    # else (e.g. 404 for a retired model name) is a config error
    # and should surface.
    return isinstance(exc, errors.ServerError) or exc.code == 429


def describe_gemini_error(exc: Exception) -> str:
    """User-facing explanation of why a Gemini call failed."""

    if isinstance(exc, errors.ServerError):
        return (
            "Gemini is overloaded or unavailable right now, including "
            "the fallback models. Try again in a minute."
        )

    if isinstance(exc, errors.APIError):
        # An invalid key comes back as 400 INVALID_ARGUMENT, not 401.
        if exc.code in (401, 403) or "API key" in (exc.message or ""):
            return (
                "Gemini rejected the API key. Check GEMINI_API_KEY in .env."
            )
        if exc.code == 429:
            return (
                "The Gemini quota is used up for the configured models. "
                "Wait for it to reset, or enable billing on the key."
            )
        if exc.code == 404:
            return (
                "Gemini model not found. Check GEMINI_MODEL and "
                "GEMINI_FALLBACK_MODELS in .env."
            )
        return f"Gemini returned an error ({exc.code} {exc.status})."

    return f"Unexpected error ({type(exc).__name__}); see the logs."


def generate_content(
    client: genai.Client,
    *,
    model: str,
    **kwargs,
) -> types.GenerateContentResponse:
    """client.models.generate_content, falling back to the models
    in GEMINI_FALLBACK_MODELS when `model` stays overloaded or out
    of quota after the client's own retries."""

    candidates = [model] + [
        name
        for name in get_settings().gemini_fallback_model_list
        if name != model
    ]
    last = len(candidates) - 1

    for i, candidate in enumerate(candidates):
        try:
            return client.models.generate_content(
                model=candidate,
                **kwargs,
            )
        except errors.APIError as exc:
            if i == last or not _should_fall_back(exc):
                raise
            logger.warning(
                "Gemini model %s failed (%s %s); falling back",
                candidate,
                exc.code,
                exc.status,
            )
