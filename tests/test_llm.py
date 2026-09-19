import time
from types import SimpleNamespace

import pytest
from google.genai import errors

import src.llm
from config.settings import get_settings
from src.llm import (
    describe_gemini_error,
    generate_content,
    make_gemini_client,
)


def test_gemini_client_retries_503(monkeypatch):

    # Offline: the request layer is stubbed, and backoff sleeps
    # are skipped.
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    client = make_gemini_client(api_key="test-key")
    calls = []

    def overloaded(*_args, **_kwargs):
        calls.append(1)
        raise errors.ServerError(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE"}},
        )

    monkeypatch.setattr(
        client._api_client, "_request_once", overloaded
    )

    with pytest.raises(errors.ServerError):
        client.models.generate_content(
            model="gemini-3.6-flash",
            contents="hello",
        )

    assert len(calls) == get_settings().gemini_retry_attempts


def test_gemini_client_does_not_retry_quota_errors(monkeypatch):

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)

    client = make_gemini_client(api_key="test-key")
    calls = []

    def quota_exhausted(*_args, **_kwargs):
        calls.append(1)
        raise errors.ClientError(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}},
        )

    monkeypatch.setattr(
        client._api_client, "_request_once", quota_exhausted
    )

    with pytest.raises(errors.ClientError):
        client.models.generate_content(
            model="gemini-3.6-flash",
            contents="hello",
        )

    assert len(calls) == 1


def _fake_client(monkeypatch, failures):
    """Client whose models fail with failures[model] (an HTTP code),
    and settings with two fallback models."""

    monkeypatch.setattr(
        src.llm,
        "get_settings",
        lambda: SimpleNamespace(
            gemini_fallback_model_list=["fallback-a", "primary", "fallback-b"],
        ),
    )
    tried = []

    def fake_generate(*, model, **_kwargs):
        tried.append(model)
        code = failures.get(model)
        if code is None:
            return f"answer from {model}"
        error = errors.ServerError if code >= 500 else errors.ClientError
        raise error(code, {"error": {"code": code}})

    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=fake_generate)
    )
    return client, tried


@pytest.mark.parametrize("code", [503, 429])
def test_generate_content_falls_back(monkeypatch, code):

    client, tried = _fake_client(monkeypatch, {"primary": code})

    response = generate_content(client, model="primary", contents="hi")

    assert response == "answer from fallback-a"
    # The primary model is not tried twice when also listed as a fallback.
    assert tried == ["primary", "fallback-a"]


def test_generate_content_raises_when_all_models_fail(monkeypatch):

    client, tried = _fake_client(
        monkeypatch,
        {"primary": 503, "fallback-a": 503, "fallback-b": 429},
    )

    with pytest.raises(errors.ClientError):
        generate_content(client, model="primary", contents="hi")

    assert tried == ["primary", "fallback-a", "fallback-b"]


def test_generate_content_does_not_fall_back_on_bad_model(monkeypatch):

    # A retired or misspelled model name should surface, not be masked.
    client, tried = _fake_client(monkeypatch, {"primary": 404})

    with pytest.raises(errors.ClientError):
        generate_content(client, model="primary", contents="hi")

    assert tried == ["primary"]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (errors.ServerError(503, {"error": {"code": 503}}), "overloaded"),
        (
            errors.ClientError(
                400,
                {
                    "error": {
                        "code": 400,
                        "status": "INVALID_ARGUMENT",
                        "message": "API key not valid. Please pass a valid API key.",
                    }
                },
            ),
            "GEMINI_API_KEY",
        ),
        (errors.ClientError(429, {"error": {"code": 429}}), "quota"),
        (errors.ClientError(404, {"error": {"code": 404}}), "GEMINI_MODEL"),
        (ValueError("bad JSON"), "ValueError"),
    ],
)
def test_describe_gemini_error(error, expected):

    assert expected in describe_gemini_error(error)
