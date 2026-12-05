import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx

import company_supportbot.config as config
from company_supportbot.api import routes_core, routes_eval
from company_supportbot.generation import service
from company_supportbot.schemas import ChatRequest


def _rate_limit_error(message, headers=None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request, headers=headers or {})
    return service.RateLimitError(message, response=response, body=None)


@unittest.skipUnless(service.GROQ_AVAILABLE, "Install the groq extra to run these tests")
class GroqProviderTests(unittest.TestCase):
    @patch("company_supportbot.generation.service.RateLimitedChatGroq")
    def test_generation_uses_model_low_temperature_and_shared_rate_limit(
        self, groq_model
    ):
        groq_model.return_value.invoke.return_value = SimpleNamespace(
            content="A concise answer."
        )

        with patch.object(service, "GROQ_AVAILABLE", True):
            text, stats = service.generate_groq(
                "question", "system prompt", api_key="test-key", max_tokens=64
            )

        self.assertEqual(text, "A concise answer.")
        self.assertEqual(stats["provider"], "groq")
        kwargs = groq_model.call_args.kwargs
        self.assertEqual(kwargs["model"], config.GROQ_MODEL)
        self.assertEqual(kwargs["api_key"], "test-key")
        self.assertEqual(kwargs["temperature"], 0.1)
        self.assertEqual(kwargs["reasoning_effort"], "low")
        self.assertEqual(kwargs["max_tokens"], 64)
        self.assertEqual(kwargs["max_retries"], 0)
        self.assertIs(kwargs["rate_limiter"], service.GROQ_RATE_LIMITER)
        self.assertAlmostEqual(
            service.GROQ_RATE_LIMITER.requests_per_second,
            config.GROQ_REQUESTS_PER_MINUTE / 60,
        )
        self.assertEqual(service.GROQ_RATE_LIMITER.max_bucket_size, 1)

    @patch("company_supportbot.generation.service.RateLimitedChatGroq")
    def test_qwen_provider_uses_its_model_and_rpm_limit(self, groq_model):
        groq_model.return_value.invoke.return_value = SimpleNamespace(
            content="A concise answer."
        )

        with patch.object(service, "GROQ_AVAILABLE", True):
            text, stats = service.generate(
                "groq_qwen", "question", "system prompt", api_key="test-key"
            )

        self.assertEqual(text, "A concise answer.")
        self.assertEqual(stats["provider"], "groq_qwen")
        self.assertEqual(stats["model"], config.GROQ_QWEN_MODEL)
        kwargs = groq_model.call_args.kwargs
        self.assertEqual(kwargs["model"], config.GROQ_QWEN_MODEL)
        self.assertIs(kwargs["rate_limiter"], service.GROQ_QWEN_RATE_LIMITER)
        self.assertAlmostEqual(
            service.GROQ_QWEN_RATE_LIMITER.requests_per_second,
            config.GROQ_QWEN_REQUESTS_PER_MINUTE / 60,
        )

    def test_chat_route_accepts_groq(self):
        with (
            patch.object(
                routes_core, "generate", return_value=("answer", {"provider": "groq"})
            ) as generate,
            patch.object(routes_core, "record_query"),
        ):
            response = routes_core.chat(
                ChatRequest(
                    question="Hello?",
                    mode="chat",
                    provider="groq",
                    api_key="chat-key",
                )
            )

        self.assertEqual(response["provider"], "groq")
        self.assertEqual(generate.call_args.args[0], "groq")
        self.assertEqual(generate.call_args.args[-1], "chat-key")

    def test_chat_route_accepts_groq_qwen(self):
        with (
            patch.object(
                routes_core,
                "generate",
                return_value=("answer", {"provider": "groq_qwen"}),
            ) as generate,
            patch.object(routes_core, "record_query"),
        ):
            response = routes_core.chat(
                ChatRequest(
                    question="Hello?",
                    mode="chat",
                    provider="groq_qwen",
                    api_key="chat-key",
                )
            )

        self.assertEqual(response["provider"], "groq_qwen")
        self.assertEqual(generate.call_args.args[0], "groq_qwen")

@unittest.skipUnless(service.GROQ_AVAILABLE, "Install the groq extra to run these tests")
class GroqRateLimitRetryTests(unittest.TestCase):
    def test_retry_delay_uses_server_header_or_message(self):
        header_error = _rate_limit_error(
            "rate limit", {"retry-after-ms": "7140", "retry-after": "8"}
        )
        message_error = _rate_limit_error("Please try again in 7.14s.")

        self.assertEqual(service._groq_retry_delay(header_error, 0), 7.14)
        self.assertEqual(service._groq_retry_delay(message_error, 0), 7.14)

    def test_sync_retry_reacquires_rpm_limiter_and_surfaces_exhaustion(self):
        limiter = SimpleNamespace(acquire=Mock())
        error = _rate_limit_error("Please try again in 0.25s.")
        call = Mock(side_effect=[error, "recovered"])

        with patch.object(service.time, "sleep") as sleep:
            result = service._run_groq_call(call, limiter)

        self.assertEqual(result, "recovered")
        sleep.assert_called_once_with(0.25)
        limiter.acquire.assert_called_once_with()

        exhausted = Mock(side_effect=error)
        limiter.acquire.reset_mock()
        with patch.object(service.time, "sleep"), self.assertRaises(
            service.RateLimitError
        ) as raised:
            service._run_groq_call(exhausted, limiter)
        self.assertIs(raised.exception, error)
        self.assertEqual(exhausted.call_count, service.GROQ_RATE_LIMIT_RETRIES + 1)
        self.assertEqual(limiter.acquire.call_count, service.GROQ_RATE_LIMIT_RETRIES)


@unittest.skipUnless(service.GROQ_AVAILABLE, "Install the groq extra to run these tests")
class GroqAsyncRateLimitRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_retry_reacquires_rpm_limiter(self):
        limiter = SimpleNamespace(aacquire=AsyncMock())
        call = AsyncMock(
            side_effect=[
                _rate_limit_error("Please try again in 0.5s."),
                "recovered",
            ]
        )

        with patch.object(service.asyncio, "sleep", new_callable=AsyncMock) as sleep:
            result = await service._run_async_groq_call(call, limiter)

        self.assertEqual(result, "recovered")
        sleep.assert_awaited_once_with(0.5)
        limiter.aacquire.assert_awaited_once_with()


if __name__ == "__main__":
    unittest.main()
