import base64
import email
import email.policy
import io
import json
import tempfile
import unittest
import urllib.error
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import desktop_app
import integrations
import online_ai
import voice_io


class _DownloadResponse:
    def __init__(
        self,
        chunks: list[bytes],
        url: str = "https://example.test/file.txt",
        headers: dict | None = None,
    ) -> None:
        self._chunks = iter(chunks)
        self.headers = _ResponseHeaders(headers or {})
        self._url = url

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def geturl(self) -> str:
        return self._url

    def read(self, _size: int = -1) -> bytes:
        return next(self._chunks, b"")


class _ResponseHeaders(dict):
    def get_content_charset(self) -> str:
        return "utf-8"


class Milestone7Tests(unittest.TestCase):
    def test_api_keys_are_selected_by_provider(self) -> None:
        with patch.dict("os.environ", {"OPENAI_API_KEY": "openai-key", "GEMINI_API_KEY": "gemini-key"}):
            self.assertEqual(online_ai.api_key_for("openai"), "openai-key")
            self.assertEqual(online_ai.api_key_for("gemini"), "gemini-key")
        with patch.dict("os.environ", {}, clear=True):
            self.assertIsNone(online_ai.api_key_for("openai"))

    def test_provider_stream_payload_extractors(self) -> None:
        openai_data = {"choices": [{"delta": {"content": "hello"}}]}
        gemini_data = {"candidates": [{"content": {"parts": [{"text": "hello"}, {"text": "!"}]}}]}
        self.assertEqual(online_ai._openai_content(openai_data), "hello")
        self.assertEqual(online_ai._gemini_content(gemini_data), "hello!")
        self.assertTrue(online_ai._is_quota_error(429, "RESOURCE_EXHAUSTED"))
        self.assertTrue(online_ai._is_quota_error(403, "Quota exceeded"))
        self.assertFalse(online_ai._is_quota_error(401, "Invalid API key"))

    def test_provider_falls_back_when_primary_is_quota_limited(self) -> None:
        fallback_notice: list[tuple[str, str]] = []
        tokens: list[str] = []
        with (
            patch.object(online_ai, "api_key_for", return_value="configured"),
            patch.object(
                online_ai,
                "stream_reply",
                side_effect=[
                    online_ai.OnlineAIError(
                        "Gemini quota exhausted",
                        provider="gemini",
                        status_code=429,
                        quota_exhausted=True,
                    ),
                    ("Reply from ChatGPT", False),
                ],
            ) as stream,
        ):
            result = online_ai.stream_reply_with_fallback(
                [{"role": "user", "content": "hello"}],
                "gemini",
                on_token=tokens.append,
                on_fallback=lambda primary, secondary: fallback_notice.append((primary, secondary)),
            )
        self.assertEqual(result, ("Reply from ChatGPT", False))
        self.assertEqual(stream.call_args_list[1].args[1], "openai")
        self.assertEqual(fallback_notice, [("gemini", "openai")])

    def test_provider_does_not_fallback_for_other_errors_or_partial_reply(self) -> None:
        with (
            patch.object(online_ai, "api_key_for", return_value="configured"),
            patch.object(
                online_ai,
                "stream_reply",
                side_effect=online_ai.OnlineAIError(
                    "Gemini authentication failed",
                    provider="gemini",
                    status_code=401,
                ),
            ) as stream,
        ):
            with self.assertRaises(online_ai.OnlineAIError):
                online_ai.stream_reply_with_fallback([], "gemini")
        stream.assert_called_once()

        def _partial_then_quota(_messages, provider, _cancel_event, on_token):
            if provider == "gemini":
                on_token("partial")
                raise online_ai.OnlineAIError(
                    "quota exhausted",
                    provider="gemini",
                    status_code=429,
                    quota_exhausted=True,
                )
            return "fallback", False

        with (
            patch.object(online_ai, "api_key_for", return_value="configured"),
            patch.object(online_ai, "stream_reply", side_effect=_partial_then_quota) as stream,
        ):
            with self.assertRaisesRegex(online_ai.OnlineAIError, "partial reply"):
                online_ai.stream_reply_with_fallback([], "gemini")
        self.assertEqual(stream.call_count, 1)

    def test_whatsapp_export_normalizes_multiline_messages(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "chat.txt"
            path.write_text(
                "12/24/2026, 9:15 PM - Alex: First line\ncontinued line\n"
                "12/24/2026, 9:16 PM - Sam: Reply\n",
                encoding="utf-8",
            )
            result = integrations.whatsapp_export_text(path)
        self.assertIn("Alex: First line continued line", result)
        self.assertIn("Sam: Reply", result)

    def test_gmail_search_reads_a_bounded_set_of_messages(self) -> None:
        body = base64.urlsafe_b64encode(b"Email body").decode("ascii").rstrip("=")
        listing = {"messages": [{"id": str(index)} for index in range(8)]}

        def fake_get(url: str, _token: str) -> dict:
            if "?q=" in url:
                return listing
            return {
                "payload": {
                    "headers": [
                        {"name": "From", "value": "sender@example.test"},
                        {"name": "Subject", "value": "Status"},
                    ],
                    "mimeType": "text/plain",
                    "body": {"data": body},
                },
                "snippet": "Status update",
            }

        with (
            patch.object(integrations, "_read_installed_client", return_value={}),
            patch.object(integrations, "_access_token", return_value="token"),
            patch.object(integrations, "_gmail_get", side_effect=fake_get) as gmail_get,
        ):
            result = integrations.search_gmail("client.json", "is:unread")
        self.assertEqual(len(result), integrations.MAX_EMAILS_PER_SEARCH)
        self.assertEqual(result[0]["subject"], "Status")
        self.assertEqual(result[0]["body"], "Email body")
        self.assertEqual(gmail_get.call_count, 1 + integrations.MAX_EMAILS_PER_SEARCH)

    def test_gmail_draft_posts_only_to_drafts_endpoint(self) -> None:
        response = _DownloadResponse([b'{"id":"draft-123"}'])
        with (
            patch.object(integrations, "_read_installed_client", return_value={}),
            patch.object(integrations, "_access_token", return_value="token") as access_token,
            patch("integrations.urllib.request.urlopen", return_value=response) as urlopen,
        ):
            draft_id = integrations.create_gmail_draft(
                "client.json",
                "Alex <alex@example.test>",
                "Project update",
                "Hello Alex,\nThe update is ready.",
            )

        self.assertEqual(draft_id, "draft-123")
        access_token.assert_called_once_with(
            {},
            None,
            required_scopes=(
                integrations.GMAIL_READONLY_SCOPE,
                integrations.GMAIL_COMPOSE_SCOPE,
            ),
        )
        request = urlopen.call_args.args[0]
        self.assertEqual(request.method, "POST")
        self.assertTrue(request.full_url.endswith("/users/me/drafts"))
        self.assertNotIn("/send", request.full_url)
        payload = json.loads(request.data)
        raw = payload["message"]["raw"]
        decoded = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
        message = email.message_from_bytes(decoded, policy=email.policy.default)
        self.assertEqual(message["To"], "Alex <alex@example.test>")
        self.assertEqual(message["Subject"], "Project update")
        self.assertIn("The update is ready.", message.get_content())

    def test_gmail_draft_validates_before_request(self) -> None:
        with patch("integrations.urllib.request.urlopen") as urlopen:
            with self.assertRaises(integrations.IntegrationError):
                integrations.create_gmail_draft(
                    "client.json",
                    "not an address",
                    "Subject",
                    "Body",
                )
        urlopen.assert_not_called()

    def test_gmail_draft_requests_new_scopes_when_cached_token_is_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            token_path = Path(temp_dir) / "token.json"
            token_path.write_text(json.dumps({
                "client_id": "client-id",
                "refresh_token": "refresh-token",
                "access_token": "old-token",
                "expires_at": 9999999999,
                "granted_scopes": [integrations.GMAIL_READONLY_SCOPE],
            }), encoding="utf-8")
            refreshed = {
                "client_id": "client-id",
                "refresh_token": "new-refresh",
                "access_token": "new-token",
                "expires_at": 9999999999,
                "granted_scopes": [
                    integrations.GMAIL_READONLY_SCOPE,
                    integrations.GMAIL_COMPOSE_SCOPE,
                ],
            }
            with (
                patch.object(integrations, "_token_file", return_value=token_path),
                patch.object(integrations, "_authorize", return_value=refreshed) as authorize,
            ):
                access_token = integrations._access_token(
                    {
                        "client_id": "client-id",
                        "client_secret": "secret",
                        "token_uri": "https://accounts.example.test/token",
                    },
                    None,
                    required_scopes=(
                        integrations.GMAIL_READONLY_SCOPE,
                        integrations.GMAIL_COMPOSE_SCOPE,
                    ),
                )
        self.assertEqual(access_token, "new-token")
        authorize.assert_called_once_with(
            {
                "client_id": "client-id",
                "client_secret": "secret",
                "token_uri": "https://accounts.example.test/token",
            },
            None,
            (
                integrations.GMAIL_READONLY_SCOPE,
                integrations.GMAIL_COMPOSE_SCOPE,
            ),
        )

    def test_download_writes_only_after_https_response_and_preserves_old_file_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "download.txt"
            with patch(
                "integrations.urllib.request.urlopen",
                return_value=_DownloadResponse([b"safe ", b"file"]),
            ):
                written = integrations.download_https_file(
                    "https://example.test/file.txt",
                    destination,
                )
            self.assertEqual(written, 9)
            self.assertEqual(destination.read_bytes(), b"safe file")

            destination.write_bytes(b"keep existing")
            error = urllib.error.HTTPError(
                "https://example.test/missing",
                404,
                "not found",
                {},
                io.BytesIO(b""),
            )
            with patch("integrations.urllib.request.urlopen", side_effect=error):
                with self.assertRaises(integrations.IntegrationError):
                    integrations.download_https_file(
                        "https://example.test/missing",
                        destination,
                    )
            self.assertEqual(destination.read_bytes(), b"keep existing")
            error.close()

    def test_download_rejects_non_https_urls(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(integrations.IntegrationError):
                integrations.download_https_file(
                    "http://example.test/file.txt",
                    Path(temp_dir) / "file.txt",
                )

    def test_webpage_fetch_strips_scripts_and_returns_readable_text(self) -> None:
        html = b"<html><title>News</title><script>do not include</script><p>Visible story</p></html>"
        response = _DownloadResponse(
            [html],
            headers={"Content-Type": "text/html; charset=utf-8"},
        )
        with patch("integrations.urllib.request.urlopen", return_value=response):
            title, text = integrations.fetch_webpage_text("https://example.test/news")
        self.assertEqual(title, "News")
        self.assertEqual(text, "News Visible story")

    def test_wake_name_is_matched_as_a_word_and_removed_from_command(self) -> None:
        self.assertEqual(voice_io._text_after_wake_name("Hey Aura, open Notepad", "Aura"), "open Notepad")
        self.assertIsNone(voice_io._text_after_wake_name("aural painting", "Aura"))
        self.assertEqual(voice_io._remove_wake_name("Aura, tell me a joke", "Aura"), "tell me a joke")

    def test_audio_is_resampled_to_the_whisper_rate(self) -> None:
        source = np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32)
        result = voice_io._resample_mono(source, 8000, 16000)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(len(result), 8)
        self.assertAlmostEqual(float(result[2]), 1.0)

    def test_silence_is_not_sent_to_whisper(self) -> None:
        recorder = voice_io.PushToTalkRecorder()
        text, status = recorder.transcribe_array(
            np.zeros(voice_io.SAMPLE_RATE, dtype=np.float32)
        )
        self.assertEqual(text, "")
        self.assertIn("No clear microphone audio", status)

    def test_default_whisper_is_small_multilingual_cpu_int8(self) -> None:
        recorder = voice_io.PushToTalkRecorder()
        with patch("faster_whisper.WhisperModel") as whisper_model:
            recorder._get_whisper_model()
        self.assertEqual(recorder.model_size, "small")
        whisper_model.assert_called_once_with(
            "small",
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )

    def test_jiya_does_not_start_with_the_hey_jarvis_model(self) -> None:
        app = desktop_app.AssistantDesktopApp.__new__(desktop_app.AssistantDesktopApp)
        app.recorder = SimpleNamespace(muted=False)
        app.wake_model_name = voice_io.DEFAULT_WAKE_MODEL
        app.custom_wake_model_path = None
        with patch.object(voice_io, "WakeWordListener") as listener:
            started, status = app._start_voice_wake()
        self.assertFalse(started)
        self.assertIn("does not detect Jiya", status)
        listener.assert_not_called()

    def test_hinglish_transcription_uses_language_autodetection(self) -> None:
        recorder = voice_io.PushToTalkRecorder()
        model = Mock()
        model.transcribe.return_value = (
            [SimpleNamespace(text="kal ka reminder dikhao")],
            SimpleNamespace(language="hi"),
        )
        with patch.object(recorder, "_get_whisper_model", return_value=model):
            text, status = recorder.transcribe_array(
                np.full(voice_io.SAMPLE_RATE, 0.02, dtype=np.float32)
            )
        self.assertEqual(text, "kal ka reminder dikhao")
        self.assertEqual(status, "Transcribed (hi)")
        self.assertIsNone(model.transcribe.call_args.kwargs["language"])

    def test_voice_settings_updates_preserve_existing_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            settings_path = Path(temp_dir) / "settings.json"
            settings_path.write_text(json.dumps({"wake_name": "Aura"}), encoding="utf-8")
            with patch.object(desktop_app, "_voice_settings_path", return_value=settings_path):
                desktop_app._save_voice_settings({"input_device_index": 3})
            self.assertEqual(
                json.loads(settings_path.read_text(encoding="utf-8")),
                {"wake_name": "Aura", "input_device_index": 3},
            )


if __name__ == "__main__":
    unittest.main()
