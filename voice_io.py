import os
import queue
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

SAMPLE_RATE = 16000
DEFAULT_STT_MODEL = "small"
DEFAULT_WAKE_MODEL = "hey_jarvis"
DEFAULT_WAKE_THRESHOLD = 0.5
WAKE_FRAME_SAMPLES = 1280
WAKE_VAD_THRESHOLD = 0.5
WAKE_SILENCE_SECONDS = 1.0
WAKE_NO_SPEECH_TIMEOUT = 3.0
WAKE_MAX_COMMAND_SECONDS = 12.0
BUILTIN_WAKE_MODELS = {
    "hey_jarvis": "Hey Jarvis",
    "alexa": "Alexa",
    "hey_mycroft": "Hey Mycroft",
}

_OPEN_WAKEWORD_CACHE: dict[tuple[str, str], tuple[Any, Any, str]] = {}
_OPEN_WAKEWORD_CACHE_LOCK = threading.Lock()


def _resample_mono(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    target_length = max(1, round(len(audio) * target_rate / source_rate))
    source_positions = np.arange(len(audio), dtype=np.float64)
    target_positions = np.arange(target_length, dtype=np.float64) * source_rate / target_rate
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


def list_input_devices() -> list[dict]:
    """Return available microphone input devices via sounddevice."""
    import sounddevice as sd

    devices = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) > 0:
            devices.append({"index": idx, "name": dev["name"]})
    return devices


def wake_model_cache_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "PersonalAssistant" / "models" / "openwakeword"
    return Path.home() / ".personal_assistant" / "models" / "openwakeword"


def wake_model_label(model_name: str, custom_model_path: str | None = None) -> str:
    if custom_model_path:
        stem = Path(custom_model_path).stem
        stem = re.sub(r"_v\d+(?:\.\d+)*$", "", stem)
        return stem.replace("_", " ").title()
    return BUILTIN_WAKE_MODELS.get(model_name, model_name.replace("_", " ").title())


def load_openwakeword_models(
    model_name: str = DEFAULT_WAKE_MODEL,
    custom_model_path: str | None = None,
    cache_dir: Path | None = None,
    on_status: Callable[[str], None] | None = None,
) -> tuple[Any, Any, str]:
    """Load a cached openWakeWord ONNX keyword model and Silero VAD."""
    model_path = Path(custom_model_path).expanduser() if custom_model_path else None
    if model_path is not None:
        if model_path.suffix.lower() != ".onnx" or not model_path.is_file():
            raise ValueError("Custom wake-word models must be an existing ONNX (.onnx) file.")
        cache_key = ("custom", str(model_path.resolve()))
    else:
        if model_name not in BUILTIN_WAKE_MODELS:
            raise ValueError(f"Unsupported bundled wake word: {model_name}")
        cache_key = ("builtin", model_name)

    with _OPEN_WAKEWORD_CACHE_LOCK:
        cached = _OPEN_WAKEWORD_CACHE.get(cache_key)
        if cached is not None:
            model, vad, prediction_key = cached
            model.reset()
            vad.reset_states()
            return model, vad, prediction_key

        import openwakeword
        from openwakeword.model import Model
        from openwakeword.utils import download_models

        target_dir = cache_dir or wake_model_cache_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        model_info = (
            openwakeword.MODELS[model_name]
            if model_path is None
            else openwakeword.MODELS[DEFAULT_WAKE_MODEL]
        )
        selected_model_url = model_info["download_url"].replace(".tflite", ".onnx")
        selected_model_path = (
            model_path
            if model_path is not None
            else target_dir / Path(selected_model_url).name
        )
        feature_paths = {
            name: target_dir / Path(info["download_url"].replace(".tflite", ".onnx")).name
            for name, info in openwakeword.FEATURE_MODELS.items()
        }
        vad_path = target_dir / Path(
            openwakeword.VAD_MODELS["silero_vad"]["download_url"]
        ).name
        required_paths = [*feature_paths.values(), vad_path, selected_model_path]
        missing_paths = [path for path in required_paths if not path.is_file()]
        if missing_paths:
            if on_status is not None:
                on_status("Downloading wake-word models for offline use...")
            download_name = (
                f"{model_name}_v0.1"
                if model_path is None
                else f"{DEFAULT_WAKE_MODEL}_v0.1"
            )
            download_models(
                model_names=[download_name],
                target_directory=str(target_dir),
            )
            missing_paths = [path for path in required_paths if not path.is_file()]
            if missing_paths:
                names = ", ".join(path.name for path in missing_paths)
                raise FileNotFoundError(f"openWakeWord did not create required model files: {names}")

        if on_status is not None:
            on_status("Loading wake-word and voice-activity models...")
        model = Model(
            wakeword_models=[str(selected_model_path)],
            inference_framework="onnx",
            melspec_model_path=str(feature_paths["melspectrogram"]),
            embedding_model_path=str(feature_paths["embedding"]),
        )
        vad = openwakeword.VAD(model_path=str(vad_path))
        prediction_key = selected_model_path.stem
        _OPEN_WAKEWORD_CACHE[cache_key] = (model, vad, prediction_key)
        return model, vad, prediction_key


class PushToTalkRecorder:
    """Offline microphone recorder + faster-whisper speech-to-text."""

    def __init__(self, model_size: str = DEFAULT_STT_MODEL, sample_rate: int = SAMPLE_RATE) -> None:
        self.model_size = model_size
        self.sample_rate = sample_rate
        self.device_index: int | None = None
        self.muted = False
        self.is_recording = False
        self._lock = threading.Lock()
        self._transcribe_lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._stream = None
        self._input_sample_rate = sample_rate
        self._whisper_model = None
        self._partial_stop = threading.Event()
        self._partial_thread: threading.Thread | None = None

    def _get_whisper_model(self):
        if self._whisper_model is not None:
            return self._whisper_model
        from faster_whisper import WhisperModel

        try:
            self._whisper_model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                local_files_only=True,
            )
        except Exception:
            # First-time download when not cached locally yet
            self._whisper_model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                local_files_only=False,
            )
        return self._whisper_model

    def preload_model(self) -> str:
        """Ensure the Whisper model is downloaded and cached for offline use."""
        with self._transcribe_lock:
            self._get_whisper_model()
        return self.model_size

    def start_recording(
        self,
        on_partial: Callable[[str], None] | None = None,
    ) -> tuple[bool, str]:
        """Begin capturing microphone audio unless muted or already recording."""
        if self.muted:
            return False, "Microphone is muted."
        with self._lock:
            if self.is_recording:
                return False, "Already recording."
            try:
                import sounddevice as sd

                if not list_input_devices():
                    return False, "No microphone input device detected."
                device_info = (
                    sd.query_devices(self.device_index, "input")
                    if self.device_index is not None
                    else sd.query_devices(kind="input")
                )
                input_sample_rate = int(device_info["default_samplerate"])
                self._input_sample_rate = input_sample_rate

                self._frames = []

                def _callback(indata, _frames, _time_info, _status):
                    if not self.muted and self.is_recording:
                        self._frames.append(
                            _resample_mono(
                                indata[:, 0],
                                input_sample_rate,
                                self.sample_rate,
                            )
                        )

                self._stream = sd.InputStream(
                    samplerate=input_sample_rate,
                    channels=1,
                    dtype="float32",
                    device=self.device_index,
                    callback=_callback,
                )
                self.is_recording = True
                self._stream.start()
                if on_partial is not None:
                    self._partial_stop = threading.Event()
                    self._partial_thread = threading.Thread(
                        target=self._transcribe_partials,
                        args=(on_partial, self._partial_stop),
                        daemon=True,
                    )
                    self._partial_thread.start()
                return True, "Listening..."
            except Exception as err:
                self.is_recording = False
                self._stream = None
                return False, f"Could not start microphone: {err}"

    def cancel_recording(self) -> None:
        """Stop capturing audio and discard buffered frames."""
        self._partial_stop.set()
        with self._lock:
            self.is_recording = False
            stream = self._stream
            self._stream = None
            self._frames = []
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self._join_partial_worker()

    def stop_and_transcribe(self) -> tuple[str, str]:
        """Stop recording and transcribe offline. Returns (text, status_or_error)."""
        self._partial_stop.set()
        with self._lock:
            if not self.is_recording:
                return "", "Not recording."
            self.is_recording = False
            stream = self._stream
            self._stream = None
            frames = list(self._frames)
            self._frames = []

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self._join_partial_worker()

        if not frames:
            return "", "No audio captured."

        audio = np.concatenate(frames).astype(np.float32)
        if len(audio) < int(self.sample_rate * 0.25):
            return "", "Recording too short."

        return self.transcribe_array(audio)

    def _join_partial_worker(self) -> None:
        thread = self._partial_thread
        self._partial_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def _transcribe_partials(
        self,
        on_partial: Callable[[str], None],
        stop_event: threading.Event,
    ) -> None:
        """Transcribe recent audio chunks while recording; final transcription remains authoritative."""
        cursor = 0
        last_text = ""
        overlap = int(self.sample_rate * 0.6)
        while not stop_event.wait(2.0):
            with self._lock:
                if not self.is_recording:
                    return
                frames = list(self._frames)
            if not frames:
                continue
            audio = np.concatenate(frames).astype(np.float32)
            end = len(audio)
            if end - cursor < int(self.sample_rate * 1.4):
                continue
            start = max(0, cursor - overlap)
            chunk = audio[start:end]
            cursor = end
            text, _status = self.transcribe_array(chunk)
            if text and text != last_text and not stop_event.is_set():
                last_text = text
                on_partial(text)

    def transcribe_array(self, audio: np.ndarray) -> tuple[str, str]:
        """Transcribe a 16kHz float32 mono NumPy array offline."""
        if audio.size == 0:
            return "", "No audio captured."
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if peak < 0.003 or rms < 0.0004:
            return "", "No clear microphone audio detected. Check the selected input and microphone level."
        try:
            with self._transcribe_lock:
                model = self._get_whisper_model()
                segments, info = model.transcribe(
                    audio,
                    beam_size=3,
                    vad_filter=True,
                    language=None,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                    log_prob_threshold=-1.0,
                    temperature=0.0,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            if not text:
                return "", "No speech detected."
            lang = getattr(info, "language", "auto")
            return text, f"Transcribed ({lang})"
        except Exception as err:
            return "", f"Transcription failed: {err}"


class WakeWordListener:
    """Streaming openWakeWord detection followed by local, bounded Whisper capture."""

    def __init__(
        self,
        recorder: PushToTalkRecorder,
        model_name: str,
        on_command: Callable[[str], None],
        on_status: Callable[[str], None],
        sample_rate: int = SAMPLE_RATE,
        threshold: float = DEFAULT_WAKE_THRESHOLD,
        custom_model_path: str | None = None,
        cache_dir: Path | None = None,
        on_volume: Callable[[float], None] | None = None,
    ) -> None:
        self.recorder = recorder
        self.model_name = model_name
        self.custom_model_path = custom_model_path
        self.wake_name = wake_model_label(model_name, custom_model_path)
        self.on_command = on_command
        self.on_status = on_status
        self.sample_rate = sample_rate
        self.threshold = min(0.99, max(0.05, float(threshold)))
        self.cache_dir = cache_dir
        self.on_volume = on_volume
        self.is_listening = False
        self._stop_event = threading.Event()
        self._stream = None
        self._input_sample_rate = sample_rate
        self._thread: threading.Thread | None = None
        self._audio_lock = threading.Lock()
        self._pending_audio = np.empty(0, dtype=np.float32)
        self._audio_frames: queue.Queue[np.ndarray] = queue.Queue(maxsize=40)

    def start(self) -> tuple[bool, str]:
        if self.is_listening:
            return True, f"Wake word '{self.wake_name}' is already active."
        self._stop_event.clear()
        self._pending_audio = np.empty(0, dtype=np.float32)
        self._flush_audio_queue()
        self.is_listening = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True, f"Starting local wake-word listener for '{self.wake_name}'..."

    def stop(self) -> None:
        self._stop_event.set()
        self.is_listening = False
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        self._thread = None
        self._close_stream()

    def _on_audio(self, indata, _frames, _time_info, _status) -> None:
        if self._stop_event.is_set():
            return
        samples = _resample_mono(
            indata[:, 0],
            self._input_sample_rate,
            self.sample_rate,
        )
        with self._audio_lock:
            self._pending_audio = np.concatenate((self._pending_audio, samples))
            while self._pending_audio.size >= WAKE_FRAME_SAMPLES:
                audio_frame = self._pending_audio[:WAKE_FRAME_SAMPLES]
                self._pending_audio = self._pending_audio[WAKE_FRAME_SAMPLES:]
                pcm_frame = np.clip(audio_frame * 32768.0, -32768, 32767).astype(np.int16)
                if self.on_volume is not None:
                    rms = float(np.sqrt(np.mean(np.square(audio_frame))))
                    self.on_volume(rms)
                try:
                    self._audio_frames.put_nowait(pcm_frame)
                except queue.Full:
                    try:
                        self._audio_frames.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self._audio_frames.put_nowait(pcm_frame)
                    except queue.Full:
                        pass

    def _open_stream(self) -> None:
        import sounddevice as sd

        if not list_input_devices():
            raise RuntimeError("No microphone input device detected.")
        device_info = (
            sd.query_devices(self.recorder.device_index, "input")
            if self.recorder.device_index is not None
            else sd.query_devices(kind="input")
        )
        self._input_sample_rate = int(device_info["default_samplerate"])
        self._stream = sd.InputStream(
            samplerate=self._input_sample_rate,
            channels=1,
            dtype="float32",
            device=self.recorder.device_index,
            callback=self._on_audio,
        )
        self._stream.start()

    def _transcribe_command(self, frames: list[np.ndarray]) -> str:
        audio = np.concatenate(frames).astype(np.float32) / 32768.0
        text, status = self.recorder.transcribe_array(audio)
        if not text:
            self.on_status(f"No command recognized ({status}); waiting for '{self.wake_name}'.")
            return ""
        return _remove_wake_name(text, self.wake_name)

    def _flush_audio_queue(self) -> None:
        while True:
            try:
                self._audio_frames.get_nowait()
            except queue.Empty:
                return

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _run(self) -> None:
        try:
            model, vad, prediction_key = load_openwakeword_models(
                self.model_name,
                self.custom_model_path,
                self.cache_dir,
                self.on_status,
            )
            if self._stop_event.is_set():
                return
            self._open_stream()
            self.on_status(f"Waiting for wake word: {self.wake_name}")
            rolling_frames: deque[np.ndarray] = deque(
                maxlen=round(1.5 * self.sample_rate / WAKE_FRAME_SAMPLES)
            )
            command_frames: list[np.ndarray] = []
            command_active = False
            speech_started = False
            silence_samples = 0
            no_speech_deadline = 0.0
            max_command_samples = int(self.sample_rate * WAKE_MAX_COMMAND_SECONDS)

            while not self._stop_event.is_set():
                try:
                    frame = self._audio_frames.get(timeout=0.1)
                except queue.Empty:
                    continue

                now = time.monotonic()
                vad_score = float(vad.predict(frame, frame_size=320))
                if command_active:
                    command_frames.append(frame)
                    command_samples = len(command_frames) * WAKE_FRAME_SAMPLES
                    if vad_score >= WAKE_VAD_THRESHOLD:
                        speech_started = True
                        silence_samples = 0
                    elif speech_started:
                        silence_samples += WAKE_FRAME_SAMPLES

                    if not speech_started and now >= no_speech_deadline:
                        command_frames.clear()
                        command_active = False
                        rolling_frames.clear()
                        model.reset()
                        vad.reset_states()
                        self.on_status(f"No speech heard; waiting for wake word: {self.wake_name}")
                    elif speech_started and (
                        silence_samples >= int(self.sample_rate * WAKE_SILENCE_SECONDS)
                        or command_samples >= max_command_samples
                    ):
                        self.on_status("Processing voice command locally...")
                        command = self._transcribe_command(command_frames)
                        if command:
                            self.on_command(command)
                            return
                        command_frames.clear()
                        command_active = False
                        speech_started = False
                        silence_samples = 0
                        rolling_frames.clear()
                        model.reset()
                        vad.reset_states()
                        self.on_status(f"Waiting for wake word: {self.wake_name}")
                    continue

                rolling_frames.append(frame)
                prediction = model.predict(frame)
                if float(prediction.get(prediction_key, 0.0)) < self.threshold:
                    continue
                command_active = True
                command_frames = list(rolling_frames)
                speech_started = False
                silence_samples = 0
                no_speech_deadline = now + WAKE_NO_SPEECH_TIMEOUT
                self.on_status(f"Listening... Say your command after '{self.wake_name}'.")
        except Exception as err:
            if not self._stop_event.is_set():
                self.on_status(f"Wake listener error: {err}")
        finally:
            self.is_listening = False
            self._close_stream()


def _text_after_wake_name(text: str, nickname: str) -> str | None:
    if not text.strip() or not nickname.strip():
        return None
    match = re.search(
        rf"(?<![\w]){re.escape(nickname.strip())}(?![\w])",
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    return text[match.end():].strip(" \t,.:;!?-")


def _remove_wake_name(text: str, nickname: str) -> str:
    match = re.search(
        rf"(?<![\w]){re.escape(nickname.strip())}(?![\w])",
        text,
        flags=re.IGNORECASE,
    )
    if match is None:
        return text.strip()
    return (text[:match.start()] + " " + text[match.end():]).strip(" \t,.:;!?-")


def test_input_device(device_index: int, duration: float = 2.0) -> tuple[float, float, int]:
    """Capture a short microphone sample in memory and return (RMS, peak, sample rate)."""
    import sounddevice as sd

    device = sd.query_devices(device_index)
    if device.get("max_input_channels", 0) <= 0:
        raise ValueError("The selected device has no microphone input.")
    sample_rate = int(device["default_samplerate"])
    frames: list[np.ndarray] = []

    def _callback(indata, _frame_count, _time_info, _status):
        frames.append(indata[:, 0].copy())

    stream = sd.InputStream(
        device=device_index,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=_callback,
    )
    started = False
    try:
        stream.start()
        started = True
        time.sleep(max(0.5, duration))
    finally:
        if started:
            stream.stop()
        stream.close()

    if not frames:
        return 0.0, 0.0, sample_rate
    audio = np.concatenate(frames)
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    return rms, peak, sample_rate


class SpeechSpeaker:
    """Offline text-to-speech via Windows SAPI5 (pyttsx3) with instant stop support."""

    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._active_engine = None

    def stop(self) -> None:
        """Interrupt speech output immediately."""
        self._stop_event.set()
        with self._lock:
            eng = self._active_engine
        if eng is not None:
            try:
                eng.stop()
            except Exception:
                pass

    def speak_async(self, text: str, on_done: Callable[[], None] | None = None) -> None:
        """Speak text in a background thread so UI stays responsive."""
        clean = re.sub(r"\[intent:.*?\]", "", text).strip()
        if not clean:
            if on_done:
                on_done()
            return

        self.stop()
        self._stop_event = threading.Event()
        stop_ev = self._stop_event

        def _worker() -> None:
            com_initialized = False
            try:
                import pythoncom

                pythoncom.CoInitialize()
                com_initialized = True
            except Exception:
                pass

            try:
                import pyttsx3

                engine = pyttsx3.init()
                engine.setProperty("rate", 180)
                with self._lock:
                    self._active_engine = engine

                # Split sentences so Stop takes effect quickly between phrases
                sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", clean) if s.strip()]
                for sentence in sentences:
                    if stop_ev.is_set():
                        break
                    engine.say(sentence)
                    engine.runAndWait()
            except Exception:
                pass
            finally:
                with self._lock:
                    self._active_engine = None
                if com_initialized:
                    try:
                        import pythoncom

                        pythoncom.CoUninitialize()
                    except Exception:
                        pass
                if on_done:
                    on_done()

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
