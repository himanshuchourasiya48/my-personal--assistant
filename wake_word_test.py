import argparse
import queue
import sys
import threading
from pathlib import Path

import numpy as np

import voice_io


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download/cache and locally test openWakeWord models."
    )
    parser.add_argument(
        "--model",
        default=voice_io.DEFAULT_WAKE_MODEL,
        help="Bundled model name or path to a custom ONNX model.",
    )
    parser.add_argument("--threshold", type=float, default=voice_io.DEFAULT_WAKE_THRESHOLD)
    parser.add_argument("--device", type=int, help="Optional sounddevice input index.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download/cache the wake, feature, and VAD models, then smoke-test them.",
    )
    parser.add_argument(
        "--listen",
        action="store_true",
        help="Listen locally and print a detection without starting the assistant.",
    )
    args = parser.parse_args()
    if not args.download and not args.listen:
        parser.error("Choose --download, --listen, or both.")
    if not 0.05 <= args.threshold <= 0.99:
        parser.error("--threshold must be between 0.05 and 0.99.")
    if Path(args.model).is_file():
        args.custom_model_path = str(Path(args.model).resolve())
        args.model_name = "custom"
    else:
        args.custom_model_path = None
        args.model_name = args.model
        if args.model_name not in voice_io.BUILTIN_WAKE_MODELS:
            parser.error("Unknown bundled wake model; pass a valid bundled name or an ONNX file path.")
    return args


def _listen(args: argparse.Namespace, model, vad, prediction_key: str) -> None:
    import sounddevice as sd

    device_info = (
        sd.query_devices(args.device, "input")
        if args.device is not None
        else sd.query_devices(kind="input")
    )
    sample_rate = int(device_info["default_samplerate"])
    audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=40)
    pending = np.empty(0, dtype=np.float32)
    audio_lock = threading.Lock()

    def _callback(indata, _frames, _time_info, _status) -> None:
        nonlocal pending
        samples = voice_io._resample_mono(indata[:, 0], sample_rate, voice_io.SAMPLE_RATE)
        with audio_lock:
            pending = np.concatenate((pending, samples))
            while pending.size >= voice_io.WAKE_FRAME_SAMPLES:
                frame = pending[:voice_io.WAKE_FRAME_SAMPLES]
                pending = pending[voice_io.WAKE_FRAME_SAMPLES:]
                pcm = np.clip(frame * 32768.0, -32768, 32767).astype(np.int16)
                try:
                    audio_queue.put_nowait(pcm)
                except queue.Full:
                    try:
                        audio_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        audio_queue.put_nowait(pcm)
                    except queue.Full:
                        pass

    model.reset()
    vad.reset_states()
    armed = True
    print(
        f"Listening for {voice_io.wake_model_label(args.model_name, args.custom_model_path)} "
        f"at threshold {args.threshold:.2f}. Press Ctrl+C to stop; no audio is saved."
    )
    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=args.device,
        callback=_callback,
    ):
        while True:
            frame = audio_queue.get()
            predictions = model.predict(frame)
            score = float(predictions.get(prediction_key, 0.0))
            vad_score = float(vad.predict(frame, frame_size=320))
            print(
                f"\rWake score: {score:.2f} | speech: {vad_score:.2f}     ",
                end="",
                flush=True,
            )
            if armed and score >= args.threshold and vad_score >= voice_io.WAKE_VAD_THRESHOLD:
                print(
                    f"\nDetected {voice_io.wake_model_label(args.model_name, args.custom_model_path)}."
                )
                armed = False
            elif not armed and score < args.threshold * 0.5:
                armed = True


def main() -> int:
    args = _parse_args()
    try:
        model, vad, prediction_key = voice_io.load_openwakeword_models(
            args.model_name,
            args.custom_model_path,
            on_status=print,
        )
        if args.download:
            model.reset()
            vad.reset_states()
            smoke_prediction = model.predict(
                np.zeros(voice_io.WAKE_FRAME_SAMPLES, dtype=np.int16)
            )
            vad_score = vad.predict(
                np.zeros(voice_io.WAKE_FRAME_SAMPLES, dtype=np.int16),
                frame_size=320,
            )
            if prediction_key not in smoke_prediction or not np.isfinite(vad_score):
                raise RuntimeError("The downloaded model did not pass the ONNX/VAD smoke test.")
            print(
                f"Cached and loaded {voice_io.wake_model_label(args.model_name, args.custom_model_path)} "
                f"with openWakeWord 0.6.0 / ONNX. Cache: {voice_io.wake_model_cache_dir()}"
            )
        if args.listen:
            _listen(args, model, vad, prediction_key)
    except KeyboardInterrupt:
        print("\nStopped. No microphone audio was saved.")
    except Exception as err:
        print(f"Wake-word test failed: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
