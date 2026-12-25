# Jiya - Personal AI Assistant

Windows desktop assistant with local Ollama chat and vision, screen guidance,
voice input/output, desktop actions, and optional online, Gmail, WhatsApp export,
and reviewed web integrations.

## Install

Use Python 3.10 or newer. From the project folder in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install and start [Ollama](https://ollama.com/), then download the local models:

```powershell
ollama pull qwen2.5:3b
ollama pull moondream
```

Start the app:

```powershell
.\.venv\Scripts\python.exe desktop_app.py
```

## Voice setup (Windows)

Voice uses openWakeWord 0.6.0 with its ONNX backend for local keyword
detection, Silero VAD for speech activity, and the multilingual Whisper `small`
model with CPU INT8 for command transcription. The wake, feature, VAD, and
Whisper models must be downloaded once; after they are cached, voice processing
works offline.

From PowerShell in the project folder, install dependencies and cache the
default **Hey Jarvis** wake model:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe wake_word_test.py --download --model hey_jarvis
.\.venv\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"
```

Before connecting wake activation to the assistant, test the model directly
against your microphone:

```powershell
.\.venv\Scripts\python.exe -c "import sounddevice as sd; print(sd.query_devices())"
.\.venv\Scripts\python.exe wake_word_test.py --listen --model hey_jarvis --threshold 0.50 --device 1
```

Replace `1` with the input-device index shown by the first command, or omit
`--device` to use the Windows default. Say **Hey Jarvis** and watch the wake
score cross the threshold. Press Ctrl+C to stop. This test does not save audio.

For push-to-talk, click **Talk** once, speak your complete request, then click
**Stop Talk** to transcribe it. Use **Mic setup** to choose an input device and
run a two-second in-memory level check; the recorded test sample is not saved.
If the level is near zero, check the selected device, its hardware mute switch,
and the Windows input level.

## Hands-free voice mode

The assistant is named **Jiya**. Hands-free wake listening starts **off** until
a matching **Hey Jiya** model is selected; changing the display name does not
change what the bundled detector recognizes. Typed input and **Talk** remain
available. Use **Voice: On/Off** to control a selected wake listener and
**Mute** to disable microphone capture; **Mic setup** selects the input device
and adjusts the wake-confidence threshold. The status indicator reports
waiting, listening, processing, speaking, and muted states. The listener keeps
a short rolling buffer in memory, captures up to 12 seconds of command audio,
and stops after about one second of silence. Wake detection pauses during
assistant speech and resumes afterward.

The non-activating **Jiya** voice panel appears on wake without taking focus
from the app you are using. Use **Test wake animation** to preview the simulated
listening/thinking/speaking/dismissal sequence without a microphone. In
**Wake word**, enable fade-only motion; Windows reduced-motion preferences also
disable the slide animation automatically. The panel follows the active window's
monitor work area, with the primary monitor as a fallback.

The **Wake word** menu also offers the bundled **Alexa** and **Hey Mycroft**
models. These pre-trained openWakeWord models recognize English wake phrases.
The multilingual Whisper `small` model auto-detects English and Hindi for
commands, including Hinglish such as **“kal ka reminder dikhao.”**

Changing the wake phrase is not just a nickname change: the detector needs a
matching model. The bundled models do not recognize **Hey Jiya**, but you do
not need to record your voice to make one. openWakeWord can train a model from
generated speech.

To create and use a **Hey Jiya** model:

1. Open the official [quick custom-model training notebook in Google Colab](https://colab.research.google.com/drive/1q1oe2zOyZp7UsB3jJiQ1IFn8z5YfjwEb?usp=sharing).
   Training needs an internet connection and a Google account. It generates
   synthetic speech from the wake phrase; it does not need your microphone
   recordings. Do not upload recordings, API keys, or other personal data.
2. In **Step 1**, replace the sample `target_word` text with `hey_jiya` and
   run that step. Listen to the generated pronunciation; adjust the spelling
   if needed.
3. From the **Runtime** menu, select **Run all** and leave the notebook open.
   When training finishes (the notebook estimates roughly 30–60 minutes), it
   downloads the generated `.onnx` model to your computer. The notebook's
   training data has mixed licenses; treat the resulting model as for
   non-commercial personal use.
4. In Jiya, open **Wake word → Custom ONNX model → Browse** and select the
   downloaded model. Leave it at that location so Jiya can find it next time.
5. Turn **Voice** on. To test the model before connecting it to Jiya, run
   `.\.venv\Scripts\python.exe wake_word_test.py --model "C:\path\to\hey_jiya.onnx" --download --listen`
   from PowerShell in the project folder, replacing the path with where you
   saved the model. Say **Hey Jiya** and press Ctrl+C to stop the test.

After you download the model, wake detection and command transcription run
locally. All microphone audio stays on your PC by default; when Online AI is
enabled, only the recognized text request (not the audio) may be sent to the
provider.

## Optional online chat and quota fallback

Online chat is off by default. Configure both provider keys in your Windows
user environment, then restart the terminal/assistant:

In Windows, search for **Edit environment variables for your account** and add
these two user variables with your provider keys as their values:
`OPENAI_API_KEY` and `GEMINI_API_KEY`. Restart the assistant after setting them;
do not commit keys, put them in project files, or send them in chat.
Enable **Online AI** in the app and confirm the disclosure. Chat messages and
relevant saved preferences may be sent to the selected provider. If it returns
a quota/rate-limit error before streaming a reply, the app tries the other
provider when its key is configured. Other errors do not trigger failover, and
partial replies are never mixed across providers.

## Optional Gmail

Enable the Gmail API in a Google Cloud project and create an OAuth client of
type **Desktop app**. Choose its downloaded client JSON when prompted. Gmail
search requests read-only access. Saving a draft separately requests
`gmail.compose`; Google describes that scope as also permitting email sending.
This app only calls Gmail's draft-create API and has no send action. Review the
message and confirm before the app saves a draft.

The Gmail refresh token is stored under `%LOCALAPPDATA%\PersonalAssistant`.
Remove the app's access from Google Account security settings to revoke it.

## WhatsApp export

In WhatsApp, export a chat as a **text-only** `.txt` file, then choose
**WhatsApp Export** in the assistant. It summarizes the conversation locally
with Ollama; you can instead ask it to draft a reply to the latest message.
Exports are limited to 10 MB. The assistant does not connect to WhatsApp and
never sends the drafted reply.

## Web summaries and downloads

Choose **Web / Download**, enter an HTTPS URL, then select summarize, download,
or cancel. Page summaries accept HTML or plain text up to 2 MB; scripts do not
run, and page text is summarized locally rather than sent to Online AI.
Downloads are limited to 50 MB and require reviewing both the URL and save
destination. The assistant will not open or execute downloaded files. Existing
files are only replaced after a separate confirmation.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```
