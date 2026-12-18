# hermes-voice

Speakerphone voice gateway for [Hermes Agent](https://github.com/NousResearch/hermes-agent):
an Anker PowerConf (or any USB/Bluetooth conference mic) becomes a standard Hermes
**platform** (like Bale/Soroush) — mic live, the hardware mute button ends the utterance,
local Shenava ASR + speaker identification, the Hermes gateway session answers, and
Chatterbox Persian TTS speaks the reply back through the same speaker.

```
mic (USB PowerConf, or Bluetooth HFP)
  -> energy VAD; utterance ends only on the hardware mute (digital silence)
  -> Hush denoiser (offline, on the whole utterance)
  -> Shenava-Koochik ASR (offline, non-streaming)
  -> CAM++ embedding + gallery/speakers.json -> speaker label ("<name>: <text>")
  -> Hermes Gateway platform "voice" (sessions, tools, memory, cron — like Bale)
  -> Chatterbox FA TTS -> paplay (stops instantly if the mic is unmuted)
```

The audio loop runs as a child process over JSON lines (`hermes_voice.bridge`) spawned
by the gateway's `voice` platform plugin (`gateway_plugin/`):

- child stdout `{"type":"utterance","text":"<name>: ..."}` becomes a gateway user message;
- child stdin `{"type":"reply","text":"..."}` is spoken by TTS (`{"type":"stop"}` shuts down).

## Requirements

- Python 3.10+ with `numpy`, `sherpa-onnx`, `soundfile` (see `requirements.txt`);
  `pytest` for the tests.
- Models/binaries (not in the repo):
  - Shenava-Koochik non-streaming CTC model dir (`model.int8.onnx` + `tokens.txt`);
  - Hush denoiser binary (`hush_cpp/build/hush_enhance_onnx`);
  - CAM++ speaker model (sherpa-onnx, `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`);
  - TTS: default is **Matcha-TTS 22 kHz (Zahra) + full Vocos** (`tools/matcha_tts_fa.py`, needs the
    `hermes-persian-tts` skill models + `MatchaTTSInfer` binary; env `MATCHA_TTS_BIN`,
    `MATCHA_MODELS`, `ESPEAK_DATA`, optional `MATCHA_SPEED` = 1.3). Chatterbox FA can be used
    instead by setting `tts.command` to its executable and `tts.voice` to a reference wav;
  - `parecord`/`pactl` (pulseaudio-utils) and/or `arecord` (alsa-utils), `paplay`.
- MCP server `speaker-gallery` for the agent (`tools/mcp_speaker.py`, needs the `mcp`
  package; run it with an interpreter that has it, e.g. a dedicated venv).

## Install

```bash
git clone https://github.com/mah92/hermes-voice-gateway.git ~/AI/hermes-voice
cd ~/AI/hermes-voice
cp config.example.json config.json       # then edit paths / MAC / profile
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # or your own interpreter
```

`config.json` essentials (see `config.example.json`):
- `asr.offline_dir`: Shenava-Koochik non-streaming model directory;
- `denoise.binary`: Hush binary path (or `HUSH_BIN` env);
- `tts.command`: `/path/to/python /path/to/hermes-voice/tools/matcha_tts_fa.py` (Matcha 22 kHz + full
  Vocos daemon, auto-started) or a Chatterbox executable; `tts.voice` only for Chatterbox;
  `tts.chunk_chars`: 350; `tts.sink`: e.g. `bluez_output.<MAC>.1` (empty = default sink);
- `audio.sources`: `["pulse:bluez_input.<MAC>.0", "alsa:plughw:2,0"]` — find the PipeWire
  name with `pactl list short sources` while the speakerphone is connected in HFP mode.
  PipeWire names the HFP source `bluez_input.<MAC>.0` (not `bluez_source.*`); before
  opening it the engine switches the bluez card to `headset-head-unit`;
- `hermes.profile`: the Hermes profile that hosts the voice platform (default `default`).

Register the platform plugin in that profile:

```bash
gateway_plugin/install.sh <profile>        # copies plugin.yaml + adapter.py to
                                           # ~/.hermes/profiles/<profile>/plugins/platforms/voice/
```
Then in `~/.hermes/profiles/<profile>/config.yaml`:

```yaml
plugins:
  enabled:
    - platforms/voice
platforms:
  voice:
    enabled: true
    home_channel: {platform: voice, chat_id: speakerphone, name: Speakerphone}
mcp_servers:
  speaker-gallery:
    command: /path/to/mcp-venv/bin/python
    args: [/path/to/hermes-voice/tools/mcp_speaker.py]
    enabled: true
```

Optional env: `HERMES_VOICE_HOME` (project dir, default `~/AI/hermes-voice`),
`HERMES_VOICE_PYTHON` (interpreter with deps), `VOICE_HOME_CHANNEL`.
Do **not** run a separate `hermes-voice.service`: the gateway spawns the bridge itself.
Restart the profile gateway and check that the child is alive:
`ps -ef | grep hermes_voice.bridge`.

Gateway-side requirement (patched hermes-agent): `BasePlatformAdapter.delivers_platform_notices`
(default True) lets an adapter opt out of setup notices; the voice adapter sets it `False`
so notices like "no home channel" are never spoken over the answer. The adapter also sends
unique native message IDs (`voice-<ns>-<seq>`), required by the gateway's message dedup.

### Headless box (no desktop login)

Without an active graphical session the seat ACL keeps `/dev/snd` for the greeter and
WirePlumber disables Bluetooth audio. On a dedicated box:

```bash
SUDO_ASKPASS="$__hermes_sudo_dir/a" sudo "${__hermes_sudo_o[@]}" usermod -aG audio <user>                  # /dev/snd without a seat session
SUDO_ASKPASS="$__hermes_sudo_dir/a" sudo "${__hermes_sudo_o[@]}" rfkill unblock bluetooth
SUDO_ASKPASS="$__hermes_sudo_dir/a" sudo "${__hermes_sudo_o[@]}" sed -i 's/^#\?AutoEnable *=.*/AutoEnable=true/' /etc/bluetooth/main.conf
```
- `<user>`'s `~/.config/wireplumber/bluetooth.lua.d/55-no-logind.lua` (number < 90):
  `bluez_monitor.properties["with-logind"] = false`.
- gdm's `/var/lib/gdm3/.config/wireplumber/bluetooth.lua.d/55-disable-bluetooth.lua`:
  `bluez_monitor.enabled = false` (the greeter must not own the BlueZ audio profiles).
- a oneshot system unit running `bluetoothctl connect <MAC>` in a retry loop connects the
  speakerphone at boot. `rfkill` unblocked state is persisted by systemd-rfkill.

### Agent profile rule (thinking off)

The voice profile typically runs `deepseek-flash` with `agent.reasoning_effort: none`.
Because a no-thinking model plans poorly, add the standing rule to the profile's `SOUL.md`:
delegate execution to subagents (`delegate_task`) and only summarise the result.
Note this in the profile memory too (see the `hermes-voice-gateway` skill for the exact text).

## Speaker gallery

- `gallery/speakers.json` (mode 0600, outside git; embeddings only, no audio).
- Matched utterance -> `<name>: <text>`. Unknown voice -> embedding saved in
  `gallery/pending.json` (0600) and the message
  `کاربر ناشناس، اسم کاربر را بپرس و با ابزار mcp__speaker_gallery__speaker_enroll این‌جوری ثبت کن (name="اسم")؛ متن کاربر: ...`
  is sent; the agent asks the name and calls `mcp__speaker_gallery__speaker_enroll`.
  Other tools: `speaker_list`, `speaker_rename(old, new)` (fix a wrong name; moves/merges samples), `speaker_remove`. `HERMES_VOICE_HOME` points the server at
  your project dir.

## CLI (debug / tests)

```bash
./run.sh run                 # live loop on the speakerphone (standalone; no gateway)
./run.sh run --wav file.wav  # replay a wav instead of the mic
./run.sh calibrate | devices | test-asr x.wav | test-tts "متن"
./run.sh who x.wav | gallery-add <name> x.wav | gallery-list | gallery-remove <name>
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q
```

## Structure

```
hermes_voice/
  engine.py      live loop: capture, VAD, speaker, label, gateway/TTS hooks
  bridge.py      JSON-lines bridge used by the gateway platform plugin
  audio.py       ALSA/Pulse sources, energy gate, segmenter, RecordingGuard, FileSource
  asr.py         Shenava offline (non-streaming) ASR
  denoise.py     Hush denoiser (mandatory)
  tts.py         Chatterbox FA + paplay, interruptible
  speaker.py     CAM++ embedding
  gallery.py     speaker gallery (embeddings + centroid)
  agent.py       optional CLI client (standalone mode only)
  config.py      config loading/paths
  cli.py         subcommands
gateway_plugin/  Hermes platform plugin: plugin.yaml, adapter.py, install.sh
tools/mcp_speaker.py   MCP speaker-gallery server
tests/           unit tests (no mic/models/Hermes needed)
```

## Architecture decisions

1. Audio models are local: Shenava-Koochik ASR (offline, non-streaming — no live partials)
   and Chatterbox FA TTS. Hush denoise runs offline on the whole utterance after the mute.
   Measured on a CPU box: 60 s of audio = ~1.4 s denoise + ~1.7 s ASR (~3.1 s total).
2. The microphone is live; the utterance ends only on the hardware mute (digital silence,
   peak 0 for `mute_confirm_ms` = 350 ms). Silence in the room does not end it.
3. Utterances go into the Hermes gateway as a platform message (`voice`), so sessions,
   tools, memory, cron and reply routing behave exactly like Bale/Soroush.
4. Speaker id: CAM++ embedding + JSON gallery; known -> `<name>: <text>`, unknown -> the
   tool-instructed sentence above; enrolment happens only through the agent's MCP tool.
5. Recordings are temporary: raw utterance lives only in RAM; raw and denoised buffers are
   zeroed right after transcription + embedding (before the agent call), including on
   errors; the denoiser works on tmpfs and cleans up; the gallery stores only embeddings.
6. Recording cap: if the mic stays unmuted for more than `max_recording_s` (60 s),
   RecordingGuard drops the buffer, sends nothing, and re-arms only after the hardware
   mute; `max_utterance_s` is 120 so the guard always fires first.
7. Speaker change mid-conversation: three guards (short utterances don't vote, centroid
   comparison, two strikes) open a new session slot.
8. Unmuting the mic during TTS playback stops the playback immediately (no readback loop);
   the next utterance is captured only after the turn ends.
9. Tests run without microphone/models/Hermes.

## License

MIT — see `LICENSE`.
