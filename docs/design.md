# Design

## Overview

PolyScribe is a Cargo workspace CLI that orchestrates:

- `polyscribe-cli` (`crates/polyscribe-cli`): the `polyscribe` binary. `cli.rs` defines the Clap interface and `main.rs` dispatches commands. `transcribe.rs` handles local file transcription and JSON transcript merging; `record.rs` handles live capture; `cleanup.rs` builds the run's text cleanup and applies it to each engine's output; `key.rs` manages cloud API keys in the system keyring; `youtube.rs`, `youtube_voxtral.rs`, `youtube_transcript.rs`, `youtube_process.rs`, and `youtube_cache.rs` implement audio-only YouTube acquisition, validation, process supervision, and caching. `output.rs` handles CLI output modes.
- `polyscribe-core` (`crates/polyscribe-core`): the engine:
  - `backend.rs`: backend selection, the `TranscribeBackend` implementations (CPU/CUDA/HIP via whisper-rs) and the reconciliation of the windows,
  - `capture.rs`: the live capture from PipeWire (`PipeWireCapture`),
  - `cleanup.rs`: opt-in text cleanup rules (regex, scoped to models by a glob on the model id),
  - `chunked.rs`: the incremental decoding of a media file into windows of audio,
  - `cloud/`: the cloud transcription engine (`mod.rs`: windowed uploads, retries, response mapping and the splitting of long segments), one preset per service (`provider.rs`: Mistral and OpenRouter), and API keys in the system keyring (`keyring.rs`),
  - `fallback.rs`: `FallbackBackend`, the sticky cloud-to-local fallback of `--engine auto`,
  - `gpu.rs`: GPU device detection through ggml's backend registry,
  - `models.rs`: model discovery, manifest caching, downloads, and the interactive downloader,
  - `model_manager.rs`: `ModelManager` (manifest, cache, ranged concurrent downloads, SHA-256 verification, gc/rm/verify),
  - `output.rs`: transcript types helpers, sorting/id reassignment, and JSON/TOML/SRT serialization,
  - `stream.rs`: the `AudioSource` contract, the cancellation token, and the assembly of the windows of a stream,
  - `youtube.rs`: YouTube URL validation, video metadata, transcript cues, and their rendering,
  - `lib.rs`: runtime flags, logging macros, the whisper.cpp logging hooks, model discovery, SRT rendering, and ffmpeg audio decoding,
  - `ui.rs` / `ui/progress.rs`: cliclack-based interactive UI (prompts, spinners, progress bars),
  - `config.rs` / `error.rs`: `ConfigService` (environment overrides and loading `config.toml`) and the core error type.
- `polyscribe-host` / `polyscribe-protocol` (`crates/`): plugin discovery/process management and the PSP/1 protocol types.
- `plugins/polyscribe-plugin-example`: reference plugin.

The executable entry point is `crates/polyscribe-cli/src/main.rs`; the command and option definitions are in `cli.rs`. YouTube network access and its subprocesses live at the CLI boundary. Core owns transcription (local and cloud), model discovery and downloads, stream handling, text cleanup, and serialization helpers.

## Data flow (transcribe)

1) CLI collects inputs (media or JSON), options (merge, speaker names, language, backend), and output path.
2) For media, audio is streamed from ffmpeg and decoded to 16 kHz mono PCM f32 in memory.
3) A Whisper model is located from `WHISPER_MODEL`, the configured/default transcription models directory, or the model-download cache fallback. If selecting from a directory, the largest `*.bin` is chosen.
4) The selected backend transcribes via whisper-rs, producing segments.
5) Unless the run is raw, the text of each segment is cleaned with the configured cleanup rules, keyed by the model that produced it (see [Text cleanup](usage.md#text-cleanup)); segments left empty are dropped. JSON inputs are merged without cleanup.
6) Segments are sorted, reindexed, and written to JSON + TOML + SRT (or JSON to stdout).

## Data flow (youtube)

1) `youtube.rs` validates the HTTPS URL and optional language, rejects `--captions-only`, prepares cookie credentials, snapshots the Voxtral configuration, and checks the cache unless `--refresh` bypasses it. A usable cache hit is rendered without starting `yt-dlp`. Unix cookie-file identities separate authenticated requests from anonymous requests and other file versions.
2) On a miss, `yt-dlp` runs once for bounded JSON metadata and once to download `bestaudio/best`. Its config is ignored, subtitle-writing options are disabled, and downloader retries are set to zero. The returned video ID must match the requested ID.
3) The downloaded audio is passed to the configured local Voxtral executable if present. Voxtral is an external protocol-v1 wrapper, not a backend compiled into PolyScribe. An unavailable, failed, timed-out, oversized, or invalid Voxtral result enters the single local Whisper fallback with the same audio.
4) `youtube_transcript.rs` applies the same cue validation to both engines. Whisper's cues are sorted before validation; line endings are normalized, timestamps and text are bounded, and control characters are rejected. Cache validation repeats these checks before data is read or written.
5) A successful cue set and source identity are cached independently of TXT/SRT/JSON rendering, and raw: the text cleanup rules (see [Text cleanup](usage.md#text-cleanup)) apply when a transcript is rendered, so the cache key does not depend on them. JSON output includes the source URL, video ID, available metadata, requested/reported language, engine, model, and cues. Captions are never fetched or represented as an alternate source.

Cookie selection precedes cache lookup: `--cookies FILE` overrides the default `<ConfigService project config directory>/youtube/cookies.txt`; `--no-cookies` skips discovery and conflicts with the explicit option. On Unix, default discovery walks the absolute path using descriptor-relative opens with `O_NOFOLLOW`. Only `ENOENT` means absence. Before reading credentials it validates held directory descriptors and the final regular file: the `youtube` directory and cookie file must be user-owned with no group/other access; the app directory must be user-owned without group/other write permission; ancestors must belong to root or the user and disallow group/other writes except root-owned sticky directories. Default-path symlinks and unsafe existing files fail closed. Explicit paths retain their earlier regular-file/size checks and may follow symlinks. Non-Unix builds retain explicit cookie selection without automatic discovery.

Before cache lookup, the selected descriptor is read with a 4 MiB bound and its metadata is checked before and after the read. The immutable bytes and descriptor-derived identity are kept together; a file that changes during preparation is rejected. On Unix, the request key includes an optional cookie-file identity (device, inode, size, modification/change timestamps). This stores neither cookie contents nor their path or content digest. Anonymous keys omit the new field, preserving their existing schema-v3 serialization and hashes. Non-Unix authenticated requests still bypass caching because their file identity lacks the required precision.

On a cache miss, the captured cookie bytes are copied to a new mode-0600 file in the mode-0700 scratch directory on Unix. Both downloader phases use the same copy so yt-dlp may update its cookie jar without changing the original. Later changes to the original cannot alter the prepared bytes or associate them with a different cache identity. Authenticated transcripts persist in the protected local cache, and cache hits do not recheck remote authorization. Cookie contents and raw downloader stderr are never included in diagnostics. Browser-cookie discovery and arbitrary yt-dlp configuration remain disabled.

The cache is schema v4 under `$XDG_CACHE_HOME/polyscribe/youtube/v4/` (or `~/.cache/polyscribe/youtube/v4/`). Its request key includes schema, normalization and audio-policy versions, video ID, requested language, and the configured Voxtral path and resolved file/symlink identity. A successful Whisper result additionally records the selected model's file identity; a changed model stat makes that entry stale. Cache records also carry the video metadata (`title`, `uploader`, `channel`, `channel_url`, `upload_date`, `duration_seconds`) and the original transcription time (`acquired_at`, reported as `transcribed_at`); the schema bump to v4 keeps older entries without those fields from being served with empty values, because v3 records stay in their own directory and carry schema version 3, which the lookup rejects. Old caption-era and v3 cache data cannot satisfy the audio request key. Cache directories must be private and user-owned; relative opens refuse symlinks, and record/index updates are fsynced and atomically renamed. Cache problems are treated as misses, not as a reason to skip transcription.

### YouTube subprocess limits and cleanup

The downloader's metadata request has a 120-second deadline, 50 MiB stdout limit, and 32 KiB retained stderr tail. Audio download has a 15-minute deadline, a 250 MiB file limit, a 1 MiB stdout limit, and a 32 KiB retained stderr tail. Voxtral has a 60-minute deadline, an 8 MiB stdout limit, and a 32 KiB retained stderr tail. The ffmpeg decoder used for YouTube fallback has a 60-minute deadline. The decoder deadline cannot interrupt an in-process Whisper inference call.

The process supervisor uses argument arrays rather than a shell, closes child stdin, bounds captured output, and reaps the direct child. On Unix its pipe readers use nonblocking reads and stop after cancellation, timeout, or output overflow. After the direct child exits, they get 200 ms to drain output; an open stderr pipe does not replace the child's exit status, but stdout that did not reach EOF is reported as incomplete. A descendant that keeps a pipe open past the drain grace may remain alive, whether or not it escaped the process group. While the direct child is running, the supervisor terminates its process group on cancellation, timeout, or output overflow; Linux also sets a catchable parent-death signal on the direct child. This does not guarantee cleanup of descendants that leave the process group or survive an abrupt parent termination.

The YouTube command does not install `SIGINT` or `SIGTERM` handlers. Default signal termination can bypass Rust cleanup, so a `TempDir` removes downloaded audio on normal completion and handled errors, but abrupt termination may leave temporary files. The Linux parent-death signal covers only the direct child; descendants that leave its process group may survive.

## Trust boundaries

- The YouTube URL is treated as untrusted input. PolyScribe validates the host and identifier before passing a canonical HTTPS URL as a single `yt-dlp` argument; it does not interpolate it into a shell command.
- Video metadata and downloaded audio come from remote services. Metadata output is size-bounded, parsed as JSON, and checked against the requested video ID. Audio is passed to ffmpeg and the selected transcription engine; the cloud engines upload it (see the API key entry below).
- `yt-dlp` and the Voxtral wrapper are local executables selected through `PATH` or configuration. They run with the caller's privileges and are not sandboxed. `yt-dlp` receives a restricted environment with private temporary/cache/config paths; Voxtral receives an allowlisted environment and the local audio path. Arbitrary Voxtral stderr is not forwarded to the user.
- The transcript cache is local state with an explicit owner/permission and symlink policy. Records are size-limited, validated, and atomically replaced. The cache is not a trust boundary for transcript correctness; loaded cue data is validated again.
- Cloud API keys come from the provider's environment variable, the system keyring (Secret Service, Keychain, or Credential Manager through `keyring-core`), or the provider's token file, in that order. They are never logged, written to files, or part of cache keys; API error bodies are scrubbed of them, and keyring errors are mapped to PolyScribe's own messages because some variants carry the raw secret bytes. `polyscribe key` reads a key from a hidden prompt or stdin, never from argv. Audio leaves the machine only with `--engine voxtral-cloud`, `--engine cloud`, or an `auto` run that found the Mistral token file. With `--provider openrouter` the audio goes to OpenRouter and from there to the provider of the chosen model; the upload warning names both.
- Plugins are also caller-selected local executables. The host forwards their protocol output and stderr, but does not sandbox them or constrain their network access.

### Long recordings

The audio of a media file is decoded incrementally by ffmpeg and handed to
the transcriber in windows of 30 seconds, the amount of audio whisper's
encoder takes at once. Only the window is in memory, so the memory a
transcription needs does not grow with the length of the recording. The
window boundaries, the reconciliation of the segments and the measurements
are described in `docs/benchmarks/chunked-transcription.md`.

### Missing speech at a window boundary

whisper does not always report a segment for the beginning of the audio it is
given: for some positions it reports its first segment many seconds into the
window, and for others it reports nothing at all. The behaviour depends on
where the window starts, not on the model, the threads or the context of the
previous window.

The pipeline notices such a region and decodes it again from a slightly
different position, because a window that starts a fraction of a second
earlier reports the speech that the first one did not. The attempts are
bounded, and the audio in front of the window is kept for two seconds so that
a window can start before the region. A region that carries speech and that
none of the attempts recovers is reported in a warning on stderr, with the
file and the time range.

The check that decides whether a region carries speech is a level and a share
of frames, not a voice activity detector, so the pipeline cannot prove that
every word of a recording is in the transcript. `docs/benchmarks/chunked-transcription.md`
has the measurements and the limits.

### Streaming input

The file path decodes a media file with ffmpeg and hands the audio to
whisper in windows of 30 seconds. A live source cannot be a file, so
`polyscribe-core::stream` provides the way in:

* `AudioSource` delivers **decoded** samples: 16 kHz, mono, f32. The
  pipeline does not resample; a source that captures at another rate has
  to convert before it delivers.
* The samples are **pulled**, never pushed: `next_block` is called when
  the pipeline needs more audio. That is the backpressure. A slow
  consumer slows the producer down, and the audio that waits in the
  pipeline is bounded by one window (30 s) plus the lookback (2 s).
* The end of the stream is **explicit**: `next_block` returns `None`.
* A source **error** ends the run and is reported to the caller.
* `CancellationToken` stops the run at the next safe boundary, which is
  before the next window is submitted for inference. A whisper call that
  is already running is not interrupted.

`StreamedAudio` turns a source into the same windows the file path
produces, and the window loop in `backend.rs` is shared by both paths.
There is one window assembler, one reconciliation and one recovery; the
file path keeps its behaviour.

#### The lifecycle of a streaming transcription

```text
  samples received  ->  window submitted  ->  segment finalized
  (source)              (inference)           (reconciliation)
```

* **Samples received** are audio that arrived from the source. They are
  not transcribed yet.
* **A window submitted** is a block of audio that was handed to
  whisper. Its length follows the policy: 30 seconds for the batch policy,
  the shorter live window for the live policy. The windows are numbered in
  the order they were submitted.
* **A segment** belongs to a window. The last segment of a window can
  be cut short by the end of the window, so it stays *provisional* until
  the next window confirms it. Only finalized segments reach the caller:
  a provisional segment is never presented as final.
* **Stream completion** means the source reached the end and the last
  window was flushed. A cancelled run reports the cancellation instead,
  and keeps only the segments that were finalized.

The events of a run are reported through `StreamEvent`: the samples that
arrived, the windows that were submitted, the segments that became final,
and either the completion or the cancellation of the run. The per-window
trace (`POLYSCRIBE_WINDOW_TRACE=1`) stays opt-in and separate from them.

#### The language

`Language::Auto` detects the language on the first window of the batch
policy and on the startup windows of the live policy, and pins it for the
windows that follow, because the detector is not stable enough to run on
every window. An English-only model selects English directly: language
detection with that model can return a language it cannot transcribe.
`Language::Explicit` uses the language it is given; an English-only model
rejects a non-English hint. The file path keeps its existing
explicit-language behavior.

The workflow that brings automatic language selection to the user exists
now: `polyscribe record` detects the language by default with a
multilingual model, selects English with an English-only model, and lets
`--language` override either choice. The file path still requires
`--language` and is unchanged.

#### What a microphone source has to do

A microphone source implements `AudioSource`: it captures 16 kHz mono
PCM, delivers it in blocks, and returns `None` when the capture ends.
The recording, the device selection and the hotkey belong to that
source, not to the pipeline. The source is the only part that has to
know about PipeWire. The source that ships with the pipeline is
`PipeWireCapture`, described in the section below.

#### Known limitations

* The batch policy uses windows of 30 seconds, so the first finalized
  segment of a live stream arrives after 30 seconds of audio have been
  collected and decoded, and a segment that is cut short by the end of the
  window waits for the next one. The live policy uses shorter windows, and
  the window size also decides the overlap and the recovery behaviour.
* The stream is transcribed in windows, so the transcript of a live
  recording is complete up to the last finalized segment, not up to the
  last sample.
* The cancellation is cooperative. A whisper call that is running is
  not interrupted, so the cancellation takes effect after it returns.
* Neither policy re-decodes a segment that covers a whole window: such a
  segment is complete, and a window of the same length cannot give it more
  context. A segment that is genuinely cut short by the end of the window is
  still re-decoded in the batch policy.
* The language of a live recording can only be detected on the longer
  startup windows. A recording that carries no speech in them is
  transcribed in the language that the last startup window reported,
  and a warning names that language as a guess.
* A live segment is dropped when its own timestamped audio interval holds
  less than two 20 ms frames above the speech-energy threshold. This filters
  Whisper's guessed phrases for a silent window without dropping a short
  utterance because it occupies little of a longer window.
* The live path also drops segments with a no-speech probability above 0.6.
  The batch/file path does not apply this extra filter, so it retains the
  behavior of the previous release.
* The live capture needs a running PipeWire session and the program
  `pw-record`. Without them there is no source, and the file path stays
  the way to transcribe a recording.

### Live microphone capture

`polyscribe record` records the microphone and transcribes it while the
recording runs. The capture is `PipeWireCapture`
(`crates/polyscribe-core/src/capture.rs`), an `AudioSource` of
`polyscribe_core::stream`, so the streaming path of the pipeline
consumes it like every other source. It needs a running PipeWire session
and the program `pw-record`.

#### The capture

The capture runs `pw-record` as a supervised child process. The command
is built with an explicit executable and an explicit argument list, so
nothing goes through a shell:

```text
pw-record --verbose --raw --format s16 --rate 16000 --channels 1 [--target NODE] -
```

The trailing `-` makes `pw-record` write the audio to its standard
output. `--raw` selects header-less PCM. The default WAV container is
not used, because a container needs a header that is only written when
the recording ends, and the pipeline needs the samples while the
recording runs. The samples are 16 kHz mono signed 16 bit little
endian, decoded to f32 for the pipeline (a sample is divided by 32768).

`pw-record` writes the audio to its standard output and its diagnostics
to its standard error. Two threads read them, so the capture cannot
deadlock on a full pipe. The reader thread decodes the PCM and puts
blocks of 4096 samples into a queue with 8 places. When the queue is
full the reader waits, the pipe of the child fills up and the child
waits. The memory of the capture therefore does not grow with the length
of the recording. The stderr thread keeps only the last 8 KiB of the
diagnostics, so a long recording cannot fill the memory.

`--verbose` makes `pw-record` report the format of its raw output on
stderr:

```text
raw: rate=16000 channels=1 fmt=s16 samplesize=2 stride=2
```

That line is parsed and checked against the format that was asked for.
A capture that delivers another rate, another channel count or another
format is refused with an error, instead of feeding misaligned audio
into whisper.

The child runs in its own process group, so a stop signal that reaches
the terminal reaches the run first and the capture stops the whole group
in a defined order. Normal shutdown sends SIGTERM to the group and escalates
to SIGKILL after two seconds. The direct child is reaped before the reader
threads are joined.

Linux sends the direct child a catchable SIGTERM when the thread that created
it exits (PR_SET_PDEATHSIG). This is best effort: it does not propagate to
descendants, and the child may catch or ignore it. Descendants that remain in
the process group are stopped during normal shutdown; descendants that leave
it are outside the cleanup guarantee. The configured capture program runs
with the caller's privileges and is not sandboxed. Keep its owning thread
alive while the capture is in use.

`pw-record` leaves with the exit code 1 when it is stopped by a signal.
The capture therefore does not judge the exit code on its own: it knows
whether it asked the child to stop, and only a child that failed without
being asked to stop is an error.

`pw-record` falls back to the default source when it is given a node
that does not exist, and it does not say so. A device that is asked for
is therefore checked against the nodes of the running session before the
capture starts (the list comes from `pw-cli ls Node`). An unknown device
is refused with the list of the sources of the session. `pw-record`
belongs to the Arch package `pipewire-audio`, `pw-cli` to the package
`pipewire`, and `pipewire-audio` depends on `pipewire`. The device
check therefore needs no package that the capture does not already need.

The capture cooperates with the cancellation of the run: the token of
the pipeline is shared with the capture, and the capture reports "no
audio right now" instead of blocking forever, so the pipeline notices
the cancellation.

#### The live window policy

The batch policy keeps the windows of 30 seconds and is unchanged. The
file path and the batch streaming path decode the same audio the same
way.

The live policy uses shorter windows, so that the text of a recording
appears while the recording is still running. The default live window
is 5 seconds and can be set with `--window`.

The window advances by at least half of its own length. The fixed 15
seconds of the batch policy would make a live pipeline wait for audio
that is further away than the window itself.

The first windows of a live run are longer (10 seconds by default). A
multilingual model detects the language on them, because a short window
carries too little speech for a reliable detection. An English-only model
selects English directly and skips this startup phase.

For a multilingual model, the language is only pinned when a window
carries speech. A language detected in silence is a guess, and a wrong
guess is worse than a late one. When the startup windows are used up,
the language is pinned anyway, so that the rest of the recording is
transcribed in one language, and a warning names the guess.

An explicit `--language` skips the startup phase, because the language
is known from the start.

A segment that reaches the end of its window can be cut short by it. It
stays provisional until the next window decodes it again, with the
context it needs. The live policy does not decode the same window
again: a segment that covers the whole window cannot get more context
from a window of the same length, so it is final. The batch policy
keeps the behaviour of the previous release.

The number of times a segment is decoded again is bounded, so that a
segment that stays cut short cannot cost an endless series of decodes.

The recovery of a region that whisper did not transcribe is the one of
the batch path. It is not switched off by the shorter window.

The segments of a live window are filtered by the energy of their own audio
interval. A segment is kept when its interval holds at least two 20 ms frames
above the speech-energy threshold. A window that only holds silence
contributes nothing, and a short utterance is kept even when it is a small
part of the window. A segment that whisper reports for a silence that lies
next to real speech keeps the interval of that speech and survives the
filter, because the filter cannot tell an invented segment from a real one
that carries energy.

The measured quality and latency of the live windows are in
`docs/benchmarks/live-transcription.md`. The current five-second default
has not been validated against natural speech.

#### The output of the record command

The standard output carries the transcript: one finalized segment per
line, as the segments become final. With the global `--json` flag the
lines are JSON objects, one per line, with the fields speaker, start,
end and text.

The standard error carries everything else: the readiness of the
capture, the text that is still provisional (prefixed with a "… "), and
the diagnostics of the run.

A provisional segment may still change. Only a finalized segment is
final, and it is never reported twice.

Ctrl+C stops the recording, the segments that were finalized are kept
and the exit status is 0. The stop is cooperative: a whisper call that is
running is not interrupted, so the run ends when the call returns. A
second Ctrl+C ends the run at once: the capture is stopped and the
process ends, because a user that presses the key again waits for
nothing. A capture that failed exits with a nonzero status.

### Model context lifecycle

The backend owns a session that holds the loaded Whisper model. The model is
located and loaded on the first media input of an invocation and then reused
for every following input, so a batch of N files loads the model once instead
of N times. On a GPU build that means one upload of the weights into VRAM
instead of N.

Each input file gets its own inference state, created from the shared model.
The state is what carries the decoder state of one file, so the outputs,
timestamps and error handling of the files stay independent. The model and
the states are released when the invocation ends; nothing is cached across
invocations.

### Backend selection

`select_backend` runs once per invocation, before any model is loaded:

- The GPU backends compiled into the binary are known from the cargo
  features; the devices that are actually present come from the ggml backend
  registry, the same registry whisper.cpp picks its GPU from.
- `cpu` always runs on the CPU.
- `cuda` and `hip` require both the feature and a matching device, and fail
  with an actionable error otherwise. A GPU request is never silently
  continued on the CPU.
- `auto` prefers CUDA, then HIP, and falls back to the CPU when no device is
  available, which it reports.

A device being present means the runtime found it. It does not claim that
every kernel of a transcription ran on the GPU; `-vv` shows the device that
ggml reported and the backend whisper.cpp selected.

## Data flow (models)

1) The Hugging Face manifest is fetched (API, with an on-disk ETag/TTL cache and an HTML-scrape fallback), enriched via HEAD requests.
2) `ModelManager` downloads files with concurrent ranged GETs (streaming fallback), verifies SHA-256, and renames `.part` into place atomically.
3) The manifest (`models.json`) tracks aliases, revisions, hashes, and sizes; `ls/rm/verify/update/gc` operate on it.

## Data flow (plugins)

1) The host discovers `polyscribe-plugin-*` executables on `PATH` and in the XDG plugin dir.
2) `plugins run` spawns `<plugin> run`, writes one JSON-RPC request line to its stdin, and forwards its NDJSON stdout stream.
3) `<plugin> info` prints capabilities JSON.

## Key decisions

- Local-first: `transcribe` and `record` run local inference; model management uses Hugging Face over HTTPS, and `youtube` uses `yt-dlp` to acquire remote metadata/audio before local inference. Plugins may perform their own network access.
- GPU selection is a build-time property: a binary built with `gpu-cuda`/`gpu-hip` links the corresponding runtime and can use it; without the feature the backend is unavailable and requesting it produces an actionable error. Runtime dlopen probing was tried and removed (unstable, never detected anything). A Vulkan backend is not wired up.
- Speaker labels are manual (per-input prompts). There is no automatic speaker diarization.
- Logging: `elog!`/`ilog!`/`dlog!` macros plus `ui::*` helpers; quiet mode suppresses info/success/progress, errors and warnings remain. stderr is used for diagnostics, stdout for results.
- Model integrity: downloads verify SHA-256 when the hash is known and use atomic `.part` → final renames; temp files are guarded against leaks.
- Path safety: model file names from remote listings/manifests are validated (no path separators in `ModelManager` cache names; no absolute paths or `..` components for manifest file paths).

## Extensibility

- New transcription engines: implement `TranscribeBackend` and register them in `select_backend` (`backend.rs`).
- New output formats: extend `output.rs` (`render_srt` is the pattern for text formats).
- New model sources: extend `models.rs` / `model_manager.rs` (the `HttpClient` trait makes the manager testable with stub clients).
- New plugins: implement the PSP/1 interface (`info` + `run`); see `plugins/polyscribe-plugin-example`.
- Packaging: respect XDG dirs; allow `POLYSCRIBE_*` overrides; avoid hard-coding system paths.

## Binary naming and CLI surface

- Binary is `polyscribe`; subcommands are `transcribe`, `youtube`, `record`, `models`, `plugins`, `completions`, and `man`.
- Keep CLI flags stable and documented; add new flags conservatively.
