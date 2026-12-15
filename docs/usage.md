# CLI usage

This is the user-facing reference for the `polyscribe` command. The executable's `--help` output is generated from the same argument definitions. Run `polyscribe --help` or `polyscribe <command> --help` for a short summary.

## Commands and global options

```text
polyscribe [OPTIONS] <COMMAND>
polyscribe transcribe [OPTIONS] <INPUTS>...
polyscribe youtube [OPTIONS] <URL>
polyscribe record [OPTIONS]
polyscribe models <COMMAND>
polyscribe plugins <COMMAND>
polyscribe key <set|rm|status> [PROVIDER]
polyscribe completions <bash|zsh|fish|powershell|elvish>
polyscribe man
```

Commands are `transcribe`, `youtube`, `record`, `models`, `plugins`, `key`, `completions`, and `man`. Clap also provides `help` and `--version`.

Global options:

| Option | Default | Effect |
|---|---|---|
| `--json` | off | Selects machine-readable output where a command provides it and suppresses decorative logs. It does not select YouTube's output format. |
| `--quiet` | off | Reduces informational output. Errors and warnings remain visible. |
| `-v`, `--verbose` | off | Increase diagnostic detail; repeat for more detail. These top-level options go before the subcommand. |
| `--no-interaction` | off | Do not prompt. This top-level option goes before the subcommand. |
| `--no-progress` | off | Disable progress bars and spinners. This top-level option goes before the subcommand. |

`--json` and `--quiet` may appear before or after a subcommand. A command's transcript or data stays on stdout; diagnostics go to stderr. See [stdout, stderr, and piping](#stdout-stderr-and-piping).

When stderr is a terminal, `transcribe` and `youtube` show a progress bar for the current transcription with elapsed time and an ETA derived from completed inference windows. `--quiet` and `--no-progress` disable it. The transcript stays on stdout.

## `transcribe`

Transcribe one or more local audio/video files, load JSON transcript inputs, and optionally merge entries. Audio/video is decoded with `ffmpeg`; Whisper inference is local. This command does not download a model or contact a remote service.

### Syntax and options

```text
polyscribe transcribe [OPTIONS] <INPUTS>...
```

Accepted media extensions are `mp3`, `wav`, `m4a`, `mp4`, `aac`, `flac`, `ogg`, `wma`, `webm`, `mkv`, `mov`, `avi`, `m4b`, `3gp`, `opus`, `aiff`, and `alac`, case-insensitive. JSON inputs use the shape `{"segments":[{"start":0.0,"end":1.2,"text":"spoken words"}]}`. Other JSON fields are ignored.

| Option | Default | Effect |
|---|---|---|
| `-o`, `--output <OUTPUT>` | stdout or error, depending on mode | In separate mode, names an output directory. In merge mode, names an output base path. In merge-and-separate mode, names the required output directory. |
| `-m`, `--merge` | off | Merge all inputs into one transcript. |
| `--merge-and-separate` | off | Write one merged transcript and a separate transcript for each input. Requires `-o OUTPUT_DIR`. |
| `--language <LANGUAGE>` | unset | Required if any input is audio/video. Pass a Whisper language hint such as `en` or `de`. JSON-only input does not need it. File transcription does not auto-detect language. |
| `--set-speaker-names` | off | Prompt for one manual speaker label per input. This is labeling, not diarization. |
| `--engine <ENGINE>` | `whisper` | Choose `whisper` (local), `voxtral-cloud` (Mistral API, uploads audio), `cloud` (uploads audio to the `--provider`), or `auto` (Mistral cloud only when the `mistral_token` file is configured, else local). See [Transcription engines](#transcription-engines). |
| `--voxtral-model <ID>` | engine default | Model id for `voxtral-cloud`. Default: `voxtral-mini-transcribe-3` (per the Mistral API docs; `voxtral-small-transcribe-3` is the other documented model). |
| `--provider <PROVIDER>` | config `provider` or `mistral` | Cloud provider of `--engine cloud`: `mistral` or `openrouter`. |
| `--model <ID>` | provider default | Model id of `--engine cloud` as the provider names it. Defaults: `voxtral-mini-transcribe-3` for `mistral`, `openai/whisper-large-v3-turbo` for `openrouter`. A `model` in `config.toml` is used only with the `provider` set there. `--provider` or `--model` with another engine is an error. |
| `--yes` | off | Acknowledge that the cloud engines upload audio and suppress the one-time warning. `POLYSCRIBE_CLOUD_OK=1` does the same. |
| `--gpu-backend <GPU_BACKEND>` | `auto` | Choose `auto`, `cpu`, `cuda`, or `hip`. GPU values require a matching compiled backend and available device. Only used with `--engine whisper`. |
| `--cleanup <PRESET>` | none | Add a shipped [cleanup preset](#text-cleanup) for this run on top of `config.toml`: `control-tokens` or `audio-events`. Repeatable. |
| `--raw` | off | No text cleanup for this run; the `[cleanup]` table of `config.toml` is ignored. Conflicts with `--cleanup`. |
| `--gpu-layers <GPU_LAYERS>` | `0` | Hidden and reserved. It currently has no supported effect; omit it. |

### Transcription engines

- `whisper` (default) is the local whisper.cpp engine described above, including the `cuda` and `hip` backends. It is unchanged.
- `voxtral-cloud` sends audio to the Mistral Audio Transcriptions API (`POST https://api.mistral.ai/v1/audio/transcriptions`). It is part of every build, needs no GPU and therefore works the same in the CPU, CUDA and HIP builds. It is opt-in with no automatic fallback from a local engine. Before the first upload of a run a one-line warning goes to stderr. The API key is read from `MISTRAL_API_KEY`, then from the system keyring (store it with `polyscribe key set mistral`, see [`key`](#key)), then from the file `mistral_token` in the polyscribe config directory (`~/.config/polyscribe/mistral_token` on Linux, `POLYSCRIBE_MISTRAL_TOKEN_FILE` overrides the path; keep it `chmod 600`, a file readable by others gets a warning). It is never logged or written to files. Long audio is decoded locally in 30 s windows and uploaded as small WAV chunks (one request each); segment timestamps from the API are shifted to the window position, and when the API returns none, the chunk bounds are used. Retries happen only on HTTP 429 and 5xx (at most 3, with exponential backoff). On a 429 that names its reset (`Retry-After` in seconds, or OpenRouter's `X-RateLimit-Reset`), PolyScribe waits for the reset up to 65 s instead; a later reset, such as OpenRouter's daily free-model limit, fails at once with the time until it resets. It is covered by tests against a local mock server and was exercised once against the live API with a 3-minute English clip.
- `cloud` uploads to the provider chosen with `--provider` (or `provider` in `config.toml`), with the same retries and warning as `voxtral-cloud` and no fallback. `--provider mistral` is the same service as `voxtral-cloud`, with the model from `--model`. `--provider openrouter` sends each chunk to OpenRouter's transcription endpoint (`POST https://openrouter.ai/api/v1/audio/transcriptions`, OpenAI-compatible, `response_format=verbose_json` with segment timestamps). OpenRouter passes the audio on to the provider of the model (the model id prefix, for example `openai/...` or `fish-audio/...`), and the upload warning names both. Models that cannot return timestamps answer the timestamp fields with HTTP 400; PolyScribe then warns, sends the chunk once more without them and keeps that for the rest of the run, so each chunk becomes one entry with the chunk bounds as times (coarse for SRT). A second HTTP 400 for the same chunk is reported as an error. The default model `openai/whisper-large-v3-turbo` returns segments; `GET https://openrouter.ai/api/v1/audio/transcriptions/models` lists the models with `verbose_json` support. The API key is read from `OPENROUTER_API_KEY`, then the system keyring (`polyscribe key set openrouter`), then the file `openrouter_token` in the config directory (`POLYSCRIBE_OPENROUTER_TOKEN_FILE` overrides the path). Free models (`:free` suffix) are limited by OpenRouter to 20 requests per minute and 50 per day, or 1000 per day after at least $10 of purchased credits (per [OpenRouter's limits page](https://openrouter.ai/docs/api_reference/limits)); every chunk is one request. OpenRouter therefore gets 300 s windows (about 9.6 MB of WAV per request, below its 25 MB upload limit), so each request covers 5 minutes of audio and the free-model request limits count per window; `voxtral-cloud` and `--provider mistral` keep 30 s windows. Whether a given `:free` model is served by the transcription endpoint at all is only known from a live run. A segment longer than 15 s is split into cues of at most 10 s at sentence ends (a cue is cut at a sentence end once it is 3 s long, and inside a sentence only to stay below 10 s) when the response carries per-word times for it, which the `fish-audio/...` models do (they otherwise return one segment per upload); the segment text with its punctuation and annotations is kept, and when the words do not line up with the text, or the model sends none, the segment stays as returned. The text is kept exactly as the model returns it, including control tokens such as `<|speaker:0|>` and bracketed annotations like `[music]`; [Text cleanup](#text-cleanup) removes them on request.
- `auto` picks the engine per run. It uses `voxtral-cloud` only when the token file exists and holds a non-empty key (same path as above, including the `POLYSCRIBE_MISTRAL_TOKEN_FILE` override); in that case a one-line notice on stderr names the token file and states that audio is uploaded, and `--engine whisper` stays local (suppress the notice with `--yes` or `POLYSCRIBE_CLOUD_OK=1`). The `MISTRAL_API_KEY` environment variable alone does NOT activate the cloud in `auto`, because other tools set it too and audio would otherwise be uploaded unintentionally. A key stored only in the system keyring does not activate it either; `auto` looks for the token file only. Without the token file, `auto` runs the local `whisper` engine. When `auto` uses the cloud and a request fails (network error, HTTP 401, 429 after the retries, 5xx, or a broken response), a warning with the scrubbed error goes to stderr and the rest of the run falls back to local whisper; the fallback is sticky, so the cloud is not tried again in that run. Explicit `--engine voxtral-cloud` gets no fallback and aborts on error as before.
- AMD GPUs: whisper with `gpu-hip` stays the GPU path. `voxtral-cloud` is the AMD-friendly Voxtral route, because the compute happens at Mistral. A local Voxtral engine is not part of this build.

### Examples and output

One audio input with no `-o` writes pretty JSON to stdout:

```bash
polyscribe transcribe --language en interview.wav > interview.json
```

With `-o` in the default separate mode, PolyScribe creates JSON, TOML, and SRT files in that directory. Names include a `YYYY-MM-DD_` date prefix:

```bash
polyscribe transcribe --language en -o transcripts interview.wav
```

Merge JSON transcripts and write all three formats using `merged` as the output base name:

```bash
polyscribe transcribe --merge -o transcripts/merged input-a.json input-b.json
```

Write both individual outputs and a merged output:

```bash
polyscribe transcribe --merge-and-separate -o transcripts input-a.json input-b.json
```

With multiple inputs and no `-o`, separate mode fails because there is no directory for the files. In merge mode, omitting `-o` writes the merged JSON transcript to stdout. A historical shorthand treats a final, non-existent positional path as the output path when there are at least two inputs and `-o` is absent; explicit `-o` is clearer and avoids ambiguity.

Common errors:

- Audio/video input without `--language`: add a language hint. Automatic language detection is available in `record` and `youtube`, not this command.
- `ffmpeg` missing or unable to decode the file: install `ffmpeg`, put it on `PATH`, and check that the input is readable media.
- No Whisper model found: install one with `polyscribe models add ...` or set `WHISPER_MODEL` to an existing model file.
- Explicit CUDA/HIP request unavailable: use `--gpu-backend cpu` or build with the matching feature and check the runtime/device. `auto` uses a detected compiled backend when available and otherwise uses CPU.
- `--merge-and-separate` without `-o`: provide an output directory.

## `youtube`

Transcribe the audio of a YouTube video. The default is audio-only. PolyScribe checks the local transcript cache first. On a cache miss, it runs `yt-dlp` to fetch metadata and download audio, then transcribes with the selected engine (see [Engines and cloud upload](#engines-and-cloud-upload)): by default the configured Voxtral wrapper or local Whisper. It never requests or downloads captions/subtitles.

### Syntax and options

```text
polyscribe youtube [OPTIONS] <URL>
```

| Option | Default | Effect |
|---|---|---|
| `--language <LANGUAGE>` | unset, meaning automatic selection | Hint passed to Voxtral and Whisper. Accepted values are at most 64 ASCII letters, digits, hyphens, or underscores. `auto` is not accepted; omit the option for automatic selection. |
| `--format <FORMAT>` | `txt` | Select one output format: `txt`, `srt`, or `json` (lowercase). |
| `-o`, `--output <OUTPUT>` | stdout | Write the selected format to this file instead of stdout. If the path is an existing directory, the file is written there under the canonical name `YYYY-MM-DD_<channel>_<video-id>_<title-slug>.<ext>`. |
| `--no-frontmatter` | off | Omit the YAML metadata frontmatter from `txt` output and write plain transcript text. `srt` and `json` are unchanged. |
| `--refresh` | off | Ignore a cached transcript, fetch audio, and transcribe again. The new result is cached when caching is available. |
| `--cookies <FILE>` | auto-discover `youtube/cookies.txt` in the app config directory | Override the stored Netscape-format YouTube cookie file. On Unix, cached transcripts are scoped to the selected file version. |
| `--no-cookies` | off | Skip cookie discovery and run anonymously with ordinary caching. Conflicts with `--cookies`. |
| `--prefer-manual` | on | Deprecated compatibility flag. No effect; captions are not used. |
| `--audio-only` | off | Compatibility alias. Audio is already the default. |
| `--captions-only` | off | Unsupported. Fails before any network or process invocation. It conflicts with `--audio-only`. |
| `--engine <ENGINE>` | `whisper` | Transcription engine: `whisper` (local: the optional `POLYSCRIBE_VOXTRAL` wrapper, then local Whisper), `voxtral-cloud` (Mistral cloud API, uploads the downloaded audio, no fallback), `cloud` (uploads the downloaded audio to `--provider`, no fallback), or `auto` (cloud only when the `mistral_token` file is configured, with a local fallback on cloud errors; else local). See [Engines and cloud upload](#engines-and-cloud-upload). |
| `--voxtral-model <ID>` | engine default | Model id for `voxtral-cloud`. Default: `voxtral-mini-transcribe-3`. |
| `--provider <PROVIDER>` | config `provider` or `mistral` | Cloud provider of `--engine cloud`: `mistral` or `openrouter`. |
| `--model <ID>` | provider default | Model id of `--engine cloud`, same rules as for `transcribe`. |
| `--yes` | off | Acknowledge that the cloud engines upload audio and suppress the one-time warning. `POLYSCRIBE_CLOUD_OK=1` does the same. |
| `--gpu-backend <GPU_BACKEND>` | `auto` | Choose `auto`, `cpu`, `cuda`, or `hip` for local Whisper fallback/transcription. |
| `--cleanup <PRESET>` | none | Add a shipped [cleanup preset](#text-cleanup) for this run on top of `config.toml`: `control-tokens` or `audio-events`. Repeatable. Applied when the transcript is written, so the cache keeps the raw text. |
| `--raw` | off | No text cleanup for this run; the `[cleanup]` table of `config.toml` is ignored. Conflicts with `--cleanup`. |

Supported URLs use HTTPS YouTube forms such as `youtube.com/watch`, `youtu.be`, `youtube.com/embed`, and `youtube.com/shorts`.

### Examples

```bash
# Transcript text to stdout, automatic language selection
polyscribe youtube 'https://www.youtube.com/watch?v=VIDEO_ID'

# SRT file, with a language hint
polyscribe youtube 'https://youtu.be/VIDEO_ID' --language de --format srt -o talk.srt

# JSON to stdout, ignoring the cached transcript
polyscribe youtube 'https://www.youtube.com/watch?v=VIDEO_ID' --format json --refresh

# Explicit cookie file for a YouTube authentication/bot challenge
polyscribe youtube 'https://www.youtube.com/shorts/VIDEO_ID' --cookies /path/to/cookies.txt
```

`--json` is a global output/logging option and does not change `--format`. For JSON transcript content, use `--format json`.

### Engines and cloud upload

`--engine` selects how the downloaded audio is transcribed:

- `whisper` (default) is the unchanged local path: the optional `POLYSCRIBE_VOXTRAL` wrapper first, then one local Whisper attempt.
- `voxtral-cloud` transcribes the downloaded audio file with Mistral's Audio Transcriptions API (`POST https://api.mistral.ai/v1/audio/transcriptions`, see [Transcription engines](#transcription-engines) for the shared details: model, chunking, retries). There is no fallback: a cloud error aborts the run with the `cloud` error category. The API key is read from `MISTRAL_API_KEY`, the system keyring, or the `mistral_token` file (same order as for `transcribe`); it is never logged, never written to files, and never part of any cache entry, and it is scrubbed from error messages.
- `cloud` transcribes the downloaded audio with the provider from `--provider` (see [Transcription engines](#transcription-engines)); like `voxtral-cloud` it has no fallback and fails with the `cloud` category.
- `auto` uses `voxtral-cloud` only when the `mistral_token` file is configured (the `MISTRAL_API_KEY` env var alone does not activate it), prints the same one-line notice as `transcribe --engine auto`, and falls back to the local path (wrapper, then Whisper) with a visible warning when the cloud fails. Without the token file, `auto` is the local path directly.

Data protection: with `--engine voxtral-cloud`, `--engine cloud`, or a cloud-resolving `auto`, only the audio file that was already downloaded locally for this run is uploaded (to Mistral, or to OpenRouter and from there to the model's provider). No cookies, no URL, and no video metadata are sent. Before the first upload of a run a one-line warning goes to stderr; suppress it with `--yes` or `POLYSCRIBE_CLOUD_OK=1`.

Cache identity: the requested engine and the `--voxtral-model` value are part of the cache request key, and the record stores which source really produced it (`local-voxtral`, `local-whisper`, or `cloud-voxtral` with the model id and the language hint; a cloud entry never contains the API key or the token-file path). A cloud result is therefore never served to a `whisper` request and vice versa. An `auto` result that fell back to the local engine is stored under the `auto` key with the local source identity, so the entry always names the engine that really produced it. The normalization version was raised to 5 when the fixed `speaker1` label was removed, so cache entries written before that change (which may still contain `speaker1` in their cues) are discarded and never served; the cache schema and directory stay at v4.

Speaker labels: YouTube transcription does not diarize. Cues no longer carry the fixed `speaker1` label, so `txt` output is plain flowing text without `speaker1:` prefixes and JSON cues have no `speaker` field (it is omitted when empty).

### Set up YouTube cookies once

On Linux, PolyScribe automatically uses `$XDG_CONFIG_HOME/polyscribe/youtube/cookies.txt`, or `~/.config/polyscribe/youtube/cookies.txt` when `XDG_CONFIG_HOME` is unset or not absolute. The discovered filename must be exactly **`cookies.txt`**. The installed binary's location and current working directory do not affect discovery. `--cookies FILE` overrides this default; `--no-cookies` skips it entirely. No cookie file is shipped with PolyScribe.

To export a YouTube session:

1. Install [Get cookies.txt LOCALLY for Chromium](https://chromewebstore.google.com/detail/get-cookiestxt-locally/cclelndahbckbenkjhflpdbgdldlbecc) or [cookies.txt for Firefox](https://addons.mozilla.org/en-US/firefox/addon/cookies-txt/), and allow the extension in private/incognito windows. These are the extensions linked by [yt-dlp's FAQ](https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp).
2. Open a fresh private/incognito window, visit YouTube, and complete the required verification or sign-in.
3. In the same tab, visit `https://www.youtube.com/robots.txt`. Keep it as the only tab in that private session.
4. Export only `youtube.com` cookies in **Netscape** format, saving them as **`cookies.txt`**. Do not choose JSON or an export of all sites.
5. Close that private session without signing out first, and do not reopen the exported session. This follows [yt-dlp's cookie-export procedure](https://github.com/yt-dlp/yt-dlp/wiki/Extractors#exporting-youtube-cookies) to reduce cookie rotation.

Install the exported file with owner-only permissions. These commands work in Bash and Fish and use the default Linux location:

```sh
install -d -m 700 ~/.config/polyscribe/youtube
install -m 600 ./cookies.txt ~/.config/polyscribe/youtube/cookies.txt
polyscribe youtube 'https://www.youtube.com/shorts/VIDEO_ID'
```

If you set `XDG_CONFIG_HOME`, use that directory in place of `~/.config`. Cookie discovery never creates directories or changes permissions. The `youtube` directory must belong to your user and allow no group/other access (`0700` recommended). The cookie file must be a user-owned regular file with no group/other permissions (`0600` recommended; `0400` also works). Discovery rejects symlinks anywhere in the path, an app config directory owned by another user, and writable parent directories, except root-owned sticky directories such as `/tmp`. Use `--cookies FILE` for an explicitly chosen path when automatic discovery cannot safely resolve your layout. Explicit paths retain their existing regular-file/size checks and may follow symlinks.

A missing default file means anonymous operation. An existing unsafe, unreadable, empty, or invalid file produces an error instead of silently switching to anonymous access. A short stderr message reports when stored cookies are selected; cookie contents are never printed. Automatic discovery uses Unix ownership and permissions; non-Unix platforms retain explicit `--cookies` support without automatic discovery. Linux is the tested platform.

Treat `cookies.txt` as a session credential: keep it out of repositories, shared folders, and unencrypted backups, and remove unnecessary export copies after installation. File permissions do not protect it from other processes running as your user. Cookies can expire or still fail verification; replace the export when authentication fails. [yt-dlp also warns of account restrictions when using an account for downloads](https://github.com/yt-dlp/yt-dlp/wiki/Extractors#exporting-youtube-cookies). PolyScribe never refreshes cookies from your browser automatically.

### Output and errors

When no output file is given, the selected transcript is written to stdout with a trailing newline. `txt` starts with a YAML frontmatter block (`---` ... `---`) holding `title`, `source` (the canonical watch URL), `video_id`, `channel`, `channel_url`, `upload_date` (ISO `YYYY-MM-DD`), `duration` (whole seconds, omitted when unknown), `language`, `transcribed_at` (ISO-8601 with timezone, the time of the original transcription), and a `transcription:` block with the `engine`, `model`, and, for Whisper, the `backend` actually used; after the closing `---` comes the cue text. String values are double-quoted YAML scalars (JSON-style escapes), so titles with colons, quotes, newlines, or emoji stay intact; missing metadata fields are written as `null`, never as placeholders. `--no-frontmatter` writes the plain cue text without this block. `srt` contains numbered timed cues only; the SRT format cannot carry metadata, so `srt` output is identical with and without frontmatter. `json` contains the source URL, video ID, available title/uploader/channel/channel_url/upload_date/duration, `transcribed_at`, requested language, the language of the source that produced the transcript (Voxtral-reported language for the local wrapper, the hint for Whisper and for `voxtral-cloud`, `null` when no hint was given; never a guessed value), engine/model, cue count, normalization statistics, and timed cues; missing metadata fields are `null`. `source` is `local-voxtral`, `local-whisper`, `cloud-voxtral`, or `cloud-<provider>` (`cloud-openrouter`), and `engine` is `voxtral`, `whisper`, `voxtral-cloud`, or `cloud` with the model id. `--engine cloud --provider mistral` reports as `cloud-voxtral`/`voxtral-cloud`. The audio-only JSON also retains `caption_language`, `is_automatic`, and `is_translated` fields as `null`. The command writes a short source summary to stderr, including when stdout is JSON or `--quiet` is used. `-o` writes the transcript file and reports the destination on stderr.

Common failures are reported on stderr with a category such as `invalid_url`, `invalid_language`, `unsupported_format`, `tool_unavailable`, `rate_limited`, `forbidden`, `network`, `audio_download`, `whisper`, or `cloud` (a `voxtral-cloud` failure; explicit `--engine voxtral-cloud` aborts with it, `auto` only after the local fallback also failed):

- Invalid URL or language: use a supported HTTPS YouTube URL and omit `--language` for automatic selection.
- `yt-dlp` unavailable: install it and put it on `PATH`, or set `POLYSCRIBE_YTDLP` to its file path.
- `authentication_required`: YouTube requires bot verification. Install or replace the stored `cookies.txt`, or supply `--cookies FILE`; `--refresh` only bypasses the transcript cache. See [cookie setup](#set-up-youtube-cookies-once).
- `invalid_cookies`: supply a readable, nonempty regular file in Netscape format, at most 4 MiB.
- HTTP 403/429 or another download error: check that the video is available to your network/account and try again later. PolyScribe does not start transcription after a download failure and does not retry through captions.
- Voxtral failure followed by a Whisper error: install a Whisper model or point `WHISPER_MODEL` at a valid local model. See [Whisper model lookup](#whisper-model-lookup).
- `cloud`: the cloud engine failed (no API key, HTTP error, or an invalid response). With `--engine auto` this category only appears when the local fallback failed too; with `--engine voxtral-cloud` and `--engine cloud` there is no fallback. Store a key with `polyscribe key set mistral` (or `openrouter`), set `MISTRAL_API_KEY` (`OPENROUTER_API_KEY`), or create the `mistral_token` (`openrouter_token`) file, and use `--engine whisper` to stay local.
- Unsupported caption mode: remove `--captions-only`; caption transcription is not implemented.
- Invalid output path or unwritable destination: use a path without `..` components or control characters and ensure its parent directory exists and is writable.

### Cache behavior and invalidation

On Unix, explicit and automatically discovered cookies both support transcript caching. The selected cookie file is validated and captured before cache lookup. Its device, inode, size, modification time and change time separate its cache entries from anonymous requests and other cookie-file versions. Cookie contents, paths, and content-derived hashes are never saved in the cache. Changing or replacing the cookie file invalidates reuse; explicit and automatic selection of the same unchanged file share results. `--no-cookies` selects the anonymous cache, leaving authenticated entries separate. Non-Unix builds continue to bypass authenticated caching because a sufficiently precise file identity is not implemented there.

Authenticated transcripts, including any account-restricted content, are stored in the existing protected local cache as plaintext. Cache hits do not contact YouTube or recheck current account authorization; they report `Using cached YouTube transcript.` Use `--refresh` to acquire a fresh result. Existing anonymous entries remain reusable.

On a cache miss, PolyScribe gives yt-dlp a private temporary copy of the captured cookie bytes, shared by the metadata and audio requests. The original is never modified, and PolyScribe does not automatically access browser cookies or load yt-dlp configuration. The temporary copy is removed on normal completion and handled errors; the signal-cleanup limitation below also applies to cookies. Transcripts can still be explicitly saved with `-o`.

YouTube transcripts are stored under `$XDG_CACHE_HOME/polyscribe/youtube/v4/`, or `~/.cache/polyscribe/youtube/v4/` when `XDG_CACHE_HOME` is unset and `HOME` is available. The cached cues are reused across TXT, SRT, and JSON renders. The cache moved from schema/path v3 to v4 with the richer video metadata, so old v3 entries (which lack `channel`, `channel_url`, and `upload_date`) are never served with empty fields; they stay in their old directory untouched. `transcribed_at` is the time of the original transcription recorded in the cache entry; a cache hit reports that original time, not the time of the hit.

Cache identity includes the cache/schema, normalization and audio-policy versions, video ID, requested language, configured Voxtral executable identity, the requested engine (`whisper`/`voxtral-cloud`/`cloud`/`auto`), the `--voxtral-model` value, and for `cloud` the provider and the `--model` value. Voxtral identity includes its configured path and resolved executable/symlink metadata. A Whisper-backed result also records the model identity and is rejected when the selected model's file metadata changes. A cloud-backed result records the model id and language hint, never the API key or token-file path. Changing the language, Voxtral executable, engine, model, relevant version, or Whisper model invalidates the matching entry; a cloud entry can never satisfy a whisper request and vice versa. The normalization version is 5 since the fixed `speaker1` label was removed; entries cached under version 4 are discarded, not served. Unsafe, unreadable, invalid, or unavailable cache storage is ignored and the command continues without caching. `--refresh` bypasses lookup; there is no separate YouTube cache-clear subcommand.

### Network, limits, and temporary files

YouTube processing is not fully offline: `yt-dlp` contacts YouTube and related hosts to retrieve metadata and audio. With the default `whisper` engine, transcription itself then runs locally; with `--engine voxtral-cloud` (or cloud-resolving `auto`) the downloaded audio is additionally uploaded to the Mistral API. Metadata retrieval is limited to 120 seconds and 50 MiB of stdout. Audio download is limited to 15 minutes and 250 MiB. Voxtral and the ffmpeg audio decoder each have a 60-minute process deadline. The decoder deadline does not interrupt a Whisper inference call already running in-process. Temporary downloads use a private temporary directory and are removed on normal completion and handled errors. The YouTube command does not install `SIGINT` or `SIGTERM` handlers; abrupt signal termination can bypass cleanup and leave temporary files. A subprocess descendant that leaves its process group may also survive termination.

## Optional Voxtral wrapper

Voxtral is not bundled, downloaded, or configured automatically. Set `POLYSCRIBE_VOXTRAL` to an absolute path to a local executable to enable it:

```bash
export POLYSCRIBE_VOXTRAL="$HOME/.local/bin/polyscribe-voxtral"
polyscribe youtube 'https://youtu.be/VIDEO_ID' --language en
```

PolyScribe invokes the file directly, without a shell, with these arguments:

```text
--protocol-version 1 --input /absolute/path/to/audio
[--language en]
```

The wrapper must write one JSON object to stdout:

```json
{"protocol_version":1,"engine":"voxtral","model":"local-model","language":"en","cues":[{"start_ms":0,"end_ms":1200,"text":"Hello."}]}
```

`language` is a language code or `null`; `cues` must be a non-empty array of timed text cues. The wrapper may write diagnostics to stderr, but PolyScribe does not forward child stderr to the terminal. It reports bounded typed failures such as a nonzero exit code, timeout, oversized output, or invalid protocol response without printing arbitrary child output.

If the variable is unset or the wrapper fails, PolyScribe makes exactly one local Whisper attempt with the same audio. It does not install the wrapper or Whisper model. Local Whisper requires a valid model file; see the next section.

## `record`

Record from the current PipeWire session and transcribe while audio arrives. It uses local Whisper and does not contact a remote service.

### Syntax and options

```text
polyscribe record [OPTIONS]
```

| Option | Default | Effect |
|---|---|---|
| `--model <MODEL>` | automatic model lookup | Use a model file path or a model name in the transcription model directory/cache. |
| `--language <LANGUAGE>` | auto-detect for multilingual models | Set the language, for example `en` or `de`. English-only models use English and reject non-English hints. |
| `--device <NODE>` | PipeWire session's default source | Select a named PipeWire node. PolyScribe checks it against the running session when it can list sources. |
| `--window <WINDOW>` | 5 seconds | Live window duration in seconds. Values must be finite and at least 2 seconds. |
| `-o`, `--output <OUTPUT>` | no file | Also write transcript lines to this file, truncating an existing file. |
| `--gpu-backend <GPU_BACKEND>` | `auto` | Choose `auto`, `cpu`, `cuda`, or `hip`; GPU choices need a matching build and device. |
| `--cleanup <PRESET>` | none | Add a shipped [cleanup preset](#text-cleanup) for this run on top of `config.toml`: `control-tokens` or `audio-events`. Repeatable. |
| `--raw` | off | No text cleanup for this run; the `[cleanup]` table of `config.toml` is ignored. Conflicts with `--cleanup`. |

Examples:

```bash
# Detect language and use the default PipeWire source
polyscribe record

# Set language and device; save transcript lines as well as writing stdout
polyscribe record --language de --device voice_arctis_mono --output recording.txt
```

The output on stdout is one finalized segment per line. With global `--json`, each line is a JSON object with `speaker`, `start`, `end`, and `text`. Provisional text and diagnostics go to stderr. `--quiet` suppresses informational status and provisional text, not errors or warnings. A segment is printed once, after it is finalized. Ctrl+C asks the run to stop at a safe boundary; a Whisper call already running is not interrupted. A second Ctrl+C ends the process immediately.

Common errors include missing PipeWire/`pw-record`, a missing model, an unknown device, and a window shorter than two seconds. If source enumeration fails, PolyScribe warns and continues with the requested device because it cannot verify it.

## `models`

Manage Whisper models from Hugging Face. These commands use the network for model searches and downloads, except local operations such as listing the manifest, removing, verifying, garbage collection, and clearing the manifest cache.

All commands except `download` and `clear-cache` accept `--concurrency <N>` (default `4`) and `--limit-rate <BYTES_PER_SEC>` (default unlimited). They control transfer behavior where downloads occur; they do not make local operations use the network. `--json` selects structured output where available. Model commands return exit code `2` for not found, `3` for network failure, and `4` for failed verification; success is `0`.

| Command | Purpose and example |
|---|---|
| `models ls` | List the installed-model manifest and discover local `*.bin` / `*.gguf` files: `polyscribe models ls` |
| `models add <REPO> <FILE>` | Download or update a model and derive its alias from the repo/file: `polyscribe models add ggerganov/whisper.cpp ggml-tiny.en.bin` |
| `models rm <ALIAS_OR_FILE>` | Remove an installed model by alias or file name: `polyscribe models rm ggml-tiny.en.bin` |
| `models verify <ALIAS_OR_FILE>` | Check the installed file against its known SHA-256: `polyscribe models verify ggml-tiny.en.bin` |
| `models update` | Update Hugging Face models; discovered local files are skipped: `polyscribe models update` |
| `models download` | Open the interactive Hugging Face model selector: `polyscribe models download` |
| `models clear-cache` | Remove the cached Hugging Face manifest so the next request fetches it again: `polyscribe models clear-cache` |
| `models gc` | Remove unreferenced files and stale manifest entries: `polyscribe models gc` |
| `models search <REPO> [--query <SUBSTRING>]` | Search a Hugging Face repo for `.bin` and `.gguf` model files: `polyscribe models search ggerganov/whisper.cpp --query tiny` |

`models download` is interactive and is skipped when stdin is not a terminal or `--no-interaction` is set. In scripts, prefer `models add`. A missing repo/file, an unavailable Hugging Face service, or rate limiting can fail a network command. Use a valid repo and filename, check connectivity, and set `HF_TOKEN` only when authenticated access is required.

## `plugins`

Discover and run local plugin executables. PolyScribe searches `PATH` and the platform's PolyScribe data directory under `plugins/`. These commands do not contact remote services themselves, but a plugin runs with your user privileges and may perform its own network access.

| Syntax | Output and example |
|---|---|
| `plugins list` | Print discovered plugin names, one per line: `polyscribe plugins list` |
| `plugins info <NAME>` | Run the plugin's `info` operation and print its capabilities JSON: `polyscribe plugins info example` |
| `plugins run <NAME> <COMMAND> [--payload <JSON>]` | Send one request and forward the plugin's output stream: `polyscribe plugins run example generate_metadata --payload '{"url":"https://example.com"}'` |

If omitted, `--payload` defaults to `{}`. Valid JSON text is sent as a JSON value; non-JSON text is sent as a JSON string. Child stderr is inherited by the terminal. A missing plugin, invalid JSON from `info`, or nonzero `run` exit is an error. `plugins run` forwards stdout lines and does not validate their contents. The `--payload` option avoids a name collision with global `--json`.

## `key`

Manage the API keys of the cloud engines in the system keyring: the Secret Service (GNOME Keyring, KWallet, KeePassXC) on Linux and the BSDs, the Keychain on macOS, the Credential Manager on Windows. Each key is one entry with the service `polyscribe` and the provider id as user name. The providers are `mistral` (engines `voxtral-cloud` and `cloud`) and `openrouter` (engine `cloud`).

| Syntax | Effect and example |
|---|---|
| `key set <PROVIDER> [--no-verify]` | Store the key, replacing a stored one. Before storing, one authenticated GET asks the provider whether it accepts the key (Mistral: `GET https://api.mistral.ai/v1/models`, OpenRouter: `GET https://openrouter.ai/api/v1/key`, which also reports how many free-model requests are left today). A key answered with HTTP 401 or 403 is not stored; when the provider cannot be reached, the key is stored with a warning. `--no-verify` skips the check. With the keyring turned off or unavailable, the command fails before it asks for the key and before anything is sent, and the error names the alternatives for a machine without a keyring: the environment variable (`MISTRAL_API_KEY`, `OPENROUTER_API_KEY`) or the token file (`chmod 600`). On a terminal the key is read from a hidden prompt, otherwise from the first line of stdin: `pass show mistral \| polyscribe key set mistral`. The key is never accepted as an argument, because arguments end up in the shell history and the process list. With `--no-interaction` on a terminal there is no prompt, so pipe the key. |
| `key rm <PROVIDER>` | Remove the stored key: `polyscribe key rm openrouter` |
| `key status` | Print one line per provider on stdout naming the source the key would come from (environment variable, system keyring, or token file), never the key: `polyscribe key status` |

Lookup order for every upload: the environment variable (`MISTRAL_API_KEY`, `OPENROUTER_API_KEY`), then the system keyring, then the token file (`mistral_token`, `openrouter_token`). A keyring that cannot be used (no session bus over SSH or in CI, a locked keyring, no keyring support on the platform) is skipped, and the lookup continues with the token file; `-v` shows why it was skipped. `POLYSCRIBE_NO_KEYRING=1` turns the keyring off: lookups skip it, and `key set`/`key rm` fail. `--engine auto` still only looks for the token file (see [Transcription engines](#transcription-engines)). The keyring support on macOS and Windows is untested; CI covers Linux only, and the workspace does not compile on Windows yet.

## `completions` and `man`

Both commands write generated content to stdout and can be redirected to files:

```bash
polyscribe completions bash > polyscribe.bash
polyscribe man > polyscribe.1
```

Supported completion targets are `bash`, `zsh`, `fish`, `powershell`, and `elvish`. An unsupported target is rejected by argument parsing.

## Whisper model lookup

`WHISPER_MODEL=/path/to/model.bin` selects an exact existing file. A bare file name such as `WHISPER_MODEL=ggml-small.bin` is looked up in `POLYSCRIBE_MODELS_DIR`, then `$XDG_DATA_HOME/polyscribe/models` or `~/.local/share/polyscribe/models`. Otherwise PolyScribe searches the same directories and uses the largest `.bin` model it finds. Model downloads and local discovery use the same directory by default.

To download a model non-interactively:

```bash
polyscribe models add ggerganov/whisper.cpp ggml-tiny.en.bin
```

An English-only model can only be used with English. A multilingual model can use language detection where the command supports it, or an explicit language hint.

## Text cleanup

Transcripts are raw by default: the text of every segment is what the model returned, trimmed. Nothing is stripped, not even model control tokens such as `<|speaker:0|>` or annotations such as `[music]`. Text cleanup is opt-in and applies to every engine: `whisper`, `voxtral-cloud`, `cloud`, `auto` (with its fallback), the optional local Voxtral wrapper of `youtube`, and `record`.

Cleanup is a list of regular-expression rules. Each rule can be limited to the models whose id matches a glob, so a quirk of one model does not touch the others. Rules come from two places:

- the `[cleanup]` table of `config.toml` (always on when present), and
- `--cleanup <PRESET>` on `transcribe`, `record` and `youtube` (this run only, repeatable, added after the presets of `config.toml`). `--raw` turns all cleanup off for a run, including the table in `config.toml`; it conflicts with `--cleanup`.

### Configuration

```toml
[cleanup]
presets = ["control-tokens", "audio-events"]   # shipped presets, in this order

[[cleanup.rule]]
models = ["fish-audio/*", "openai/whisper-?"]   # globs on the model id; omit or leave empty for every model
pattern = '(\w+)-(\w+)'                         # Rust regex syntax
replace = "$2 $1"                               # optional; empty (the default) deletes the match

[[cleanup.rule]]
pattern = 'um,? '
```

- `pattern` uses the syntax of the Rust [`regex`](https://docs.rs/regex/latest/regex/#syntax) crate (no look-around or backreferences; matching runs in linear time). Use a TOML literal string (single quotes) to avoid doubling backslashes.
- `replace` may refer to capture groups with `$1` or `${name}`. Write `$$` for a literal dollar sign. A group reference takes every letter, digit and underscore that follows it, so `$1a` is the group named `1a` (empty); write `${1}a`.
- `models` is a list of globs on the model id (see [the model id per engine](#the-model-id-per-engine)). `*` matches any run of characters, including `/`; `?` matches exactly one character; every other character is literal. A glob must match the whole id and is case-sensitive. A rule without `models`, or with an empty list, applies to every model. An empty glob string is an error.
- Unknown keys in the `[cleanup]` table or a rule are errors.

### Presets

- `control-tokens` replaces every match of `<\|[^\s|<]*\|>` with one space. It removes model control tokens such as `<|speaker:0|>` or `<|endoftext|>`; the text between the delimiters is empty or holds no whitespace, `|` or `<`.
- `audio-events` replaces every match of `\[[^\]\n]{1,80}\]` with one space. It removes short bracketed annotations on one line such as `[music]` or `[speaking with a robotic voice]`; longer brackets stay.

Both presets apply to every model and are off unless named in `presets` or with `--cleanup`. An unknown preset name is an error that lists the known ones.

### Order and result

- Rules run in this order: the presets in the order named (those of `config.toml`, then those of `--cleanup`, duplicates ignored), then the `[[cleanup.rule]]` entries in file order. Each rule sees the output of the one before it.
- When at least one rule changed the text, runs of whitespace collapse to one space and the result is trimmed. When no rule changed it, the text is only trimmed and otherwise byte-identical.
- A segment (an entry in `transcribe` and `record`, a cue in `youtube`) whose text is empty after the cleanup is dropped. The ids of `transcribe` outputs are assigned after that, so they stay consecutive; a dropped `youtube` cue is not counted in `cue_count`, and the SRT numbering stays consecutive.
- An invalid regex, an invalid or empty glob, or an unknown preset fails the command before any work (no download, no upload, no recording) with a message such as `cleanup.rule[0]: invalid pattern "(unclosed": ...`. `--raw` skips this check, but `config.toml` itself is still parsed.

### The model id per engine

A rule with `models` applies when one of its globs matches the id of the model that produced the text. After an `--engine auto` fallback that is the local model, not the cloud model.

| Engine | Model id |
|---|---|
| `voxtral-cloud` | The model id sent to the API: `--voxtral-model`, else `voxtral_model` in `config.toml`, else `voxtral-mini-transcribe-3`. |
| `cloud` | The model id sent to the API: `--model`, else the `model` of `config.toml` for the same provider, else the provider default, for example `fish-audio/transcribe-2-pro:free` or `openai/whisper-large-v3-turbo`. |
| `whisper` (`transcribe`, `record`, `youtube`) | The file name of the Whisper model file, for example `ggml-base.bin`, without the directory. `youtube` shows the same name as `model` in its JSON and frontmatter. |
| `auto` | The Voxtral model id (`--voxtral-model`, else `voxtral_model` in `config.toml`, else `voxtral-mini-transcribe-3`) while the cloud works; after the fallback the file name of the Whisper model. |
| Local Voxtral wrapper (`youtube`) | The model string of the wrapper's source, shown as `model` in the JSON and frontmatter. |

JSON transcripts passed to `transcribe` are merged as they are: nothing is transcribed, so no cleanup runs and `--cleanup` has no effect on them.

### Where it applies

- `transcribe` cleans the entries of each audio or video input right after the engine returns them, before sorting, merging and writing the JSON, TOML and SRT outputs.
- `record` cleans each segment before it is printed or written to `--output`, and the provisional text on stderr.
- `youtube` cleans when the transcript is rendered. The transcript cache keeps the raw cues, and the cache key does not change, so a changed rule or a different `--cleanup` needs no new transcription and shows up on the next cache hit. The cue count in the output and in the stderr summary is the count after the cleanup.

```bash
# Remove control tokens and bracketed annotations for one run
polyscribe transcribe --engine cloud --provider openrouter --cleanup control-tokens --cleanup audio-events --language en -o out talk.wav

# Ignore the cleanup rules of config.toml
polyscribe youtube --raw 'https://youtu.be/VIDEO_ID'
```

## Configuration and environment

Optional defaults can be stored in `~/.config/polyscribe/config.toml` (or at the path in `POLYSCRIBE_CONFIG`). Precedence is `CLI flags > env vars > config.toml > built-in defaults`:

```toml
engine = "auto"          # "whisper" | "voxtral-cloud" | "cloud" | "auto"
gpu_backend = "auto"     # "auto" | "cpu" | "cuda" | "hip"
language = "de"
voxtral_model = "voxtral-mini-transcribe-3"
provider = "openrouter"  # engine = "cloud": "mistral" | "openrouter"
model = "openai/whisper-large-v3-turbo"  # used only with this provider

[cleanup]               # optional, see Text cleanup
presets = ["control-tokens"]

[[cleanup.rule]]
models = ["fish-audio/*"]
pattern = "\\s+([,.!?])"
replace = "$1"
```

`models_dir` and `plugins_dir` are also supported (`POLYSCRIBE_MODELS_DIR` overrides `models_dir`). The `[cleanup]` table is described in [Text cleanup](#text-cleanup).

| Variable | Purpose and default |
|---|---|
| `POLYSCRIBE_CONFIG` | Override the `config.toml` file path. |
|---|---|
| `POLYSCRIBE_MODELS_DIR` | Override the directory searched for transcription models. |
| `WHISPER_MODEL` | Select one exact local Whisper model file. |
| `POLYSCRIBE_YTDLP` | Select the `yt-dlp` executable file instead of searching `PATH`. |
| `POLYSCRIBE_VOXTRAL` | Absolute path to the optional local Voxtral wrapper. Unset by default. |
| `MISTRAL_API_KEY` | Mistral API key, read only by `--engine voxtral-cloud` and `--engine cloud --provider mistral`; takes precedence over the system keyring and the `mistral_token` file in the config directory. Never logged or written to files. |
| `POLYSCRIBE_MISTRAL_TOKEN_FILE` | Override the path of the Mistral token file. |
| `OPENROUTER_API_KEY` | OpenRouter API key for `--engine cloud --provider openrouter`; takes precedence over the system keyring and the `openrouter_token` file. Never logged or written to files. |
| `POLYSCRIBE_OPENROUTER_TOKEN_FILE` | Override the path of the OpenRouter token file. |
| `POLYSCRIBE_NO_KEYRING` | Set to `1` to turn the system keyring off: API key lookups skip it and `polyscribe key set`/`rm` fail. |
| `POLYSCRIBE_CLOUD_OK` | Set to `1` to suppress the one-time upload warning of the cloud engines (same as `--yes`). |
| `XDG_DATA_HOME`, `XDG_CACHE_HOME`, `XDG_CONFIG_HOME`, `HOME` | Resolve model, cache, config, and plugin paths. |
| `POLYSCRIBE_CACHE_DIR` | Override the model-download cache base; model files are stored below its `models/` child. |
| `POLYSCRIBE_CONFIG_DIR` | Override the model manifest config directory when `POLYSCRIBE_CACHE_DIR` is also set. Otherwise the XDG/HOME default is used. |
| `HF_TOKEN` | Optional token for authenticated Hugging Face requests. |
| `POLYSCRIBE_NO_CACHE_MANIFEST` | Any set value disables the Hugging Face manifest cache. |
| `POLYSCRIBE_MANIFEST_TTL_SECONDS` | Manifest cache lifetime; default `86400` seconds. |
| `POLYSCRIBE_HF_REPO` | Default Hugging Face repository for the interactive downloader; default `ggerganov/whisper.cpp`. |
| `POLYSCRIBE_USER_AGENT` | Override the HTTP user agent. |
| `POLYSCRIBE_HTTP_TIMEOUT_SECS` | HTTP timeout for model operations; default `8` seconds. |
| `POLYSCRIBE_MANIFEST_CACHE_FILENAME` | Manifest cache filename; default `hf_manifest_whisper_cpp.json`. |
| `POLYSCRIBE_WINDOW_TRACE` | Set to `1` to emit detailed transcription window diagnostics to stderr. |

The model-download cache and transcript cache are different locations. YouTube transcripts use `$XDG_CACHE_HOME/polyscribe/youtube/v4/`; there is no separate environment-variable override for that path.

## Network and local processing

- `transcribe` with the default `whisper` engine and `record` use local Whisper inference and do not contact remote services. `transcribe --engine voxtral-cloud` uploads the audio to the Mistral API; `--engine cloud` uploads it to the chosen provider (Mistral, or OpenRouter, which passes it on to the provider of the model). `record` needs PipeWire and `pw-record`; `transcribe` needs `ffmpeg` for media decoding.
- `youtube` contacts YouTube through `yt-dlp` to fetch metadata and audio. Local engines (the Voxtral wrapper, Whisper) then process the audio locally. `youtube --engine voxtral-cloud` (or an `auto` run with a configured `mistral_token` file) additionally uploads the downloaded audio to the Mistral API, `youtube --engine cloud` to the chosen provider; only the audio file is uploaded, never cookies, the URL, or metadata.
- `models add`, `update`, `search`, and the interactive downloader contact Hugging Face. Other model commands work on the local manifest and files.
- `plugins`, `completions`, and `man` have no built-in network activity. A plugin may make its own requests.

## stdout, stderr, and piping

Transcript/data output belongs on stdout; informational messages and errors belong on stderr. This permits shell redirection and piping without mixing most diagnostics into the data stream:

```bash
polyscribe transcribe --language en input.wav > transcript.json
polyscribe youtube 'https://youtu.be/VIDEO_ID' --format json > youtube-transcript.json
polyscribe record --json > live-transcript.jsonl
```

Use `2>errors.log` to capture stderr separately. YouTube always writes a short source summary to stderr after a successful transcript. `--quiet` and global `--json` reduce decorative logs but do not remove errors or that YouTube summary. For `record --json`, stdout is JSON Lines, with one finalized segment object per line. YouTube's JSON is one object with a `cues` array. `transcribe` stdout is a JSON transcript root with an `items` array. These schemas are not interchangeable.

## Current limitations

- YouTube captions are unsupported; `--captions-only` fails. `--prefer-manual` is deprecated and ignored; `--audio-only` is a no-op alias.
- YouTube HTTP 403/429 and other acquisition failures stop before transcription. No caption or network retry fallback is attempted.
- A configured Voxtral wrapper and Whisper fallback execute locally but are not sandboxed. Whisper inference runs in-process and cannot be forcibly stopped by the decoder timeout.
- File transcription requires `--language`; microphone recording and YouTube can use language detection.
- Automatic speaker diarization is not implemented.
- Linux x86_64 is the CI-tested platform. The workspace does not compile on Windows yet; macOS is not covered by CI. GPU runtime behavior is not verified by CI.
