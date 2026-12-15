// SPDX-License-Identifier: MIT

//! Offline end-to-end checks for the YouTube audio transcription flow.

#![cfg(unix)]

use std::ffi::OsStr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const URL: &str = "https://www.youtube.com/watch?v=dQw4w9WgXcQ";
const METADATA_WITH_CAPTIONS: &str = r#"{"id":"dQw4w9WgXcQ","title":"Fixture video","uploader":"Offline","duration":3,"subtitles":{"en":[{"ext":"vtt","url":"https://example.test/en.vtt","name":"English"}]},"automatic_captions":{"de":[{"ext":"vtt","url":"https://example.test/de.vtt"} ]}}"#;
const METADATA_FULL: &str = r#"{"id":"dQw4w9WgXcQ","title":"Full: \"Meta\" 🎉","uploader":"Uploader","channel":"Cool Channel","channel_url":"https://www.youtube.com/@cool","upload_date":"20240131","duration":83}"#;
const METADATA_MINIMAL: &str = r#"{"id":"dQw4w9WgXcQ"}"#;
const METADATA_FALLBACK: &str = r#"{"id":"dQw4w9WgXcQ","title":"Fallback","uploader":"Fallback Up","upload_date":"20241301","duration":"NA"}"#;
const METADATA_HOSTILE: &str = r#"{"id":"dQw4w9WgXcQ","title":"A: \"quoted\" \\ line\nnext 🎉","channel":"Ch\u0001x","channel_url":"https://example.test/c","upload_date":"20240229","duration":3.6}"#;
const METADATA_HOSTILE_NAME: &str = r#"{"id":"dQw4w9WgXcQ","title":"../etc/passwd\n💣","channel":"../../x","upload_date":"20240101"}"#;
const VOXTRAL_RESPONSE: &str = r#"{"protocol_version":1,"engine":"voxtral","model":"fake-model","language":"en","cues":[{"start_ms":0,"end_ms":1200,"text":"hello"}]}"#;

fn private_tempdir() -> tempfile::TempDir {
    let mut builder = tempfile::Builder::new();
    builder.permissions(std::fs::Permissions::from_mode(0o700));
    builder.tempdir().unwrap()
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_polyscribe")
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn quote(path: &Path) -> String {
    shell_quote(&path.to_string_lossy())
}

fn write_executable(path: &Path, contents: &str) {
    std::fs::write(path, contents).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
}

fn fake_downloader(root: &Path, metadata: &str, audio_failure: Option<&str>) -> (PathBuf, PathBuf) {
    let executable = root.join("fake-yt-dlp");
    let calls = root.join("yt-dlp-calls.log");
    let audio_action = if let Some(message) = audio_failure {
        format!("printf '%s\\n' {} >&2\nexit 1\n", shell_quote(message))
    } else {
        r#"
output=''
want_output=0
for arg do
  if [ "$want_output" -eq 1 ]; then
    output=$arg
    want_output=0
    continue
  fi
  if [ "$arg" = '--output' ]; then want_output=1; fi
done
case "$output" in
  *'.%(ext)s') audio_file="${output%.%(ext)s}.wav" ;;
  *) printf '%s\n' 'missing audio output template' >&2; exit 90 ;;
esac
printf '%s\n' 'fake audio data' > "$audio_file"
"#
        .to_string()
    };
    let script = r#"#!/bin/sh
set -eu
phase=audio
for arg do
  if [ "$arg" = '--dump-single-json' ]; then phase=metadata; fi
done
printf '%s' "$phase" >> @CALLS@
for arg do printf '\t%s' "$arg" >> @CALLS@; done
printf '\n' >> @CALLS@
if [ "$phase" = metadata ]; then
  printf '%s\n' @METADATA@
  exit 0
fi
@AUDIO_ACTION@
"#
    .replace("@CALLS@", &quote(&calls))
    .replace("@METADATA@", &shell_quote(metadata))
    .replace("@AUDIO_ACTION@", &audio_action);
    write_executable(&executable, &script);
    (executable, calls)
}

fn fake_voxtral(root: &Path, succeeds: bool) -> (PathBuf, PathBuf) {
    fake_voxtral_for(root, "fake-voxtral", succeeds, VOXTRAL_RESPONSE)
}

fn fake_voxtral_for(
    root: &Path,
    executable_name: &str,
    succeeds: bool,
    response: &str,
) -> (PathBuf, PathBuf) {
    let executable = root.join(executable_name);
    let calls = root.join("voxtral-calls.log");
    let action = if succeeds {
        format!(
            "printf '%s\\n' {}\nprintf '%s\\n' 'fake Voxtral diagnostic' >&2\n",
            shell_quote(response)
        )
    } else {
        "printf '%s\\n' 'fake Voxtral diagnostic before failure' >&2\nexit 23\n".to_string()
    };
    let script = r#"#!/bin/sh
set -eu
printf '%s' 'invoke' >> @CALLS@
for arg do printf '\t%s' "$arg" >> @CALLS@; done
printf '\n' >> @CALLS@
version=''
input=''
language=''
while [ $# -gt 0 ]; do
  case "$1" in
    --protocol-version)
      [ $# -ge 2 ] || exit 64
      version=$2
      shift 2
      ;;
    --input)
      [ $# -ge 2 ] || exit 64
      input=$2
      shift 2
      ;;
    --language)
      [ $# -ge 2 ] || exit 64
      language=$2
      shift 2
      ;;
    *) printf '%s\n' 'unexpected Voxtral argument' >&2; exit 64 ;;
  esac
done
if [ "$version" != '1' ] || [ -z "$input" ] || [ ! -s "$input" ]; then
  printf '%s\n' 'invalid Voxtral invocation or missing audio' >&2
  exit 65
fi
if [ -n "$language" ] && [ "$language" != 'en' ]; then
  printf '%s\n' 'unexpected language hint' >&2
  exit 66
fi
if IFS= read -r stdin_line; then
  printf '%s\n' 'Voxtral stdin was not closed' >&2
  exit 67
fi
@ACTION@
"#
    .replace("@CALLS@", &quote(&calls))
    .replace("@ACTION@", &action);
    write_executable(&executable, &script);
    (executable, calls)
}

fn run_with_voxtral(
    root: &Path,
    downloader: &Path,
    args: &[&str],
    voxtral: Option<&Path>,
) -> Output {
    run_with_voxtral_url(root, downloader, URL, args, voxtral)
}

fn youtube_command(
    root: &Path,
    downloader: &Path,
    url: &str,
    args: &[&str],
    voxtral: Option<&Path>,
) -> Command {
    let temp = root.join("tmp");
    std::fs::create_dir_all(&temp).unwrap();
    std::fs::set_permissions(&temp, std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut command = Command::new(bin());
    command
        .args(["youtube", url])
        .args(args)
        .current_dir(root)
        .env("POLYSCRIBE_YTDLP", downloader)
        .env("HOME", root)
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("TMPDIR", temp)
        .env_remove("POLYSCRIBE_CONFIG")
        .env_remove("POLYSCRIBE_VOXTRAL")
        .env_remove("POLYSCRIBE_MODELS_DIR")
        .env_remove("WHISPER_MODEL")
        // Never read the real Mistral credentials of this machine in a test.
        .env_remove("MISTRAL_API_KEY")
        .env_remove("POLYSCRIBE_MISTRAL_TOKEN_FILE")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("POLYSCRIBE_OPENROUTER_TOKEN_FILE")
        .env("POLYSCRIBE_NO_KEYRING", "1")
        .env_remove("POLYSCRIBE_CLOUD_OK");
    if let Some(voxtral) = voxtral {
        command.env("POLYSCRIBE_VOXTRAL", voxtral);
    }
    command
}

fn run_with_voxtral_url(
    root: &Path,
    downloader: &Path,
    url: &str,
    args: &[&str],
    voxtral: Option<&Path>,
) -> Output {
    youtube_command(root, downloader, url, args, voxtral)
        .output()
        .expect("launch polyscribe")
}

#[derive(Debug, PartialEq, Eq)]
struct ProcessCall {
    phase: String,
    args: Vec<String>,
}

fn log_records(path: &Path) -> Vec<Vec<String>> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|line| line.split('\t').map(ToString::to_string).collect())
        .collect()
}

fn downloader_calls(path: &Path) -> Vec<ProcessCall> {
    log_records(path)
        .into_iter()
        .filter_map(|mut record| {
            if record.is_empty() {
                return None;
            }
            Some(ProcessCall {
                phase: record.remove(0),
                args: record,
            })
        })
        .collect()
}

fn assert_no_caption_arguments(calls: &[ProcessCall]) {
    for call in calls {
        assert!(
            call.args.iter().all(|argument| !matches!(
                argument.as_str(),
                "--write-subs" | "--write-auto-subs" | "--sub-langs"
            )),
            "caption download arguments were requested: {call:?}"
        );
    }
}

#[test]
fn cookies_use_a_private_mutable_snapshot_and_a_separate_transcript_cache() {
    let root = private_tempdir();
    let (base, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);
    let original = root.path().join("original cookies.txt");
    let fixture =
        "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tfixture\tsynthetic-secret\n";
    std::fs::write(&original, fixture).unwrap();

    let warm = run_with_voxtral(root.path(), &base, &[], Some(&voxtral));
    assert!(warm.status.success());
    let cache_count = cache_json_count(root.path());
    for call in downloader_calls(&downloader_log) {
        assert!(!call.args.iter().any(|arg| arg == "--cookies"));
    }
    // Explicit selection must override even an unsafe default.
    let default = install_default_cookies(root.path());
    std::fs::set_permissions(default, std::fs::Permissions::from_mode(0o644)).unwrap();

    let wrapper = root.path().join("cookie-checking-downloader");
    write_executable(
        &wrapper,
        &format!(
            r#"#!/bin/sh
set -eu
cookies=''
phase=audio
want_cookie=0
for arg do
  if [ "$want_cookie" -eq 1 ]; then cookies=$arg; want_cookie=0; fi
  if [ "$arg" = '--cookies' ]; then want_cookie=1; fi
  if [ "$arg" = '--dump-single-json' ]; then phase=metadata; fi
done
[ -n "$cookies" ]
[ "$cookies" != {original} ]
[ "$(stat -c %a "$cookies")" = 600 ]
[ "$(stat -c %a "$(dirname "$cookies")")" = 700 ]
if [ "$phase" = metadata ]; then
  cmp "$cookies" {original}
  printf '\n# updated\n' >> "$cookies"
else
  [ "$(tail -n 1 "$cookies")" = '# updated' ]
fi
exec {base} "$@"
"#,
            original = quote(&original),
            base = quote(&base)
        ),
    );

    for _ in 0..2 {
        let result = run_with_voxtral(
            root.path(),
            &wrapper,
            &["--cookies", original.to_str().unwrap()],
            Some(&voxtral),
        );
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(!String::from_utf8_lossy(&result.stderr).contains("synthetic-secret"));
        assert_eq!(std::fs::read_to_string(&original).unwrap(), fixture);
        assert_eq!(cache_json_count(root.path()), cache_count + 2);
    }
    let calls = downloader_calls(&downloader_log);
    assert_eq!(calls.len(), 4);
    for pair in calls[2..].as_chunks::<2>().0 {
        let metadata_snapshot = argument_after(&pair[0], "--cookies");
        assert_eq!(metadata_snapshot, argument_after(&pair[1], "--cookies"));
        assert!(!Path::new(metadata_snapshot).exists());
        assert!(!Path::new(metadata_snapshot).parent().unwrap().exists());
    }
    let cached = run_with_voxtral(root.path(), &base, &["--no-cookies"], Some(&voxtral));
    assert!(cached.status.success());
    assert_eq!(cached.stdout, warm.stdout);
    assert_eq!(downloader_calls(&downloader_log).len(), 4);
    assert_eq!(log_records(&voxtral_log).len(), 2);
}

fn create_private_tree(root: &Path, relative: &Path) -> PathBuf {
    let mut current = root.to_path_buf();
    for component in relative.components() {
        current.push(component);
        if !current.exists() {
            std::fs::create_dir(&current).unwrap();
        }
        std::fs::set_permissions(&current, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    current
}

fn install_default_cookies(root: &Path) -> PathBuf {
    let directory = create_private_tree(root, Path::new("config/polyscribe/youtube"));
    let path = directory.join("cookies.txt");
    std::fs::write(
        &path,
        "# Netscape HTTP Cookie File\n# synthetic-default-cookie\n",
    )
    .unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    path
}

#[test]
fn default_cookies_are_discovered_before_cache_lookup_and_can_be_disabled() {
    let root = private_tempdir();
    let (downloader, log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);
    let anonymous = run_with_voxtral(root.path(), &downloader, &[], Some(&voxtral));
    assert!(anonymous.status.success());
    let count = cache_json_count(root.path());
    let original = install_default_cookies(root.path());
    let fixture = std::fs::read(&original).unwrap();
    for mode in [0o600, 0o400] {
        std::fs::set_permissions(&original, std::fs::Permissions::from_mode(mode)).unwrap();
        for format in ["txt", "srt", "json"] {
            let result = run_with_voxtral(
                root.path(),
                &downloader,
                &["--format", format],
                Some(&voxtral),
            );
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            if format != "txt" {
                assert!(
                    String::from_utf8_lossy(&result.stderr)
                        .contains("Using cached YouTube transcript")
                );
            }
        }
    }
    let calls = downloader_calls(&log);
    assert_eq!(
        calls.len(),
        6,
        "unchanged default cookies must reuse the authenticated cache"
    );
    for pair in calls[2..].as_chunks::<2>().0 {
        let snapshot = argument_after(&pair[0], "--cookies");
        assert_eq!(snapshot, argument_after(&pair[1], "--cookies"));
        assert_ne!(Path::new(snapshot), original);
        assert!(!Path::new(snapshot).exists());
    }
    assert_eq!(std::fs::read(&original).unwrap(), fixture);
    assert_eq!(cache_json_count(root.path()), count + 4);
    let explicit = run_with_voxtral(
        root.path(),
        &downloader,
        &["--cookies", original.to_str().unwrap()],
        Some(&voxtral),
    );
    assert!(explicit.status.success());
    assert!(String::from_utf8_lossy(&explicit.stderr).contains("Using cached YouTube transcript"));
    let opted_out = run_with_voxtral(root.path(), &downloader, &["--no-cookies"], Some(&voxtral));
    assert!(opted_out.status.success());
    assert_eq!(opted_out.stdout, anonymous.stdout);
    assert_eq!(downloader_calls(&log).len(), 6);
    assert_eq!(log_records(&voxtral_log).len(), 3);
}

#[test]
fn unsafe_default_cookies_fail_closed_but_opt_out_still_works() {
    for case in [
        "file_mode",
        "directory_mode",
        "app_mode",
        "empty",
        "oversized",
        "symlink",
        "dangling_symlink",
        "directory_symlink",
        "dangling_directory_symlink",
        "fifo",
    ] {
        let root = private_tempdir();
        let path = install_default_cookies(root.path());
        let directory = path.parent().unwrap();
        match case {
            "file_mode" => {
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap()
            }
            "directory_mode" => {
                std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o755)).unwrap()
            }
            "app_mode" => std::fs::set_permissions(
                directory.parent().unwrap(),
                std::fs::Permissions::from_mode(0o777),
            )
            .unwrap(),
            "empty" => std::fs::write(&path, "").unwrap(),
            "oversized" => std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(4 * 1024 * 1024 + 1)
                .unwrap(),
            "symlink" | "dangling_symlink" => {
                let target = root.path().join("elsewhere");
                std::fs::rename(&path, &target).unwrap();
                if case == "dangling_symlink" {
                    std::fs::remove_file(&target).unwrap();
                }
                std::os::unix::fs::symlink(target, &path).unwrap();
            }
            "directory_symlink" | "dangling_directory_symlink" => {
                let target = root.path().join("elsewhere");
                std::fs::rename(directory, &target).unwrap();
                if case == "dangling_directory_symlink" {
                    std::fs::remove_dir_all(&target).unwrap();
                }
                std::os::unix::fs::symlink(target, directory).unwrap();
            }
            "fifo" => {
                std::fs::remove_file(&path).unwrap();
                let name = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
                assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
            }
            _ => unreachable!(),
        }
        let (downloader, log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
        let result = run_with_voxtral(root.path(), &downloader, &[], None);
        assert!(!result.status.success(), "{case}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains("invalid_cookies"), "{case}: {stderr}");
        assert!(!stderr.contains("synthetic-default-cookie"));
        assert!(result.stdout.is_empty());
        assert!(downloader_calls(&log).is_empty(), "{case}");
        let (voxtral, _) = fake_voxtral(root.path(), true);
        let anonymous =
            run_with_voxtral(root.path(), &downloader, &["--no-cookies"], Some(&voxtral));
        assert!(anonymous.status.success(), "{case}");
        for call in downloader_calls(&log) {
            assert!(!call.args.iter().any(|arg| arg == "--cookies"));
        }
    }
}

#[test]
fn cookie_flags_conflict_before_any_downloader_invocation() {
    let root = private_tempdir();
    let (downloader, log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--cookies", "cookies.txt", "--no-cookies"],
        None,
    );
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("cannot be used with"));
    assert!(downloader_calls(&log).is_empty());
}

#[test]
fn missing_default_never_discovers_other_cookie_files() {
    for case in [
        "no_config",
        "no_youtube",
        "no_file",
        "wrong_name",
        "cwd_only",
    ] {
        let root = private_tempdir();
        if case == "no_youtube" {
            std::fs::create_dir_all(root.path().join("config/polyscribe")).unwrap();
        } else if case == "no_file" || case == "wrong_name" {
            let path = install_default_cookies(root.path());
            if case == "wrong_name" {
                std::fs::rename(&path, path.with_file_name("Cookies.txt")).unwrap();
            } else {
                std::fs::remove_file(&path).unwrap();
                std::fs::set_permissions(
                    path.parent().unwrap(),
                    std::fs::Permissions::from_mode(0o755),
                )
                .unwrap();
            }
        } else if case == "cwd_only" {
            std::fs::write(
                root.path().join("cookies.txt"),
                "# synthetic-unselected-cookie\n",
            )
            .unwrap();
        }
        let (downloader, log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
        let (voxtral, _) = fake_voxtral(root.path(), true);
        let result = run_with_voxtral(root.path(), &downloader, &[], Some(&voxtral));
        assert!(
            result.status.success(),
            "{case}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        for call in downloader_calls(&log) {
            assert!(!call.args.iter().any(|arg| arg == "--cookies"), "{case}");
        }
    }
}

#[test]
fn cookie_discovery_falls_back_to_home_for_unset_or_relative_xdg_config() {
    let root = private_tempdir();
    let path = install_default_cookies(root.path());
    let home_config = create_private_tree(root.path(), Path::new(".config/polyscribe"));
    std::fs::rename(path.parent().unwrap(), home_config.join("youtube")).unwrap();
    let (downloader, log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, _) = fake_voxtral(root.path(), true);
    for relative_xdg in [false, true] {
        let mut command = Command::new(bin());
        command
            .args(["youtube", URL])
            .current_dir(root.path())
            .env("HOME", root.path())
            .env("POLYSCRIBE_YTDLP", &downloader)
            .env("POLYSCRIBE_VOXTRAL", &voxtral)
            .env("XDG_CACHE_HOME", root.path().join("cache"))
            .env("XDG_DATA_HOME", root.path().join("data"))
            .env_remove("XDG_CONFIG_HOME");
        if relative_xdg {
            command.env("XDG_CONFIG_HOME", "relative-config");
        }
        let result = command.output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let calls = downloader_calls(&log);
    assert_eq!(calls.len(), 2);
    for call in calls {
        assert!(!Path::new(argument_after(&call, "--cookies")).exists());
    }
    assert_eq!(cache_json_count(root.path()), 2);
}

#[test]
fn authenticated_cache_invalidates_for_cookie_file_changes_and_refresh() {
    use sha2::Digest;
    let root = private_tempdir();
    let original = install_default_cookies(root.path());
    let original_bytes = std::fs::read(&original).unwrap();
    let (downloader, log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, _) = fake_voxtral(root.path(), true);
    let run = |path: &Path, refresh: bool| {
        let mut args = vec!["--cookies", path.to_str().unwrap()];
        if refresh {
            args.push("--refresh");
        }
        let result = run_with_voxtral(root.path(), &downloader, &args, Some(&voxtral));
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    run(&original, false);
    run(&original, false);
    assert_eq!(downloader_calls(&log).len(), 2);
    let other = root.path().join("other-cookies.txt");
    std::fs::write(&other, &original_bytes).unwrap();
    run(&other, false);
    assert_eq!(
        downloader_calls(&log).len(),
        4,
        "same contents in a different file must not share auth cache"
    );
    run(&original, false);
    assert_eq!(downloader_calls(&log).len(), 4);
    // Replacing the same pathname must invalidate even with identical bytes.
    std::fs::rename(&other, &original).unwrap();
    run(&original, false);
    assert_eq!(downloader_calls(&log).len(), 6);
    let rewritten = String::from_utf8(original_bytes.clone())
        .unwrap()
        .replace("default", "changed");
    assert_eq!(rewritten.len(), original_bytes.len());
    std::fs::write(&original, rewritten).unwrap();
    run(&original, false);
    assert_eq!(
        downloader_calls(&log).len(),
        8,
        "equal-length in-place changes must invalidate"
    );
    run(&original, false);
    assert_eq!(downloader_calls(&log).len(), 8);
    run(&original, true);
    assert_eq!(downloader_calls(&log).len(), 10);
    run(&original, false);
    assert_eq!(downloader_calls(&log).len(), 10);
    for entry in std::fs::read_dir(root.path().join("cache/polyscribe/youtube/v4")).unwrap() {
        let entry = entry.unwrap();
        let bytes = std::fs::read(entry.path()).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(!text.contains("synthetic-default-cookie"));
        assert!(!text.contains("synthetic-changed-cookie"));
        assert!(!text.contains(original.to_str().unwrap()));
        assert!(!text.contains(&hex::encode(sha2::Sha256::digest(&original_bytes))));
        assert_eq!(
            std::fs::metadata(entry.path())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
}

#[test]
fn invalid_cookie_files_fail_before_starting_the_downloader() {
    let root = private_tempdir();
    let (downloader, log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let empty = root.path().join("empty");
    std::fs::write(&empty, "").unwrap();
    let oversized = root.path().join("oversized");
    std::fs::File::create(&oversized)
        .unwrap()
        .set_len(4 * 1024 * 1024 + 1)
        .unwrap();
    let fifo = root.path().join("fifo");
    let fifo_name = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(fifo_name.as_ptr(), 0o600) }, 0);
    for file in [
        root.path().join("missing\u{1b}[31m"),
        empty,
        oversized,
        fifo,
        root.path().to_path_buf(),
    ] {
        let result = run_with_voxtral(
            root.path(),
            &downloader,
            &["--cookies", file.to_str().unwrap()],
            None,
        );
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains("invalid_cookies"), "{stderr}");
        assert!(!stderr.contains('\u{1b}'));
        assert!(result.stdout.is_empty());
    }
    assert!(downloader_calls(&log).is_empty());
}

#[test]
fn cookie_snapshots_are_removed_after_downloader_failures() {
    for phase in ["metadata", "audio"] {
        let root = private_tempdir();
        let original = root.path().join("cookies.txt");
        let fixture = "# Netscape HTTP Cookie File\n# synthetic-private-cookie\n";
        std::fs::write(&original, fixture).unwrap();
        let diagnostic =
            "Cookies file must be Netscape formatted, not JSON. synthetic-private-cookie\u{1b}[31m";
        let (base, log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, Some(diagnostic));
        let wrapper = root.path().join("failing-downloader");
        write_executable(
            &wrapper,
            &format!(
                "#!/bin/sh\n{} \"$@\"\nprintf '%s\\n' {} >&2\nexit 1\n",
                quote(&base),
                shell_quote(diagnostic)
            ),
        );
        let downloader = if phase == "metadata" { &wrapper } else { &base };
        let result = run_with_voxtral(
            root.path(),
            downloader,
            &["--cookies", original.to_str().unwrap()],
            None,
        );
        assert!(!result.status.success());
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains("invalid_cookies"), "{stderr}");
        assert!(!stderr.contains("synthetic-private-cookie"), "{stderr}");
        assert!(!stderr.contains('\u{1b}'));
        assert!(result.stdout.is_empty());
        let calls = downloader_calls(&log);
        assert_eq!(calls.len(), if phase == "metadata" { 1 } else { 2 });
        let snapshot = Path::new(argument_after(&calls[0], "--cookies"));
        assert!(!snapshot.exists());
        assert!(!snapshot.parent().unwrap().exists());
        assert_eq!(std::fs::read_to_string(original).unwrap(), fixture);
        assert_eq!(cache_json_count(root.path()), 0);
    }
}

fn argument_after<'a>(call: &'a ProcessCall, option: &str) -> &'a str {
    let index = call
        .args
        .iter()
        .position(|argument| argument == option)
        .unwrap_or_else(|| panic!("{option} missing from {call:?}"));
    call.args
        .get(index + 1)
        .unwrap_or_else(|| panic!("value for {option} missing from {call:?}"))
}

fn assert_metadata_then_audio(calls: &[ProcessCall]) -> PathBuf {
    assert_eq!(
        calls
            .iter()
            .map(|call| call.phase.as_str())
            .collect::<Vec<_>>(),
        ["metadata", "audio"]
    );
    assert_no_caption_arguments(calls);
    assert!(
        calls[0]
            .args
            .iter()
            .any(|argument| argument == "--dump-single-json")
    );
    assert!(
        calls[0]
            .args
            .iter()
            .any(|argument| argument == "--skip-download")
    );
    assert_eq!(argument_after(&calls[1], "--format"), "bestaudio/best");
    for option in ["--retries", "--fragment-retries", "--extractor-retries"] {
        assert_eq!(argument_after(&calls[0], option), "0");
        assert_eq!(argument_after(&calls[1], option), "0");
    }
    let template = PathBuf::from(argument_after(&calls[1], "--output"));
    assert_eq!(template.file_name(), Some(OsStr::new("audio.%(ext)s")));
    template.with_file_name("audio.wav")
}

fn voxtral_input_path(record: &[String], language: Option<&str>) -> PathBuf {
    assert_eq!(record.first().map(String::as_str), Some("invoke"));
    assert_eq!(
        record.get(1).map(String::as_str),
        Some("--protocol-version")
    );
    assert_eq!(record.get(2).map(String::as_str), Some("1"));
    assert_eq!(record.get(3).map(String::as_str), Some("--input"));
    let input = PathBuf::from(record.get(4).expect("Voxtral input path"));
    assert!(input.is_absolute(), "Voxtral input path must be absolute");
    if let Some(language) = language {
        assert_eq!(
            record.get(5..),
            Some(
                ["--language", language]
                    .into_iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .as_slice()
            )
        );
    } else {
        assert_eq!(record.len(), 5);
    }
    input
}

#[test]
fn default_and_audio_only_download_bestaudio_without_caption_requests() {
    for legacy_flag in [None, Some("--audio-only"), Some("--prefer-manual")] {
        let root = private_tempdir();
        let (downloader, downloader_log) =
            fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
        let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);
        let mut args = vec!["--language", "en", "--format", "txt"];
        if let Some(flag) = legacy_flag {
            args.push(flag);
        }

        let result = run_with_voxtral(root.path(), &downloader, &args, Some(&voxtral));
        assert!(
            result.status.success(),
            "audio mode failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );

        let calls = downloader_calls(&downloader_log);
        let audio_path = assert_metadata_then_audio(&calls);
        let voxtral_calls = log_records(&voxtral_log);
        assert_eq!(voxtral_calls.len(), 1);
        assert_eq!(
            voxtral_input_path(&voxtral_calls[0], Some("en")),
            audio_path
        );
        assert!(
            !audio_path.exists(),
            "temporary audio must be removed after exit"
        );
    }
}

#[test]
fn voxtral_success_emits_json_only_and_diagnostics_on_stderr() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    let result = run_with_voxtral_url(
        root.path(),
        &downloader,
        "https://youtu.be/dQw4w9WgXcQ",
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(
        result.status.success(),
        "Voxtral command failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let transcript: serde_json::Value = serde_json::from_slice(&result.stdout)
        .expect("stdout should contain only the JSON transcript");
    assert_eq!(transcript["source"], "local-voxtral");
    assert_eq!(transcript["source_url"], "https://youtu.be/dQw4w9WgXcQ");
    assert_eq!(transcript["video_id"], "dQw4w9WgXcQ");
    assert_eq!(transcript["title"], "Fixture video");
    assert_eq!(transcript["uploader"], "Offline");
    assert_eq!(transcript["duration_seconds"], 3.0);
    assert_eq!(transcript["engine"], "voxtral");
    assert_eq!(transcript["model"], "fake-model");
    assert_eq!(transcript["language"], "en");
    assert_eq!(transcript["requested_language"], "en");
    assert_eq!(transcript["cues"][0]["text"], "hello");
    assert_eq!(transcript["cues"][0]["start_ms"], 0);
    assert_eq!(transcript["cues"][0]["end_ms"], 1200);

    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("source: local-voxtral"), "stderr: {stderr}");
    let audio_path = assert_metadata_then_audio(&downloader_calls(&downloader_log));
    let voxtral_calls = log_records(&voxtral_log);
    assert_eq!(voxtral_calls.len(), 1);
    assert_eq!(
        voxtral_input_path(&voxtral_calls[0], Some("en")),
        audio_path
    );
    assert!(
        !audio_path.exists(),
        "temporary audio must be removed after exit"
    );
}

#[test]
fn cache_hit_reuses_transcript_across_formats_without_running_processes() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    let first = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "txt"],
        Some(&voxtral),
    );
    assert!(
        first.status.success(),
        "first run failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first_stdout = String::from_utf8_lossy(&first.stdout);
    assert!(
        first_stdout.starts_with("---\n"),
        "txt output starts with the frontmatter: {first_stdout}"
    );
    assert!(first_stdout.ends_with("hello\n"));
    let audio_path = assert_metadata_then_audio(&downloader_calls(&downloader_log));
    assert!(
        !audio_path.exists(),
        "temporary audio must be removed after exit"
    );

    let cached = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "srt"],
        Some(&voxtral),
    );
    assert!(
        cached.status.success(),
        "cached SRT run failed: {}",
        String::from_utf8_lossy(&cached.stderr)
    );
    assert!(String::from_utf8_lossy(&cached.stdout).contains("00:00:00,000 --> 00:00:01,200"));
    assert!(String::from_utf8_lossy(&cached.stdout).contains("hello"));

    let cached_json = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(
        cached_json.status.success(),
        "cached JSON run failed: {}",
        String::from_utf8_lossy(&cached_json.stderr)
    );
    let transcript: serde_json::Value = serde_json::from_slice(&cached_json.stdout).unwrap();
    assert_eq!(transcript["source"], "local-voxtral");
    assert_eq!(transcript["engine"], "voxtral");
    assert_eq!(transcript["cues"][0]["text"], "hello");
    assert_eq!(downloader_calls(&downloader_log).len(), 2);
    assert_eq!(log_records(&voxtral_log).len(), 1);
}

#[test]
fn replacing_voxtral_at_the_same_path_invalidates_its_cache_entry() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let first_response = VOXTRAL_RESPONSE.replace("fake-model", "model-aa");
    let (voxtral, voxtral_log) =
        fake_voxtral_for(root.path(), "fake-voxtral", true, &first_response);

    let first = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(first.status.success());
    let first_transcript: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(first_transcript["model"], "model-aa");

    let replacement_response = VOXTRAL_RESPONSE.replace("fake-model", "model-bb");
    let (replacement, _) = fake_voxtral_for(
        root.path(),
        "replacement-voxtral",
        true,
        &replacement_response,
    );
    std::fs::rename(replacement, &voxtral).unwrap();

    let second = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(
        second.status.success(),
        "replacement run failed: {}",
        String::from_utf8_lossy(&second.stderr)
    );
    let second_transcript: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(second_transcript["model"], "model-bb");
    assert_eq!(downloader_calls(&downloader_log).len(), 4);
    assert_eq!(log_records(&voxtral_log).len(), 2);
}

#[test]
fn configuration_change_during_voxtral_run_skips_cache_write() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let voxtral = root.path().join("fake-voxtral");
    let replacement = root.path().join("replacement-voxtral");
    let voxtral_log = root.path().join("voxtral-calls.log");
    let first_response = VOXTRAL_RESPONSE.replace("fake-model", "model-aa");
    let second_response = VOXTRAL_RESPONSE.replace("fake-model", "model-bb");
    let replacement_script = format!(
        "#!/bin/sh\nset -eu\nprintf '%s\\n' 'invoke' >> {}\nprintf '%s\\n' {}\n",
        quote(&voxtral_log),
        shell_quote(&second_response)
    );
    write_executable(&replacement, &replacement_script);
    let first_script = format!(
        "#!/bin/sh\nset -eu\nprintf '%s\\n' 'invoke' >> {}\nmv {} \"$0\"\nprintf '%s\\n' {}\n",
        quote(&voxtral_log),
        quote(&replacement),
        shell_quote(&first_response)
    );
    write_executable(&voxtral, &first_script);

    let first = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(
        first.status.success(),
        "changed-config run failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first_transcript: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(first_transcript["model"], "model-aa");
    assert_eq!(cache_json_count(root.path()), 0);

    let second = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(second.status.success());
    let second_transcript: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(second_transcript["model"], "model-bb");
    assert_eq!(cache_json_count(root.path()), 2);

    let cached = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "txt"],
        Some(&voxtral),
    );
    assert!(cached.status.success());
    assert_eq!(downloader_calls(&downloader_log).len(), 4);
    assert_eq!(log_records(&voxtral_log).len(), 2);
}

#[test]
fn restored_voxtral_symlink_change_skips_cache_write() {
    let root = private_tempdir();
    let (base_downloader, downloader_log) =
        fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let original_response = VOXTRAL_RESPONSE.replace("fake-model", "model-aa");
    let (original, voxtral_log) =
        fake_voxtral_for(root.path(), "original-voxtral", true, &original_response);
    let symlink = root.path().join("configured-voxtral");
    let saved_symlink = root.path().join("saved-voxtral-link");
    let attacker = root.path().join("replacement-voxtral");
    let marker = root.path().join("replacement-installed");
    std::os::unix::fs::symlink(&original, &symlink).unwrap();

    let attacker_response = VOXTRAL_RESPONSE.replace("fake-model", "model-bb");
    let attacker_script = format!(
        "#!/bin/sh\nset -eu\nprintf '%s\\n' 'invoke' >> {}\ninput=''\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in\n    --input) input=$2; shift 2 ;;\n    *) shift ;;\n  esac\ndone\n[ -s \"$input\" ]\nrm {}\nmv {} {}\nprintf '%s\\n' {}\n",
        quote(&voxtral_log),
        quote(&symlink),
        quote(&saved_symlink),
        quote(&symlink),
        shell_quote(&attacker_response)
    );
    write_executable(&attacker, &attacker_script);

    let swapping_downloader = root.path().join("swapping-yt-dlp");
    let swapping_script = format!(
        "#!/bin/sh\nset -eu\nphase=audio\nfor arg do\n  if [ \"$arg\" = '--dump-single-json' ]; then phase=metadata; fi\ndone\nif [ \"$phase\" = audio ] && [ ! -e {} ]; then\n  mv {} {}\n  ln -s {} {}\n  : > {}\nfi\nexec {} \"$@\"\n",
        quote(&marker),
        quote(&symlink),
        quote(&saved_symlink),
        quote(&attacker),
        quote(&symlink),
        quote(&marker),
        quote(&base_downloader)
    );
    write_executable(&swapping_downloader, &swapping_script);

    let first = run_with_voxtral(
        root.path(),
        &swapping_downloader,
        &["--language", "en", "--format", "json"],
        Some(&symlink),
    );
    assert!(
        first.status.success(),
        "symlink swap run failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first_transcript: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(first_transcript["model"], "model-bb");
    assert_eq!(cache_json_count(root.path()), 0);

    let second = run_with_voxtral(
        root.path(),
        &swapping_downloader,
        &["--language", "en", "--format", "json"],
        Some(&symlink),
    );
    assert!(second.status.success());
    let second_transcript: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(second_transcript["model"], "model-aa");
    assert_eq!(cache_json_count(root.path()), 2);

    let cached = run_with_voxtral(
        root.path(),
        &swapping_downloader,
        &["--language", "en", "--format", "txt"],
        Some(&symlink),
    );
    assert!(cached.status.success());
    assert_eq!(downloader_calls(&downloader_log).len(), 4);
    assert_eq!(log_records(&voxtral_log).len(), 2);
}

#[test]
fn restored_parent_symlink_change_skips_cache_write() {
    let root = private_tempdir();
    let (base_downloader, downloader_log) =
        fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let original_dir = root.path().join("original-bin");
    let replacement_dir = root.path().join("replacement-bin");
    std::fs::create_dir_all(&original_dir).unwrap();
    std::fs::create_dir_all(&replacement_dir).unwrap();
    let original_response = VOXTRAL_RESPONSE.replace("fake-model", "model-aa");
    let (_, voxtral_log) = fake_voxtral_for(&original_dir, "voxtral", true, &original_response);
    let replacement_response = VOXTRAL_RESPONSE.replace("fake-model", "model-bb");
    let configured_dir = root.path().join("current-bin");
    let saved_dir = root.path().join("saved-current-bin");
    let symlink_path = configured_dir.join("voxtral");
    let marker = root.path().join("parent-symlink-replaced");
    std::os::unix::fs::symlink(&original_dir, &configured_dir).unwrap();

    let swapping_downloader = root.path().join("swapping-parent-yt-dlp");
    let swapping_script = format!(
        "#!/bin/sh\nset -eu\nphase=audio\nfor arg do\n  if [ \"$arg\" = '--dump-single-json' ]; then phase=metadata; fi\ndone\nif [ \"$phase\" = audio ] && [ ! -e {} ]; then\n  mv {} {}\n  ln -s {} {}\n  : > {}\nfi\nexec {} \"$@\"\n",
        quote(&marker),
        quote(&configured_dir),
        quote(&saved_dir),
        quote(&replacement_dir),
        quote(&configured_dir),
        quote(&marker),
        quote(&base_downloader)
    );
    write_executable(&swapping_downloader, &swapping_script);

    let replacement_runner = replacement_dir.join("voxtral");
    let runner_script = format!(
        "#!/bin/sh\nset -eu\nprintf '%s\\n' 'invoke' >> {}\ninput=''\nwhile [ $# -gt 0 ]; do\n  case \"$1\" in\n    --input) input=$2; shift 2 ;;\n    *) shift ;;\n  esac\ndone\n[ -s \"$input\" ]\nrm {}\nmv {} {}\nprintf '%s\\n' {}\n",
        quote(&voxtral_log),
        quote(&configured_dir),
        quote(&saved_dir),
        quote(&configured_dir),
        shell_quote(&replacement_response)
    );
    write_executable(&replacement_runner, &runner_script);

    let first = run_with_voxtral(
        root.path(),
        &swapping_downloader,
        &["--language", "en", "--format", "json"],
        Some(&symlink_path),
    );
    assert!(
        first.status.success(),
        "parent symlink swap run failed: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first_transcript: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(first_transcript["model"], "model-bb");
    assert_eq!(cache_json_count(root.path()), 0);

    let second = run_with_voxtral(
        root.path(),
        &swapping_downloader,
        &["--language", "en", "--format", "json"],
        Some(&symlink_path),
    );
    assert!(second.status.success());
    let second_transcript: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(second_transcript["model"], "model-aa");
    assert_eq!(cache_json_count(root.path()), 2);

    let cached = run_with_voxtral(
        root.path(),
        &swapping_downloader,
        &["--language", "en", "--format", "txt"],
        Some(&symlink_path),
    );
    assert!(cached.status.success());
    assert_eq!(downloader_calls(&downloader_log).len(), 4);
    assert_eq!(log_records(&voxtral_log).len(), 2);
}

fn cache_json_count(root: &Path) -> usize {
    std::fs::read_dir(root.join("cache/polyscribe/youtube/v4"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension() == Some(OsStr::new("json")))
        .count()
}

#[test]
fn refresh_downloads_audio_and_runs_voxtral_again() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    for args in [
        vec!["--language", "en", "--format", "txt"],
        vec!["--language", "en", "--format", "txt", "--refresh"],
    ] {
        let result = run_with_voxtral(root.path(), &downloader, &args, Some(&voxtral));
        assert!(
            result.status.success(),
            "refresh flow failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }

    let calls = downloader_calls(&downloader_log);
    assert_eq!(
        calls
            .iter()
            .map(|call| call.phase.as_str())
            .collect::<Vec<_>>(),
        ["metadata", "audio", "metadata", "audio"]
    );
    assert_no_caption_arguments(&calls);
    for audio_call in calls.iter().filter(|call| call.phase == "audio") {
        assert_eq!(argument_after(audio_call, "--format"), "bestaudio/best");
        let template = PathBuf::from(argument_after(audio_call, "--output"));
        assert_eq!(template.file_name(), Some(OsStr::new("audio.%(ext)s")));
        assert!(!template.with_file_name("audio.wav").exists());
    }
    let voxtral_calls = log_records(&voxtral_log);
    assert_eq!(voxtral_calls.len(), 2);
    for call in &voxtral_calls {
        let audio_path = voxtral_input_path(call, Some("en"));
        assert!(
            !audio_path.exists(),
            "temporary audio must be removed after exit"
        );
    }
}

#[test]
fn captions_only_fails_before_any_process_invocation() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--captions-only"],
        Some(&voxtral),
    );
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    assert!(String::from_utf8_lossy(&result.stderr).contains("unsupported_mode"));
    assert!(downloader_calls(&downloader_log).is_empty());
    assert!(log_records(&voxtral_log).is_empty());
}

#[test]
fn audio_rate_limit_is_classified_before_voxtral_can_run() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(
        root.path(),
        METADATA_WITH_CAPTIONS,
        Some("ERROR: HTTP Error 429: Too Many Requests"),
    );
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en"],
        Some(&voxtral),
    );
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("rate_limited"), "stderr: {stderr}");
    assert!(!stderr.contains("audio_download"), "stderr: {stderr}");
    let calls = downloader_calls(&downloader_log);
    assert_eq!(
        calls
            .iter()
            .map(|call| call.phase.as_str())
            .collect::<Vec<_>>(),
        ["metadata", "audio"]
    );
    assert_no_caption_arguments(&calls);
    assert_eq!(argument_after(&calls[1], "--format"), "bestaudio/best");
    assert!(log_records(&voxtral_log).is_empty());
}

#[test]
fn voxtral_failure_tries_whisper_once_and_preserves_whisper_error_classification() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), false);

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en"],
        Some(&voxtral),
    );
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("Voxtral failed"), "stderr: {stderr}");
    assert!(
        stderr.contains("local Whisper fallback failed"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("no local Whisper model is available"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains("WHISPER_MODEL"), "stderr: {stderr}");
    assert!(!stderr.contains("audio_download"), "stderr: {stderr}");

    let calls = downloader_calls(&downloader_log);
    let audio_path = assert_metadata_then_audio(&calls);
    let voxtral_calls = log_records(&voxtral_log);
    assert_eq!(voxtral_calls.len(), 1, "Voxtral fallback must run once");
    assert_eq!(
        voxtral_input_path(&voxtral_calls[0], Some("en")),
        audio_path
    );
    assert!(
        !audio_path.exists(),
        "temporary audio must be removed after exit"
    );
}

#[test]
fn unconfigured_voxtral_tries_whisper_after_downloading_audio() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);

    let result = run_with_voxtral(root.path(), &downloader, &["--language", "en"], None);
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        !stderr.contains("Voxtral is not configured"),
        "stderr should not print misleading Voxtral message: {stderr}"
    );
    assert!(
        !stderr.contains("local Whisper fallback failed"),
        "stderr should not wrap whisper failure as Voxtral fallback: {stderr}"
    );
    assert!(
        stderr.contains("no local Whisper model is available"),
        "stderr: {stderr}"
    );
    let calls = downloader_calls(&downloader_log);
    let audio_path = assert_metadata_then_audio(&calls);
    assert!(
        !audio_path.exists(),
        "temporary audio must be removed after exit"
    );
}

#[test]
fn engine_whisper_keeps_the_wrapper_first_local_behavior() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    // Explicit --engine whisper behaves exactly like the default: the
    // configured wrapper transcribes, local Whisper is not attempted.
    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &[
            "--language",
            "en",
            "--engine",
            "whisper",
            "--format",
            "json",
        ],
        Some(&voxtral),
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let transcript: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(transcript["source"], "local-voxtral");
    assert_eq!(transcript["engine"], "voxtral");
    assert!(transcript["cues"][0].get("speaker").is_none());
    assert_eq!(log_records(&voxtral_log).len(), 1);
    assert_metadata_then_audio(&downloader_calls(&downloader_log));
}

#[test]
fn engine_voxtral_cloud_aborts_with_cloud_error_and_no_fallback() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    // A configured wrapper must be ignored on the explicit cloud engine.
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    // No Mistral key and no token file are set in this environment, so the
    // cloud backend fails before any network request.
    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &[
            "--language",
            "en",
            "--engine",
            "voxtral-cloud",
            "--voxtral-model",
            "test-model",
        ],
        Some(&voxtral),
    );
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("cloud"), "stderr: {stderr}");
    assert!(stderr.contains("No Mistral API key"), "stderr: {stderr}");
    assert!(
        !stderr.contains("local Whisper fallback"),
        "explicit voxtral-cloud must not fall back: {stderr}"
    );
    assert!(!stderr.contains("Voxtral failed"), "stderr: {stderr}");
    // The audio was downloaded, but neither the wrapper nor Whisper ran.
    assert_metadata_then_audio(&downloader_calls(&downloader_log));
    assert!(log_records(&voxtral_log).is_empty());
}

#[test]
fn engine_flag_is_part_of_the_youtube_cache_key_and_auto_without_token_file_stays_local() {
    let root = private_tempdir();
    let (downloader, _) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);
    let json_args = ["--language", "en", "--format", "json"];

    // Default engine: the local wrapper transcribes and the result is cached.
    let first = run_with_voxtral(root.path(), &downloader, &json_args, Some(&voxtral));
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert_eq!(log_records(&voxtral_log).len(), 1);
    let first_json: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(first_json["source"], "local-voxtral");

    // Same request again: cache hit, no new transcription.
    let cached = run_with_voxtral(root.path(), &downloader, &json_args, Some(&voxtral));
    assert!(cached.status.success());
    assert_eq!(log_records(&voxtral_log).len(), 1);

    // Explicit --engine whisper is the same request key as the default.
    let mut whisper_args = json_args.to_vec();
    whisper_args.extend(["--engine", "whisper"]);
    let explicit = run_with_voxtral(root.path(), &downloader, &whisper_args, Some(&voxtral));
    assert!(explicit.status.success());
    assert_eq!(
        log_records(&voxtral_log).len(),
        1,
        "whisper shares the default cache key"
    );

    // --engine auto without a token file runs the local path (no cloud
    // notice), but under its own request key: no reuse of the whisper entry.
    let mut auto_args = json_args.to_vec();
    auto_args.extend(["--engine", "auto"]);
    let auto = run_with_voxtral(root.path(), &downloader, &auto_args, Some(&voxtral));
    assert!(
        auto.status.success(),
        "{}",
        String::from_utf8_lossy(&auto.stderr)
    );
    assert_eq!(log_records(&voxtral_log).len(), 2);
    let auto_stderr = String::from_utf8_lossy(&auto.stderr);
    assert!(
        !auto_stderr.contains("Mistral cloud") && !auto_stderr.contains("token file"),
        "auto without a token file must stay local: {auto_stderr}"
    );
    let auto_json: serde_json::Value = serde_json::from_slice(&auto.stdout).unwrap();
    assert_eq!(auto_json["source"], "local-voxtral");
    assert_eq!(auto_json["cues"], first_json["cues"]);

    // The auto entry is cached under its own key as well.
    let auto_cached = run_with_voxtral(root.path(), &downloader, &auto_args, Some(&voxtral));
    assert!(auto_cached.status.success());
    assert_eq!(log_records(&voxtral_log).len(), 2);
}

#[test]
fn malformed_voxtral_output_falls_back_once_to_whisper() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let (voxtral, voxtral_log) =
        fake_voxtral_for(root.path(), "fake-voxtral", true, "not protocol json");

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en"],
        Some(&voxtral),
    );
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("valid protocol-v1 transcript"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("local Whisper fallback failed"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("no local Whisper model is available"),
        "stderr: {stderr}"
    );
    assert!(!stderr.contains("audio_download"), "stderr: {stderr}");
    assert_eq!(downloader_calls(&downloader_log).len(), 2);
    assert_eq!(log_records(&voxtral_log).len(), 1);
}

#[test]
fn unexpected_metadata_video_id_is_not_echoed_to_terminal() {
    let root = private_tempdir();
    let metadata = r#"{"id":"\u001b[31mnot-the-requested-video","title":"Fixture"}"#;
    let (downloader, downloader_log) = fake_downloader(root.path(), metadata, None);

    let result = run_with_voxtral(root.path(), &downloader, &[], None);
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("different video id"), "stderr: {stderr}");
    assert!(
        !stderr.contains('\u{1b}'),
        "terminal escape leaked to stderr"
    );
    assert_eq!(
        downloader_calls(&downloader_log)
            .iter()
            .map(|call| call.phase.as_str())
            .collect::<Vec<_>>(),
        ["metadata"]
    );
}

#[test]
fn youtube_bot_challenge_is_actionable_without_echoing_downloader_stderr() {
    for challenge in [
        "Sign in to confirm you’re not a bot",
        "Sign in to confirm you're not a bot",
    ] {
        for phase in ["metadata", "audio"] {
            let root = private_tempdir();
            let diagnostic = format!("ERROR: {challenge}. private-diagnostic\u{1b}[31m");
            let (downloader, _) =
                fake_downloader(root.path(), METADATA_WITH_CAPTIONS, Some(&diagnostic));
            if phase == "metadata" {
                write_executable(
                    &downloader,
                    &format!(
                        "#!/bin/sh\nprintf '%s\\n' {} >&2\nexit 1\n",
                        shell_quote(&diagnostic)
                    ),
                );
            }
            let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);
            let result = run_with_voxtral(root.path(), &downloader, &[], Some(&voxtral));
            assert!(!result.status.success());
            assert!(result.stdout.is_empty());
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(
                stderr.contains("authentication_required"),
                "{phase}: {stderr}"
            );
            assert!(
                stderr.contains("YouTube requires bot verification"),
                "{stderr}"
            );
            assert!(stderr.contains("--refresh"), "{stderr}");
            assert!(!stderr.contains("private-diagnostic"), "{stderr}");
            assert!(!stderr.contains('\u{1b}'), "{stderr}");
            assert!(log_records(&voxtral_log).is_empty());
        }
    }
}

fn frontmatter_field<'a>(head: &'a str, key: &str) -> Option<&'a str> {
    head.lines().find_map(|line| {
        line.trim_start()
            .strip_prefix(key)
            .and_then(|rest| rest.strip_prefix(": "))
    })
}

fn unquote_yaml(value: &str) -> String {
    assert!(value.starts_with('"') && value.ends_with('"'), "{value}");
    serde_json::from_str(value).expect("frontmatter scalars are JSON-compatible quoted strings")
}

#[test]
fn json_output_carries_full_video_metadata_and_transcribed_at() {
    let root = private_tempdir();
    let (downloader, _) = fake_downloader(root.path(), METADATA_FULL, None);
    let (voxtral, _) = fake_voxtral(root.path(), true);

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let transcript: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(transcript["source"], "local-voxtral");
    assert_eq!(transcript["source_url"], URL);
    assert_eq!(transcript["video_id"], "dQw4w9WgXcQ");
    assert_eq!(transcript["title"], "Full: \"Meta\" 🎉");
    assert_eq!(transcript["uploader"], "Uploader");
    assert_eq!(transcript["channel"], "Cool Channel");
    assert_eq!(transcript["channel_url"], "https://www.youtube.com/@cool");
    assert_eq!(transcript["upload_date"], "2024-01-31");
    assert_eq!(transcript["duration_seconds"], 83.0);
    assert_eq!(transcript["engine"], "voxtral");
    assert_eq!(transcript["model"], "fake-model");
    assert_eq!(transcript["language"], "en");
    assert_eq!(transcript["requested_language"], "en");
    let transcribed_at = transcript["transcribed_at"]
        .as_str()
        .expect("transcribed_at must be present");
    assert!(
        chrono::DateTime::parse_from_rfc3339(transcribed_at).is_ok(),
        "transcribed_at must be ISO-8601 with a timezone offset: {transcribed_at}"
    );
}

#[test]
fn channel_falls_back_to_uploader_and_invalid_upload_date_is_null() {
    let root = private_tempdir();
    let (downloader, _) = fake_downloader(root.path(), METADATA_FALLBACK, None);
    let (voxtral, _) = fake_voxtral(root.path(), true);

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let transcript: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(transcript["uploader"], "Fallback Up");
    assert_eq!(transcript["channel"], "Fallback Up");
    assert_eq!(transcript["channel_url"], serde_json::Value::Null);
    assert_eq!(transcript["upload_date"], serde_json::Value::Null);
    assert_eq!(transcript["duration_seconds"], serde_json::Value::Null);
}

#[test]
fn missing_metadata_fields_are_null_not_placeholders() {
    let root = private_tempdir();
    let (downloader, _) = fake_downloader(root.path(), METADATA_MINIMAL, None);
    let (voxtral, _) = fake_voxtral(root.path(), true);

    let json = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(json.status.success());
    let transcript: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    for field in [
        "title",
        "uploader",
        "channel",
        "channel_url",
        "upload_date",
        "duration_seconds",
    ] {
        assert_eq!(
            transcript[field],
            serde_json::Value::Null,
            "{field} must be null, not a placeholder"
        );
    }
    assert!(transcript["transcribed_at"].is_string());

    let txt = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "txt"],
        Some(&voxtral),
    );
    assert!(txt.status.success());
    let stdout = String::from_utf8_lossy(&txt.stdout);
    let (head, body) = stdout
        .split_once("\n---\n")
        .expect("txt output must contain a frontmatter block");
    assert!(head.starts_with("---\n"));
    assert_eq!(body, "hello\n");
    for field in ["title", "channel", "channel_url", "upload_date"] {
        assert_eq!(frontmatter_field(head, field), Some("null"), "{field}");
    }
    assert!(!head.contains("duration:"));
    assert!(!stdout.contains("NA"));
    assert!(!stdout.contains("unknown"));
}

#[test]
fn txt_frontmatter_quotes_hostile_metadata_safely() {
    let root = private_tempdir();
    let (downloader, _) = fake_downloader(root.path(), METADATA_HOSTILE, None);
    let (voxtral, _) = fake_voxtral(root.path(), true);

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "txt"],
        Some(&voxtral),
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let stdout = String::from_utf8_lossy(&result.stdout);
    let (head, body) = stdout
        .split_once("\n---\n")
        .expect("txt output must contain a frontmatter block");
    assert!(head.starts_with("---\n"));
    assert_eq!(body, "hello\n");

    // The hostile title stays on one quoted line and round-trips exactly.
    let title = frontmatter_field(head, "title").unwrap();
    assert_eq!(unquote_yaml(title), "A: \"quoted\" \\ line\nnext 🎉");
    assert!(head.contains("🎉"), "non-ASCII stays literal: {head}");
    assert!(!head.contains("line\nnext"), "raw newline leaked: {head}");

    // A control character in the channel is escaped, not emitted raw.
    let channel = frontmatter_field(head, "channel").unwrap();
    assert_eq!(unquote_yaml(channel), "Ch\u{1}x");
    assert!(channel.contains("\\u0001"));
    assert!(!head.chars().any(|c| c == '\u{1}'));

    assert_eq!(
        frontmatter_field(head, "upload_date"),
        Some("\"2024-02-29\"")
    );
    assert!(
        head.contains("\nduration: 4\n"),
        "duration rounds to whole seconds"
    );
    assert_eq!(
        frontmatter_field(head, "source"),
        Some("\"https://www.youtube.com/watch?v=dQw4w9WgXcQ\"")
    );
    assert_eq!(frontmatter_field(head, "video_id"), Some("\"dQw4w9WgXcQ\""));
    assert!(head.contains("transcription:\n  engine: \"voxtral\"\n  model: \"fake-model\""));
    assert!(frontmatter_field(head, "transcribed_at").is_some_and(|v| v.starts_with('"')));
}

#[test]
fn no_frontmatter_omits_frontmatter_and_srt_stays_plain() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_FULL, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    let plain = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "txt", "--no-frontmatter"],
        Some(&voxtral),
    );
    assert!(
        plain.status.success(),
        "{}",
        String::from_utf8_lossy(&plain.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&plain.stdout), "hello\n");

    let srt = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "srt"],
        Some(&voxtral),
    );
    assert!(srt.status.success());
    let srt_text = String::from_utf8_lossy(&srt.stdout);
    assert!(!srt_text.contains("---"), "srt never carries frontmatter");
    assert!(srt_text.contains("00:00:00,000 --> 00:00:01,200"));
    assert!(srt_text.contains("hello"));

    let with_frontmatter = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "txt"],
        Some(&voxtral),
    );
    assert!(with_frontmatter.status.success());
    let txt_text = String::from_utf8_lossy(&with_frontmatter.stdout);
    assert!(txt_text.starts_with("---\n"));
    assert!(txt_text.ends_with("hello\n"));

    assert_eq!(downloader_calls(&downloader_log).len(), 2);
    assert_eq!(log_records(&voxtral_log).len(), 1);
}

#[test]
fn cache_hit_keeps_the_original_transcribed_at() {
    let root = private_tempdir();
    let (downloader, downloader_log) = fake_downloader(root.path(), METADATA_FULL, None);
    let (voxtral, voxtral_log) = fake_voxtral(root.path(), true);

    let first = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(first.status.success());
    let first_json: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    let first_transcribed_at = first_json["transcribed_at"].as_str().unwrap().to_string();

    let second = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json"],
        Some(&voxtral),
    );
    assert!(second.status.success());
    let second_json: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(
        second_json["transcribed_at"].as_str().unwrap(),
        first_transcribed_at,
        "a cache hit must report the original transcription time"
    );

    let txt = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "txt"],
        Some(&voxtral),
    );
    assert!(txt.status.success());
    let stdout = String::from_utf8_lossy(&txt.stdout);
    let (head, _) = stdout.split_once("\n---\n").unwrap();
    assert_eq!(
        unquote_yaml(frontmatter_field(head, "transcribed_at").unwrap()),
        first_transcribed_at
    );

    assert_eq!(downloader_calls(&downloader_log).len(), 2);
    assert_eq!(log_records(&voxtral_log).len(), 1);
}

#[test]
fn output_directory_gets_the_canonical_file_name() {
    let root = private_tempdir();
    let (downloader, _) = fake_downloader(root.path(), METADATA_FULL, None);
    let (voxtral, _) = fake_voxtral(root.path(), true);
    let outdir = root.path().join("out");
    std::fs::create_dir(&outdir).unwrap();
    let out_arg = outdir.to_string_lossy().into_owned();

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "txt", "-o", &out_arg],
        Some(&voxtral),
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(result.stdout.is_empty());

    let entries = std::fs::read_dir(&outdir)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].file_name().to_string_lossy(),
        "2024-01-31_Cool_Channel_dQw4w9WgXcQ_full-meta.txt"
    );
    let content = std::fs::read_to_string(entries[0].path()).unwrap();
    assert!(content.starts_with("---\n"));
    assert!(content.ends_with("hello"));
}

#[test]
fn canonical_output_name_is_fs_safe_for_hostile_metadata() {
    let root = private_tempdir();
    let (downloader, _) = fake_downloader(root.path(), METADATA_HOSTILE_NAME, None);
    let (voxtral, _) = fake_voxtral(root.path(), true);
    let outdir = root.path().join("out");
    std::fs::create_dir(&outdir).unwrap();
    let out_arg = outdir.to_string_lossy().into_owned();

    let result = run_with_voxtral(
        root.path(),
        &downloader,
        &["--language", "en", "--format", "json", "-o", &out_arg],
        Some(&voxtral),
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );

    let entries = std::fs::read_dir(&outdir)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(entries.len(), 1);
    let name = entries[0].file_name().to_string_lossy().into_owned();
    assert_eq!(entries[0].path().parent(), Some(outdir.as_path()));
    assert!(name.starts_with("2024-01-01_"), "{name}");
    assert!(name.ends_with(".json"), "{name}");
    assert!(!name.contains('/'), "{name}");
    assert!(!name.contains(".."), "{name}");
    assert!(!name.chars().any(|c| c.is_control()), "{name}");
    assert!(name.len() <= 200, "{name}");
}

#[test]
fn config_toml_sets_defaults_and_cli_overrides_them() {
    let root = private_tempdir();
    let (downloader, _) = fake_downloader(root.path(), METADATA_WITH_CAPTIONS, None);
    let config_path = root.path().join("config.toml");
    std::fs::write(
        &config_path,
        "engine = \"voxtral-cloud\"\ngpu_backend = \"cpu\"\n",
    )
    .unwrap();

    // Without CLI override, config.toml selects voxtral-cloud (which fails without a token).
    let mut cmd = youtube_command(root.path(), &downloader, URL, &["--language", "en"], None);
    cmd.env("POLYSCRIBE_CONFIG", &config_path);
    let from_cfg = cmd.output().expect("launch polyscribe");
    assert!(!from_cfg.status.success());
    let stderr_cfg = String::from_utf8_lossy(&from_cfg.stderr);
    assert!(
        stderr_cfg.contains("Mistral cloud"),
        "expected voxtral-cloud from config.toml, got: {stderr_cfg}"
    );

    // Explicit --engine whisper overrides config.toml and hits the local whisper path.
    let mut cmd_override = youtube_command(
        root.path(),
        &downloader,
        URL,
        &[
            "--language",
            "en",
            "--engine",
            "whisper",
            "--gpu-backend",
            "cpu",
        ],
        None,
    );
    cmd_override.env("POLYSCRIBE_CONFIG", &config_path);
    let overridden = cmd_override.output().expect("launch polyscribe");
    assert!(!overridden.status.success());
    let stderr_overridden = String::from_utf8_lossy(&overridden.stderr);
    assert!(
        stderr_overridden.contains("no local Whisper model is available"),
        "expected CLI --engine whisper to override config.toml, got: {stderr_overridden}"
    );
}
