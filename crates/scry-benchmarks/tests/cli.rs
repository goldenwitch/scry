//! End-to-end validation through the benchmark CLI boundary.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn benchmark_cli_exposes_stable_modes_and_checks_memory_artifact()
-> Result<(), Box<dyn std::error::Error>> {
    let help = Command::new(env!("CARGO_BIN_EXE_scry-benchmarks"))
        .arg("--help")
        .output()?;
    assert!(help.status.success());
    let help_text = String::from_utf8(help.stdout)?;
    assert!(help_text.contains("--add-only"));
    assert!(help_text.contains("--scale"));
    assert!(help_text.contains("--memory"));
    assert!(help_text.contains("--memory-output PATH"));
    assert!(help_text.contains("--memory-check PATH"));

    let cache = env::var_os("SCRY_MODEL_CACHE")
        .map_or_else(|| env::temp_dir().join("scry-model-cache"), PathBuf::from);
    let scale = Command::new(env!("CARGO_BIN_EXE_scry-benchmarks"))
        .args(["--cache"])
        .arg(&cache)
        .arg("--scale")
        .output()?;
    assert!(scale.status.success());
    let scale_text = String::from_utf8(scale.stdout)?;
    assert!(scale_text.contains("scale=large-single-origin-v1"));
    assert!(scale_text.contains("passage_microbatch_size=32"));
    assert!(scale_text.contains("max_observed_resident_bytes="));
    #[cfg(windows)]
    assert!(scale_text.contains("resident_metric=working_set_bytes"));
    #[cfg(not(windows))]
    assert!(scale_text.contains("resident_metric=resident_set_bytes"));

    let artifact = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("memory-v1.json");
    let before = fs::read(&artifact)?;
    let checked = Command::new(env!("CARGO_BIN_EXE_scry-benchmarks"))
        .args(["--cache"])
        .arg(&cache)
        .args(["--memory-check"])
        .arg(&artifact)
        .output()?;
    assert!(checked.status.success());
    let checked_text = String::from_utf8(checked.stdout)?;
    assert!(checked_text.contains("memory baseline matches"));
    assert_eq!(fs::read(&artifact)?, before);
    Ok(())
}

/// A custom memory artifact path whose parent directories do not exist yet is
/// created, and the artifact written there is the committed reference.
#[test]
fn memory_output_creates_missing_parent_directories() -> Result<(), Box<dyn std::error::Error>> {
    let cache = env::var_os("SCRY_MODEL_CACHE")
        .map_or_else(|| env::temp_dir().join("scry-model-cache"), PathBuf::from);
    let root = env::temp_dir().join(format!(
        "scry-benchmarks-memory-output-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let output = root
        .join("new-directory")
        .join("nested")
        .join("memory.json");
    assert!(!root.exists());

    let written = Command::new(env!("CARGO_BIN_EXE_scry-benchmarks"))
        .args(["--cache"])
        .arg(&cache)
        .args(["--memory-output"])
        .arg(&output)
        .output()?;
    assert!(
        written.status.success(),
        "{}",
        String::from_utf8_lossy(&written.stderr)
    );
    assert!(String::from_utf8(written.stdout)?.contains("wrote"));

    let reference = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("memory-v1.json");
    assert_eq!(
        fs::read_to_string(&output)?.replace("\r\n", "\n"),
        fs::read_to_string(&reference)?.replace("\r\n", "\n")
    );
    fs::remove_dir_all(&root)?;
    Ok(())
}
