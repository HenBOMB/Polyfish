use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(frozen_strategist)");
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_STRATEGIST_STUDY").is_none() {
        return;
    }
    // Compile the exact pre-upgrade policy in the same engine for paired studies only.
    let tree = "bd80f1a80e65e05852146df9bd718ff92ef9e085:polyfish-rs/src/ai/strategist";
    let Ok(list) = Command::new("git")
        .args(["ls-tree", "--full-tree", "--name-only", tree])
        .output()
    else {
        return;
    };
    if !list.status.success() {
        println!(
            "cargo:warning=Frozen Strategist unavailable. Fetch the baseline commit and rebuild to compare revisions."
        );
        return;
    }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("incumbent");
    fs::create_dir_all(&dir).unwrap();
    for file in String::from_utf8(list.stdout)
        .unwrap()
        .lines()
        .filter(|f| f.ends_with(".rs"))
    {
        let output = Command::new("git")
            .args(["show", &format!("{tree}/{file}")])
            .output()
            .unwrap();
        assert!(output.status.success(), "cannot read incumbent {file}");
        fs::write(dir.join(file), output.stdout).unwrap();
    }
    fs::write(
        dir.join("include.rs"),
        format!("#[path = {:?}] pub mod incumbent;", dir.join("mod.rs")),
    )
    .unwrap();
    println!("cargo:rustc-cfg=frozen_strategist");
}
