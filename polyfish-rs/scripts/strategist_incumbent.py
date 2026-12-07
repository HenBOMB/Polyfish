"""Build frozen policy binaries with the checkout's engine in a private study directory."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

REVISION = "bd80f1a80e65e05852146df9bd718ff92ef9e085"
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "polyfish-rs"
    source.mkdir()
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copy2(ROOT / name, source / name)
    shutil.copytree(ROOT / "src", source / "src", ignore=shutil.ignore_patterns("strategist"))
    shutil.copytree(ROOT / "examples", source / "examples")
    # Keep the adapter's original revision tag and the complete incumbent policy.
    paths = ["src/ai/strategist", "src/ai/strategist_input.rs"]
    files = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", REVISION, "--", *paths],
                                    cwd=ROOT, text=True).splitlines()
    if "src/ai/strategist/mod.rs" not in files:
        raise ValueError("fetch the incumbent revision before building")
    for name in files:
        target = source / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(subprocess.check_output(["git", "show", f"{REVISION}:polyfish-rs/{name}"], cwd=ROOT))
    shutil.copy2(ROOT / "build.rs", source / "build.rs")
    subprocess.run(["cargo", "build", "--release", "--locked", "--no-default-features",
                    "--bin", "arena", "--bin", "self_play", "--target-dir", str(output / "target")],
                   cwd=source, check=True)
    manifest = {"policy": REVISION, "engine": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    for name in ("arena", "self_play"):
        exe = output / "target/release" / name
        manifest[name] = sha256(exe.read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
