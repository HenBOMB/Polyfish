import ast
import re
from pathlib import Path


AENEAS_SCOPE = (
    "The initial village candidate coverage, integer RNG, floating range, binary32 draw, binary32 resource rolls, "
    "resource preparation and modeled choices, "
    "board initialization, "
    "structure materialization traversal, modeled structure insertion, final structure-field frame, stored tile keys, "
    "fairness, trimming, and ruin tile field frames, "
    "captured resource chooser wiring, dense tile storage, "
    "captured late-feature sequencing, "
    "settlement resource loop ordering and modeled carry, "
    "concrete settlement resource bridge and carry, "
    "captured post-settlement continuation, "
    "captured preservation through primary trimming, "
    "modeled structure lookup, capital sampling, "
    "structure tag classification, quadrant candidate scoring, Drylands settlement handoff, "
    "combined village preservation, "
    "settlement visit scheduling, early resource preservation, late village preservation, two-player quadrant selection, "
    "Drylands duel capital initialization, "
    "quadrant score filtering, capital writes, "
    "and post-terrain village release claims apply "
    "to the pinned Cargo release configuration on x86-64 Linux. "
    "The other Aeneas claims apply to the pinned Cargo development configuration on x86-64 Linux. "
    "Deployed binaries require separate verification."
)
ANNEAL_SCOPE = (
    "Anneal checks standalone `selected_unit` requests. Each compiles one Rust 2024 source file "
    "as a library for `x86_64-unknown-linux-gnu` with overflow checks disabled by default. "
    "The receipts apply to those standalone captures and record the compiler settings and assumptions."
)
ANNEAL_COMPILATION_FIELDS = {
    "source_root", "crate_root", "crate_name", "edition", "target", "source_files",
}

PROFILE_SWITCH = re.compile(r"(?<![\w-])--(?:release|profile|rustc-arg)(?:[\s=:]|$)")
PROFILE_ENVIRONMENT = re.compile(r"\b(?:RUSTFLAGS|CARGO_ENCODED_RUSTFLAGS|CARGO_PROFILE_[A-Z0-9_]+)\b")
TARGET_ENVIRONMENT = re.compile(r"\b(?:RUSTC(?:_(?:WORKSPACE_)?WRAPPER)?"
                                r"|CARGO_BUILD_(?:TARGET|RUSTFLAGS|RUSTC(?:_(?:WORKSPACE_)?WRAPPER)?)"
                                r"|CARGO_TARGET_[A-Z0-9_]+)\b")
DEV_BUILD_OUTPUT_SETTINGS = {"CARGO_PROFILE_DEV_DEBUG", "CARGO_PROFILE_DEV_INCREMENTAL"}


def check_scope_text(sheet: str) -> None:
    scope = re.search(r"^## Scope and verification\n(.*?)(?=^## |\Z)", sheet, re.MULTILINE | re.DOTALL)
    if scope is None:
        raise ValueError("The claim sheet must state the Aeneas and Anneal compilation scopes")
    paragraphs = [" ".join(paragraph.split()) for paragraph in scope[1].split("\n\n")]
    for label, expected in (("Aeneas", AENEAS_SCOPE), ("Anneal", ANNEAL_SCOPE)):
        if paragraphs.count(expected) != 1:
            raise ValueError(f"{label} compilation scope differs from the reviewed wording")


def check_anneal_compilation(request: dict) -> None:
    compilation = request["compilation"]
    if (
        request.get("schema_version") != 1
        or compilation.keys() != ANNEAL_COMPILATION_FIELDS
        or compilation["edition"] != "2024"
        or compilation["source_files"] != [compilation["crate_root"]]
    ):
        raise ValueError("Expected the standalone Rust 2024 Anneal compilation with default flags and one source")


def check_aeneas_development_profile(workflow: Path, setup: Path, capture_scripts: tuple[Path, ...]) -> None:
    for path in (workflow, setup):
        source = path.read_text(encoding="utf-8")
        if (set(PROFILE_ENVIRONMENT.findall(source)) - DEV_BUILD_OUTPUT_SETTINGS
                or set(TARGET_ENVIRONMENT.findall(source)) - {"CARGO_TARGET_DIR"}):
            raise ValueError("The Aeneas workflow must keep the documented Cargo development configuration")
    for path in capture_scripts:
        try:
            script = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            raise ValueError(f"Could not inspect Cargo profile selection in {path.name}") from exc
        options = [node.value for node in ast.walk(script) if isinstance(node, ast.Constant)
                   and isinstance(node.value, str)]
        options.extend(node.arg for node in ast.walk(script) if isinstance(node, ast.keyword) and node.arg)
        if any(PROFILE_SWITCH.search(option) for option in options) or any(
            set(PROFILE_ENVIRONMENT.findall(option)) - DEV_BUILD_OUTPUT_SETTINGS for option in options
        ):
            raise ValueError(f"{path.name} must keep the documented Cargo development configuration")
