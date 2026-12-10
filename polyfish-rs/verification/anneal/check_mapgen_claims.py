"""Check the mapgen claim links and emit the Anneal CI matrix as JSON."""

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path


ANNEAL = Path(__file__).resolve().parent
REPO = ANNEAL.parents[2]
SHEET = REPO / "Specifications/mapgen.md"
MAPGEN = REPO / "polyfish-rs/src/mapgen"
LINK = r"\[([^\[\]\n]+)\]\(([^()\s]+)\)"
BULLET = r"^(?:[-+*]|\d+[.)]) +"


@dataclass(frozen=True)
class Request:
    source: Path
    entry: str
    spec: Path
    proof: Path


def repo_file(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(REPO) or not resolved.is_file():
        raise ValueError(f"Expected a repository file at {path}")
    return resolved


def read_request(path: Path) -> Request:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        compilation = data["compilation"]
        source_root = path.parent / compilation["source_root"]
        source = repo_file(source_root / compilation["crate_root"])
        sources = {
            repo_file(source_root / name) for name in compilation["source_files"]
        }
        if source not in sources:
            raise ValueError("The compiled crate root must be listed in source_files")

        scope = data["scope"]
        roots = scope["roots"]
        if scope["kind"] != "selected_unit" or not isinstance(roots, list) or len(roots) != 1:
            raise ValueError("Expected a selected_unit scope with one Rust entry point")
        (entry,) = roots
        if not re.fullmatch(r"[A-Za-z_]\w*", entry):
            raise ValueError("Expected a Rust function name as the selected root")

        proof_root = path.parent / data["proof"]["source_root"]
        proof_sources = data["proof"]["sources"]
        files = []
        for module, role in [("Spec", "specification"), ("Proof", "proof")]:
            matching = [item for item in proof_sources if item["role"] == role]
            if len(matching) != 1 or matching[0]["module"] != module:
                raise ValueError(f"Expected one {module} module with role {role}")
            files.append(repo_file(proof_root / matching[0]["path"]))
        return Request(source, entry, *files)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise ValueError(f"{path.relative_to(REPO)}: {exc}") from exc


def claim_bullets() -> list[str]:
    sheet = SHEET.read_text(encoding="utf-8")
    sections = re.split(r"^## Verified claims[ \t]*$", sheet, flags=re.MULTILINE)
    if len(sections) != 2:
        raise ValueError("Expected one '## Verified claims' section")
    section = re.split(r"^#{1,2} +", sections[1], maxsplit=1, flags=re.MULTILINE)[0]
    section = section.strip()
    preamble, *bullets = re.split(BULLET, section, flags=re.MULTILINE)
    if preamble or not bullets:
        raise ValueError("The 'Verified claims' section must contain a bullet list")
    return bullets


def lean_source(path: Path) -> str:
    source = path.read_text(encoding="utf-8")
    return re.sub(r"/-.*?-/|--[^\n]*", "", source, flags=re.DOTALL)


def check_claim(bullet: str, requests: dict[Path, Request]) -> Path:
    links = re.findall(LINK, bullet)
    if len(links) != 4:
        raise ValueError("Expected links to the Rust entry, Lean property, proof and request")
    labels = [label for label, _ in links]
    source, spec, proof, request_path = (
        repo_file(SHEET.parent / path) for _, path in links
    )
    if request_path not in requests:
        raise ValueError("Request must be a mapgen request under verification/anneal")
    request = requests[request_path]
    if (source, spec, proof) != (request.source, request.spec, request.proof):
        raise ValueError(f"Rust and Lean links must match {request_path.relative_to(REPO)}")
    property_label = re.fullmatch(r"`Spec\.([A-Za-z_]\w*)`", labels[1])
    if (
        labels[0] != f"`{request.entry}`"
        or not property_label
        or labels[2:] != ["`Proof.verify`", "Request"]
    ):
        raise ValueError(
            "Use the Rust function name, Spec property, Proof.verify and Request as link labels"
        )

    entry_pattern = rf"^\s*(?:pub(?:\([^)]*\))?\s+)?fn\s+{request.entry}\s*\("
    if not re.search(entry_pattern, source.read_text(encoding="utf-8"), re.MULTILINE):
        raise ValueError(f"{source.relative_to(REPO)} does not declare {request.entry}")

    prop = property_label.group(1)
    spec_text = lean_source(spec)
    definition = r"^\s*(?:noncomputable\s+)?def\s+"
    declaration = rf"{definition}{prop}\s+\("
    binding = (
        rf"{definition}specs\s*:\s*Specs\s*:=\s*\{{[^{{}}]*"
        rf"\bproperty\s*:=\s*{prop}\s*\}}"
    )
    if not all(re.search(pattern, spec_text, re.MULTILINE) for pattern in (declaration, binding)):
        raise ValueError(f"Spec.{prop} must be declared and used as Spec.specs.property")

    proof_pattern = r"^public theorem verify\s*:\s*Expected\.claim\s*:="
    if not re.search(proof_pattern, lean_source(proof), re.MULTILINE):
        raise ValueError("Proof.verify must prove Anneal's Expected.claim")
    return request_path


def check_claims(requests: dict[Path, Request]) -> None:
    mapgen_requests = {
        path: request
        for path, request in requests.items()
        if request.source == MAPGEN.with_suffix(".rs") or request.source.is_relative_to(MAPGEN)
    }
    documented = set()
    for number, bullet in enumerate(claim_bullets(), start=1):
        try:
            path = check_claim(bullet, mapgen_requests)
            if path in documented:
                raise ValueError(f"Duplicate claim for {path.relative_to(REPO)}")
            documented.add(path)
        except ValueError as exc:
            raise ValueError(f"Verified claim {number}: {exc}") from exc
    missing = sorted(
        path.relative_to(REPO).as_posix() for path in mapgen_requests.keys() - documented
    )
    if missing:
        raise ValueError(f"Mapgen requests missing from the claim sheet: {', '.join(missing)}")


def matrix_entry(path: Path) -> dict[str, str]:
    pilot = path == ANNEAL / "request.json"
    name = "map-bounds" if pilot else path.parent.name
    return {
        "name": name,
        "request": path.relative_to(REPO).as_posix(),
        "receipt": "anneal-receipt" if pilot else f"anneal-{name}-receipt",
    }


def main() -> None:
    requests = {path: read_request(path) for path in sorted(ANNEAL.rglob("request.json"))}
    used_lean = {file for request in requests.values() for file in (request.spec, request.proof)}
    orphaned = sorted(
        path.relative_to(REPO).as_posix()
        for filename in ("Spec.lean", "Proof.lean")
        for path in ANNEAL.rglob(filename)
        if path not in used_lean
    )
    if orphaned:
        raise ValueError(f"Lean files missing from verification requests: {', '.join(orphaned)}")
    check_claims(requests)
    matrix = [matrix_entry(path) for path in requests]
    if len({item["name"] for item in matrix}) != len(matrix):
        raise ValueError("The Anneal matrix has duplicate proof names")
    print(json.dumps({"proof": matrix}, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"Mapgen verification bindings: {error}")
