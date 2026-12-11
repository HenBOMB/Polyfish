import re
from pathlib import Path


SPECIFICATION = Path("Specifications/mapgen.md")
PROPERTY = r"^\|\s*([0-9]+)\s*\|"
STATUS = r"\*\*(Verified|In progress|TODO)(?: \(([^*)]*)\))? — "
LEAN_LINK = r"(?:\]\(\s*|<|\]:\s*)[^\s)>]*\.lean(?=$|[\s)>#?])"
VERIFIED = {
    "capital-quadrants": (
        "**Verified — Capital region count decision.** The region-count helper returns "
        "2 regions per axis for 0–4 players, 3 for 5–9, and 4 for 10 or more. "
        "This does not prove where capitals are ultimately placed."
    ),
    "village-spacing": (
        "**Verified — Village spacing decision.** Given a Chebyshev distance, a "
        "capital blocks below 3; an ordinary village blocks below 3 normally and "
        "below 2 when spacing is relaxed. A candidate at the threshold is allowed. "
        "This proves the decision helper, not spacing on every generated board."
    ),
    "tile-rotation": (
        "**Verified — Rotation decision.** For square widths 1–30, the tile-rotation "
        "helper maps each valid index to its 180-degree counterpart and rotating twice "
        "restores the original index. This does not prove the generated map is symmetric."
    ),
}


def read_properties(text: str) -> list[tuple[str, str]]:
    preamble, *sections = re.split(r"^##[ \t]+[^\n]+$", text, flags=re.MULTILINE)
    if (re.search(PROPERTY, preamble, re.MULTILINE)
            or re.search(r"^[0-9]+[.)][ \t]+", preamble, re.MULTILINE)
            or re.search(STATUS, preamble)):
        raise ValueError("Mapgen specification properties must appear under section headings")
    properties = []
    for section in sections:
        lines = section.strip("\r\n").splitlines()
        if len(lines) < 3 or lines[:2] != [
            "| # | Specification | Status | Details and evidence |",
            "| --- | --- | --- | --- |",
        ]:
            raise ValueError("Mapgen specification sections must contain a property table")
        for line in lines[2:]:
            if r"\|" in line:
                raise ValueError("Mapgen specification tables must contain numbered property rows")
            match = re.fullmatch(r"\|\s*([0-9]+)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", line)
            if not match or not all(part.strip() for part in match.groups()):
                raise ValueError("Mapgen specification tables must contain numbered property rows")
            number, name, status, detail = match.groups()
            properties.append((number, " ".join(f"**{status} — {name}.** {detail}".split())))
    if not 1 <= len(properties) <= 20:
        raise ValueError("Mapgen specification must contain 1 to 20 numbered properties")
    return properties


def check_public_specification(repo: Path) -> None:
    text = (repo / SPECIFICATION).read_text(encoding="utf-8")
    reviewed = set()
    for proof, wording in VERIFIED.items():
        path = f"../polyfish-rs/verification/anneal/{proof}"
        reviewed.add(f"{wording} [Lean specification]({path}/Spec.lean) · [proof]({path}/Proof.lean)")
    for position, (number, property_text) in enumerate(read_properties(text), start=1):
        if number != str(position):
            raise ValueError("Mapgen specification properties must be numbered consecutively from 1")
        status = re.fullmatch(STATUS + r"[^*]+\*\* .+", property_text)
        if not status or len(re.findall(STATUS, property_text)) != 1:
            raise ValueError(f"Mapgen specification property {number} needs one explicit Verified, In progress, or TODO status")
        label, percentage = status.groups()
        if label == "In progress":
            if not re.fullmatch(r"[1-9][0-9]?%", percentage or ""):
                raise ValueError(f"Mapgen specification property {number} needs a progress percentage from 1% to 99%")
        elif percentage is not None:
            raise ValueError(f"Mapgen specification property {number} can only include a percentage with In progress")
        if label == "Verified":
            if property_text not in reviewed:
                raise ValueError(f"Mapgen specification property {number} needs unique reviewed wording and Lean links")
            reviewed.remove(property_text)
        elif re.search(LEAN_LINK, property_text, re.IGNORECASE):
            raise ValueError(f"Mapgen specification property {number} is {label} and cannot include Lean proof links")
    if reviewed:
        raise ValueError("Mapgen specification is missing a reviewed Verified property")
