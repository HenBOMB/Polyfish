import re
import textwrap
from pathlib import Path

from check_mapgen_claims import BULLET, LINK


SOFT_BREAK = r"(?:[ \t]+|[ \t]*\n[ \t]*)"
SHEET = Path("Specifications/mapgen.md")


def wrapped_pattern(fragment):
    parts = re.split(r"([ \t\n]+)", fragment)
    pattern = [re.escape(part) for part in parts]
    for index in range(1, len(parts), 2):
        if parts[index - 1] and parts[index + 1] and parts[index].count("\n") < 2:
            pattern[index] = SOFT_BREAK
    return re.compile("".join(pattern))


def verified_claim_span(content, reference):
    section = re.search(r"^## Verified claims[ \t]*$", content, re.MULTILINE)
    if not section:
        raise AssertionError("Expected the verified claims section")
    start = section.end()
    heading = re.compile(r"^#{1,2} +", re.MULTILINE).search(content, start)
    end = heading.start() if heading else len(content)
    bullets = [match.start() for match in re.compile(BULLET, re.MULTILINE).finditer(content, start, end)]
    pattern = wrapped_pattern(reference)
    matches = [(left, right) for left, right in zip(bullets, bullets[1:] + [end])
               if pattern.search(content, left, right)]
    if len(matches) != 1:
        raise AssertionError(f"Expected one verified claim for {reference!r}, found {len(matches)}")
    return matches[0]


def mutate_sheet(content, original, replacement, *, claim=None):
    start, end = verified_claim_span(content, claim) if claim else (0, len(content))
    matches = list(wrapped_pattern(original).finditer(content, start, end))
    if len(matches) != 1:
        raise AssertionError(f"Expected one match for {original!r} in {claim or 'the claim sheet'}, found {len(matches)}")
    match, = matches
    return content[:match.start()] + replacement + content[match.end():]


class ClaimMutationTests:
    def assert_rejected(self, path, original, replacement, diagnostic, *, claim=None):
        file = self.repo / path
        content = file.read_text(encoding="utf-8")
        if path == SHEET:
            mutated = mutate_sheet(content, original, replacement, claim=claim)
        else:
            self.assertIn(original, content)
            mutated = content.replace(original, replacement, 1)
        file.write_text(mutated, encoding="utf-8")
        try:
            result = self.run_checker()
        finally:
            file.write_text(content, encoding="utf-8")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(diagnostic, result.stderr)

    def test_repeated_scope_phrases_require_unique_claim_selection(self):
        sheet = "## Verified claims\n\n- A valid\n  state. [First](first)\n\n- A valid state. [Second](second)\n"
        with self.assertRaisesRegex(AssertionError, "found 2"):
            mutate_sheet(sheet, "A valid state.", "Any state.")
        changed = mutate_sheet(sheet, "A valid state.", "Any state.", claim="[First](first)")
        self.assertIn("- Any state. [First](first)", changed)
        self.assertIn("- A valid state. [Second](second)", changed)
        with self.assertRaisesRegex(AssertionError, "found 0"):
            mutate_sheet(sheet, "state. [First](first) - A valid state.", "All states.")

    def test_reflow_preserves_binding_and_still_rejects_claim_mutations(self):
        sheet = self.repo / SHEET
        original = sheet.read_text(encoding="utf-8")
        reference = "[`EarlyResourceCarry.run`]("
        start, end = verified_claim_span(original, reference)
        bullet = original[start:end]
        first_link = re.search(LINK, bullet).start()
        prose = textwrap.fill(" ".join(bullet[:first_link].split()), width=48, subsequent_indent="  ",
                              break_long_words=False, break_on_hyphens=False)
        reflowed_bullet = prose + "\n  " + bullet[first_link:]
        self.assertNotEqual(bullet, reflowed_bullet)
        sheet.write_text(original[:start] + reflowed_bullet + original[end:], encoding="utf-8")
        try:
            result = self.run_checker()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assert_rejected(SHEET, "must equal the row-major list",
                                 "may be any list", "reviewed wording", claim=reference)
            self.assert_rejected(SHEET, "`EarlyResourceCarry.phase_carry`",
                                 "`EarlyResourceCarry.run`", "must link its captured writers", claim=reference)
            self.assert_rejected(SHEET, reflowed_bullet, "",
                                 "Reviewed wording must match the verified claims", claim=reference)
        finally:
            sheet.write_text(original, encoding="utf-8")
