from pathlib import Path

from mapgen_settlement_handoff_source import check_settlement_handoff_source


GENERATOR = Path("polyfish-rs/src/mapgen.rs")
WRAPPER = GENERATOR.parent / "mapgen/settlement_handoff.rs"
GATE = Path("polyfish-rs/verification/aeneas/geometry/verify_village_release.py")


class SettlementHandoffSourceTests:
    def test_settlement_handoff_rejects_extending_tiny_continents_override_to_drylands(self):
        self.assert_rejected(
            GENERATOR,
            '&& settings.map_type == MapType::Continents\n        && settings.tribes.len() == 2',
            '&& settings.map_type == MapType::Drylands\n        && settings.tribes.len() == 2',
            'Reviewed Drylands settlement handoff caller prefix changed',
        )

    def test_settlement_handoff_rejects_writes_before_wrapping_and_wrapper_rebinding(self):
        constructor = "    let mut village_map = settlement_handoff::SettlementHandoff::new("
        write_before = (
            "    let mut village_map = village_map;\n"
            "    if settings.map_type == MapType::Drylands && !capital_cells.is_empty() {\n"
            "        village_map[capital_cells[0] as usize] = 0;\n"
            "    }\n"
        )
        after_constructor = "    let mut fishing_capitals = Vec::new();"
        replace_wrapper = (
            "    if settings.map_type == MapType::Drylands && !capital_cells.is_empty() {\n"
            "        let mut modified_statuses = village_map.to_vec();\n"
            "        modified_statuses[capital_cells[0] as usize] = 0;\n"
            "        village_map = settlement_handoff::SettlementHandoff::new(\n"
            "            settings.map_type, settings.tribes.len(), settings.symmetric, modified_statuses,\n"
            "        );\n"
            "    }\n"
        )
        for boundary, added in ((constructor, write_before), (after_constructor, replace_wrapper)):
            with self.subTest(boundary=boundary):
                self.assert_rejected(GENERATOR, boundary, added + boundary,
                                     "Reviewed Drylands settlement handoff caller prefix changed")

    def test_settlement_handoff_rejects_redirected_module_and_added_mutable_access(self):
        self.assert_rejected(GENERATOR, "mod settlement_handoff;",
                             '#[path = "mapgen/other_handoff.rs"]\nmod settlement_handoff;',
                             "Reviewed Drylands settlement handoff module declarations changed")
        mutable_access = (
            "impl std::ops::DerefMut for SettlementHandoff {\n"
            "    fn deref_mut(&mut self) -> &mut Self::Target {\n"
            "        &mut self.statuses\n"
            "    }\n"
            "}\n"
        )
        self.assert_rejected(WRAPPER, "mod tests;\n", "mod tests;\n\n" + mutable_access,
                             "Reviewed Drylands settlement handoff wrapper changed")

    def test_settlement_handoff_binds_the_release_gate_and_leaves_later_passes_outside_span(self):
        self.assert_rejected(
            GATE, "    check_settlement_handoff_source(source_bytes[GENERATOR], source_bytes[HANDOFF])",
            "    pass", "Reviewed release village capture",
        )
        generator = (self.repo / GENERATOR).read_bytes()
        wrapper = (self.repo / WRAPPER).read_bytes()
        check_settlement_handoff_source(generator + b"\n// Later passes remain outside this check.\n", wrapper)
