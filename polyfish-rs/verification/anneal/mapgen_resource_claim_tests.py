from pathlib import Path

from check_mapgen_claims import PROOF_LEDGER as SHEET

SOURCE = Path('polyfish-rs/src')
GEOMETRY = Path('polyfish-rs/verification/aeneas/geometry')
RANGE_SAMPLING = GEOMETRY.parent / 'range_sampling'
RESOURCE_SQUARE_PROOF = GEOMETRY / 'CapitalResourceSquaresProof.lean'
RESOURCE_VISIT_PROOF = GEOMETRY / 'ResourceVisitProof.lean'
OUTER_VILLAGE_GATE = GEOMETRY / 'verify_village_placement.py'
WORKFLOW_COMPLETION = Path('polyfish-rs/verification/anneal/mapgen_aeneas_completion.py')


class ResourceClaimTests:
    def test_requires_hosted_settlement_order_recapture(self):
        gate = GEOMETRY / 'verify_village_release.py'
        for removed in (
            '        loop_env = check_settlement_resource_loop(args, commit, source_bytes[SETTLEMENT_LOOP], env, chooser_env, scratch)\n',
            "        lean_env = capture_settlement_resource_loop(args, mutant, dest, env, chooser_env)\n",
            "'wrapping_sub slot',",
        ):
            with self.subTest(removed=removed):
                self.assert_rejected(gate, removed, '', 'Reviewed release village capture')

    def test_requires_hosted_settlement_count_recapture(self):
        gate = GEOMETRY / 'verify_village_release.py'
        for removed in (
            '        bridge_env = check_settlement_resource_bridge(args, commit, source_bytes, env, loop_env, scratch)\n',
            '        lean_env = capture_settlement_resource_bridge(args, mutant, dest, env, loop_env)\n',
            "'0#usize',",
        ):
            with self.subTest(removed=removed):
                self.assert_rejected(gate, removed, '', 'Reviewed release village capture')

    def test_requires_hosted_chooser_flag_recapture_and_plan_rejection(self):
        gate = GEOMETRY / 'verify_village_release.py'
        for removed in (
            '        chooser_env = check_chooser_wiring(args, commit, source_bytes[CHOOSER], env, roll_env, scratch)\n',
            "        lean_env = capture_chooser_wiring(args, mutant, dest, env, roll_env, stdlib)\n",
            "'⊢ inner = countWhen primary (toStr \"fruit\"',",
        ):
            with self.subTest(removed=removed):
                self.assert_rejected(gate, removed, '', 'Reviewed release village capture')

    def test_rejects_broader_captured_resource_chooser_claims(self):
        claim = '[`ResourceChooserWiring.choose_wiring`]('
        for old, new in (
            ('the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features',
             'every target and feature combination'),
            ('width 1 through 30, an in-bounds center, and a tile slice of length width squared',
             'any width, center, and tile slice'),
            ('present tile tag to have byte length at most `usize::MAX` and assumes successful site-vector allocation.',
             'present tile tag to be arbitrary and handles unsuccessful site-vector allocation.'),
            ('the corresponding tag bytes equal the supplied primary tag.', 'the corresponding tags are case-insensitively equal.'),
            ('The release gate recaptures a mutation that uses the inner flag alone for fruit and requires the exact plan theorem '
             'to reject it.', 'The gate accepts the inner flag alone for fruit.'),
            ('Mountain uses its uncapped threshold and retains the supplied count.', 'Mountain uses the counted resource cap.'),
            ('with unchanged RNG and count.', 'after consuming one RNG draw.'),
            ('Starting with valid RNG', 'Starting with any RNG state'),
            ('a count at most `max(3, count)`', 'a count at most 3 for every initial count'),
            ('The preparation followed by one chooser call', 'The complete generator resource visit sequence'),
            ('the transitive `str::to_owned` implementation in `alloc/src/str.rs` and the UTF-8 view in `core/src/str/converts.rs`.',
             'a verified proof of the complete Rust string implementation.'),
            ('Owned-tag conversion assumes successful string allocation.', 'Owned-tag conversion succeeds even on allocation failure.'),
            ('the checksum-pinned Lean binary64 and binary32 models and the standard-library `f32::from_bits` semantics.',
             'a verified proof of all floating-point behavior on every target.'),
            ('Separate proof obligations cover reachability through the generator\'s enclosing control flow,',
             'The proof establishes generator reachability through all enclosing control flow, including a false guard.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'captured resource chooser wiring,', '', 'Aeneas compilation scope')

    def test_rejects_unbound_captured_resource_chooser_evidence(self):
        proof = GEOMETRY / 'ResourceChooserWiringProof.lean'
        for path, old, new, diagnostic in (
            (SHEET, '`ResourceChooserWiring.choose_wiring`', '`ResourceChooserWiring.runPlan`',
             'resource chooser claim must link its production helpers, wiring proof, validator and release gate'),
            (proof, '#print axioms choose_wiring', '',
             'Every resource chooser wiring theorem must have exactly one Lean axiom audit'),
            (proof, 'result.2.2.val ≤ 9', 'result.2.2.val ≤ 10', 'Reviewed resource chooser wiring dependency changed'),
            (GEOMETRY / 'ResourceWiringPrimitives.lean', 'String.fromUTF8? ⟨', 'some "village" -- ⟨',
             'Reviewed resource chooser wiring dependency changed'),
            (GEOMETRY / 'render_chooser_wiring.py', "'alloc/src/string.rs': '3c1c", "'alloc/src/string.rs': '4c1c",
             'Reviewed resource chooser wiring dependency changed'),
            (Path('polyfish-rs/verification/anneal/mapgen_resource_chooser_source.py'),
             'calls.count(CHOOSER_CALLS) != 1:', 'False:', 'Reviewed resource chooser wiring dependency changed'),
            (Path('.github/workflows/aeneas-geometry.yml'),
             '            ${{ runner.temp }}/aeneas-village-release-evidence/*/*.llbc\n', '',
             'resource chooser release artifact must include its capture, models and logs'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_resource_choice_claims(self):
        claim = '[`PreparedField.draw_carry`]('
        for old, new in (
            ('the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features',
             'all Cargo release and development configurations'),
            ('the local validators and translators.', 'a translation proved for all Rust programs.'),
            ('standard-library bit reinterpretation semantics of the pinned sysroot `core::f32::from_bits` declaration',
             'fully proved binary32 conversion'),
            ('With a valid input RNG state', 'With any input RNG state'),
            ('evidence from the same commit, run, and attempt.', 'evidence from any successful run.'),
            ('takes a supplied probability', 'proves the caller supplies the typed forest, mountain or water probability'),
            ('the Field composition requires a farm tag of `crop` or `spores`',
             'the Field composition accepts every string as a farm tag'),
            ('bounds the returned count by `max(3, count)`', 'bounds the returned count by 3 for every initial count'),
            ('the RNG state of one `internal_sample` call', 'the RNG state of zero or more `internal_sample` calls'),
            ('a matcher that succeeds and returns the specified predicate for every input tag',
             'any matcher, including one that fails'),
            ('a width from 1 through 30', 'any signed board width'),
            ('successful allocation of the site vector', 'any vector allocation result'),
            ('The generator link binds helper call sites by source shape.',
             'The proof covers every generator invocation and verifies its callback result.'),
            ('conversion to owned strings, and the resulting board.', 'the initial capture already proves the final board.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'resource preparation and modeled choices, board initialization,',
                             'board initialization,', 'Aeneas compilation scope')

    def test_rejects_unbound_resource_choice_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`PreparedField.draw_carry`', '`PreparedField.draw`',
             'resource choice claim must link its source, model proofs, translator and release gates'),
            (SOURCE / 'mapgen/resource_chooser.rs', 'resource_probability::chance(ResourceType::Fruit, tribe, inner)',
             'resource_probability::chance(ResourceType::Game, tribe, inner)', 'production resource chooser wiring changed'),
            (SOURCE / 'mapgen/resource_preparation.rs', 'count += matches(&map[index].above) as usize;',
             'count += 1;', 'Reviewed resource choice dependency changed'),
            (RANGE_SAMPLING / 'render_resource_probability.py', 'Float32.Model.ofBits (UInt32.ofNat bits.val)',
             'Float32.Model.ofBits 0', 'Reviewed resource choice dependency changed'),
            (RANGE_SAMPLING / 'ResourceSampleProof.lean', '#print axioms next_float_nonnegative_finite', '',
             'Every resource choice theorem must have exactly one Lean axiom audit'),
            (RANGE_SAMPLING / 'ResourceChoiceProof.lean', 'result.1.2.toNat ≤ max 3 count.toNat',
             'result.1.2.toNat ≤ 999', 'Reviewed resource choice dependency changed'),
            (GEOMETRY / 'PreparedFieldProof.lean', 'result.1.2.toNat ≤ 9',
             'result.1.2.toNat ≤ 10', 'Reviewed resource choice dependency changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_requires_next_float_before_release_resource_choice_gate(self):
        workflow = Path('.github/workflows/aeneas-geometry.yml')
        text = (self.repo / workflow).read_text(encoding='utf-8')
        draw_start = text.index('      - name: Verify the production release biome RNG draw\n')
        village_start = text.index('      - name: Verify the release post-terrain village phase\n', draw_start)
        village_end = text.index('      - name:', village_start + len('      - name:'))
        self.assert_rejected(workflow, text[draw_start:village_end],
                             text[village_start:village_end] + text[draw_start:village_start],
                             'resource choice release gate requires the preceding same-job next_float gate')

    def test_requires_hosted_resource_probability_mutations_and_artifacts(self):
        gate = GEOMETRY / 'verify_village_release.py'
        for removed in (
            '        check_choice_mutations(args, commit, source_bytes, env, scratch)\n',
            "b'f32::from_bits(base) + f32::from_bits(multiplier)', PROBABILITY_ERROR",
            "b'const PRIMARY_RESOURCE_CAP: usize = 4;', CAP_CONSTANT_ERROR",
        ):
            with self.subTest(removed=removed):
                self.assert_rejected(gate, removed, '', 'Reviewed release village capture')
        workflow = Path('.github/workflows/aeneas-geometry.yml')
        for artifact in ('resource-rolls/probability-capture.json', 'resource-rolls/probability/ResourceProbability.llbc',
                         'resource-rolls/probability/charon.log'):
            with self.subTest(artifact=artifact):
                self.assert_rejected(
                    workflow, f'            ${{{{ runner.temp }}}}/aeneas-village-release-evidence/{artifact}\n',
                    '', 'release village artifact must include the resource probability capture and provenance',
                )

    def test_rejects_broader_binary32_resource_roll_claims(self):
        claim = '[`ResourceRoll.field_exact`]('
        for old, new in (
            ('In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features,',
             'In every Cargo build,'),
            ('`Init.Data.Float.Model` library for IEEE binary32 ordered less-than and round-to-nearest, ties-to-even addition,'
             ' with canonical NaN in the model.', 'a binary64 model that accepts all NaN bit patterns unchanged.'),
            ('the local LLBC validator and translator.', 'a translation proved correct for every Rust program.'),
            ('and the exact instruction snapshot check rejects a counter increment of two.',
             'and the checker permits any counter increment.'),
            ('the sample is strictly below the fruit threshold.', 'the sample is at or below the fruit threshold.'),
            ('With `count.toNat + 1 < 2^64`,', 'With any initial count,'),
            ('given a nonnegative finite sample.', 'for every signed or non-finite sample.'),
            ('each true count flag requires its corresponding input threshold to equal positive zero.',
             'an input threshold may remain positive after reaching the cap.'),
            ('The Field cap theorem also requires the fruit threshold to be positive zero or the modeled binary32 product '
             'of `0.06f32` or `0.18f32` with one of `0.1f32`, `0.5f32`, `1.0f32`, `1.5f32`, or `2.0f32`.',
             'The Field cap theorem accepts any fruit threshold.'),
            ('Separate proof obligations cover the actual chooser and its preparation, probability lookup and multiplication, '
             'composition with the captured `next_float`, the real cap and count inputs, and conversion of borrowed tags to '
             'owned strings.', 'The whole production chooser and owned string conversion are checked.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'binary32 draw, binary32 resource rolls,',
                             'binary32 draw,', 'Aeneas compilation scope')

    def test_rejects_unbound_binary32_resource_roll_evidence(self):
        proof = RANGE_SAMPLING / 'ResourceRollProof.lean'
        for path, old, new, diagnostic in (
            (SHEET, '`ResourceRoll.field_primary_cap`', '`ResourceRoll.field_capped`',
             'resource roll claim must link the helpers, proofs, instruction validator and release gate'),
            (SOURCE / 'mapgen/resource_chooser.rs', 'resource_rolls::field(', 'resource_rolls::single(',
             'production resource chooser wiring changed'),
            (SOURCE / 'mapgen/resource_rolls.rs', 'if sample < fruit {',
             'if sample <= fruit {', 'Reviewed resource roll source changed'),
            (RANGE_SAMPLING / 'ResourceRolls.llbc.txt', '_8 = move _9 < move _10',
             '_8 = move _9 <= move _10', 'Reviewed resource roll capture or translation changed'),
            (RANGE_SAMPLING / 'render_resource_rolls.py', 'sample.lt (fruit.add farm)',
             'sample.lt (fruit.sub farm)', 'Reviewed resource roll capture or translation changed'),
            (Path('.github/actions/setup-aeneas/action.yml'),
             '2b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb',
             '3b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb',
             'Reviewed resource roll toolchain setup changed'),
            (proof, '#print axioms field_primary_cap', '',
             'Every resource roll theorem must have exactly one Lean axiom audit'),
            (proof, 'hfruit : fruit ∈ fruitThresholds', 'hfruit : fruit ∈ []', 'Reviewed resource roll proof changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_requires_the_reviewed_settlement_handoff(self):
        release_gate = GEOMETRY / 'verify_village_release.py'
        for path, old, new, diagnostic in (
            (SOURCE / 'mapgen.rs',
             'let mut village_map = settlement_handoff::SettlementHandoff::new(\n        settings.map_type,',
             'let mut village_map = settlement_handoff::SettlementHandoff::new(\n        MapType::Lakes,',
             'production village selection loop'),
            (release_gate, "compile_proof(args, baseline, lean_env, 'SettlementHandoffProof', HANDOFF_THEOREMS)",
             'pass', 'Reviewed release village capture'),
            (release_gate, '        check_handoff_mutations(args, commit, source_bytes, env, dependencies, scratch)\n',
             '', 'Reviewed release village capture'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_settlement_handoff_claims(self):
        claim = '[`DrylandsSettlementHandoff.handoff_after_marks`]('
        for old, new in (
            ('In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with default features,',
             'In every Cargo build,'),
            ('the captured `SettlementHandoff` constructor for Drylands', 'the captured `SettlementHandoff` for every map kind'),
            ('that handoff unchanged for every index and status.', 'that handoff unchanged except for status-2 entries.'),
            ('returns no mutable borrow, and its backward model retains the same handoff.',
             'returns a mutable slice whose writes are ignored.'),
            ('settlement vector and yields exactly the callback result.', 'settlement vector and always returns successfully.'),
            ('If the vector is the one returned by the checked Drylands duel initializer,',
             'For every supplied vector,'),
            ('statement covers the supplied vector and carries the initializer\'s own premises.',
             'statement holds when the generator enters any earlier phase.'),
            ('cover reaching the dispatcher with that vector in the generator, executing terrain and biome logic, '
             'what the actual placement callback returns, and the final board.',
             'end at initialization because every final board is verified.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'Drylands settlement handoff, combined village preservation,',
                             'combined village preservation,', 'Aeneas compilation scope')

    def test_rejects_unbound_settlement_handoff_evidence(self):
        proof = GEOMETRY / 'SettlementHandoffProof.lean'
        for path, old, new, diagnostic in (
            (SHEET, '`DrylandsSettlementHandoff.handoff_after_marks`', '`DrylandsSettlementHandoff.marks_keep_statuses`',
             'settlement handoff claim must link the initializer, handoff, proofs and release gate'),
            (SHEET, '[Release settlement handoff Aeneas gate]', '[Development settlement handoff Aeneas gate]',
             'Geometry claim must link to the Aeneas gate and CI workflow'),
            (proof, '#print axioms water_cannot_borrow', '',
             'Every settlement handoff theorem must have exactly one Lean axiom audit'),
            (proof, '= inst.call_once place statuses := by', '= ok statuses := by',
             'Reviewed settlement handoff proof changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_settlement_schedule_claims(self):
        claim = '[`EarlyResourceSchedule.phase_carry`]('
        for old, new in (
            ('In the pinned Cargo release configuration on `x86_64-unknown-linux-gnu` with\n'
             '  default features, the captured `settlement_centers::collect`',
             'In pinned Cargo development and release, the captured `settlement_centers::collect`'),
            ('from 0 through 900 and a settlement status slice of that length.',
             'from 0 through `i32::MAX` and any settlement status slice.'),
            ('each index with strictly positive status once, in row-major order.',
             'each index with nonnegative status once, in an arbitrary order.'),
            ('collector takes no RNG.', 'collector consumes one RNG draw.'),
            ('collector on the settlement slice of a checked\n  `BoardVillagePlacement.phaseResult`',
             'collector on any settlement slice'),
            ('chooser must succeed and retain the incoming RNG for every current tile slice\n'
             '  of that length, in-bounds center, and valid RNG state.', 'chooser may change the RNG.'),
            ('assumes successful allocation. Separate proof obligations cover generator\n'
             '  dispatch and its placement inputs and resource RNG, the correspondence of\n'
             '  its job lists and capital markers, its chooser preparation and callbacks,\n'
             '  later writes, and final board materialization and lookup.',
             'supports allocation failure. The proof covers the generator and final board.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'settlement visit scheduling, early resource preservation,',
                             'early resource preservation,', 'Aeneas compilation scope')

    def test_rejects_unbound_settlement_schedule_evidence(self):
        claim = '[Release settlement schedule Aeneas gate]('
        for path, old, new, diagnostic in (
            (SHEET, '`SettlementCenters.collect_exact`', '`SettlementCenters.collect`',
             'settlement schedule claim must link its source, proofs and release gate'),
            (SOURCE / 'mapgen/settlement_resources.rs', 'settlement_centers::collect(tile_count, settlements)',
             'settlement_centers::collect(tile_count - 1, settlements)', 'collector and visit-loop call site'),
            (SOURCE / 'mapgen/settlement_resources.rs', 'visit_center(map, centers[slot], width, rng);',
             'visit_center(map, centers[centers.len() - 1 - slot], width, rng);', 'collector and visit-loop call site'),
            (SOURCE / 'mapgen/settlement_centers.rs', 'settlements[index as usize] > 0',
             'settlements[index as usize] > 1', 'Reviewed settlement schedule source changed'),
            (SOURCE / 'mapgen/village_placement.rs', 'candidates.push(index);',
             'candidates.insert(0, index);', 'Reviewed settlement schedule source changed'),
            (GEOMETRY / 'InitialCandidatesProof.lean', 'let stateInv (state : Candidates × I32)',
             'let stateInv (state : Candidates × (I32))', 'Reviewed settlement schedule collector proof dependency changed'),
            (GEOMETRY / 'SettlementCentersProof.lean', '#print axioms collect_exact', '',
             'Every settlement schedule theorem must have exactly one Lean axiom audit'),
            (GEOMETRY / 'EarlyResourceSchedule.lean', 'prep => rngOf prep = state', 'prep => True',
             'Reviewed settlement schedule proof changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic, claim=claim if path == SHEET else None)

    def test_rejects_broader_village_preservation_claims(self):
        claim = '[`VillagePreservation.run`]('
        build_scope = ('In the pinned Cargo development and release configurations on x86-64 Linux,\n'
                       '  with default features, `VillagePreservation.run`')
        for old, new in (
            (build_scope, 'In every Cargo build, `VillagePreservation.run`'),
            (build_scope, 'In Cargo release only, `VillagePreservation.run`'),
            ('one capture of the board and writer\n'
             '  helpers, with separately checked RNG models from the same profile.',
             'one capture of the board, writer, and RNG helpers.'),
            ("use the profile's checked `next_index`", 'use the development `next_index` in both profiles'),
            ("the profile's checked\n  `next_range(0, tile_count)`", 'the release `next_range(0, tile_count)` in both profiles'),
            ('writers receive the updated tiles and RNG, and the same placement result\'s\n'
             '  output settlement slice.', 'writers receive any settlement slice and restart the RNG.'),
            ('lists are supplied. Visit centers must equal the row-major list of positions\n'
             '  with positive status in the placement output.', 'lists are derived from the generator.'),
            ('be in bounds. Every fairness and trim center must have status 2 in the\n'
             '  placement input settlement slice.', 'be in bounds. Status 1 in the output is sufficient.'),
            ('length, in-bounds center, and valid RNG state. For every valid chooser state,\n'
             '  both inner flags, and every terrain, the chooser must successfully return an\n'
             '  optional string tag and leave a valid RNG state.',
             'length and in-bounds center. The chooser can return an invalid RNG state.'),
            ('The ruin and starfish tag callbacks must successfully\n'
             '  return strings for the supplied states, and at version 114 and above the\n'
             '  lighthouse callback must return the supplied tag.', 'Late tag callbacks can fail.'),
            ('sequence completes in the Lean model, whose vector operations assume\n'
             '  successful allocation.', 'The production sequence completes regardless of allocation failure.'),
            ('generator dispatch and the actual job lists, capital markers, arguments and\n'
             '  callbacks, and final board materialization and lookup.',
             'generator dispatch. The final board always preserves each village.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'combined village preservation,\nsettlement visit scheduling,',
                             'settlement visit scheduling,', 'Aeneas compilation scope')

    def test_rejects_unbound_village_preservation_evidence(self):
        proof = GEOMETRY / 'VillagePreservationProof.lean'
        proof_link = f'  [`VillagePreservation.preserves_selected`](../{proof.as_posix()}) ·\n'
        release_gate = '  [Release village Aeneas gate](../polyfish-rs/verification/aeneas/geometry/verify_village_release.py) ·\n'
        dev_gate = f'  [Village placement Aeneas gate](../{OUTER_VILLAGE_GATE.as_posix()}) ·\n'
        self.assert_rejected(SHEET, proof_link + release_gate, proof_link, 'draw and both gates')
        self.assert_rejected(SHEET, proof_link + release_gate + dev_gate, proof_link + release_gate,
                             'Geometry claim must link to the Aeneas gate and CI workflow')
        for path, old, new, diagnostic in (
            (SHEET, '`VillagePreservation.preserves_selected`', '`VillagePreservation.run`',
             'village preservation claim must link the placement result'),
            (SHEET, '  [`VillagePreservation.run`](../polyfish-rs/verification/aeneas/geometry/VillagePreservationProof.lean) ·',
             '  [`VillagePreservation.run`](../polyfish-rs/verification/aeneas/geometry/AsymmetricTailProof.lean) ·',
             'village preservation claim must link the placement result'),
            (proof, 'afterResources phaseOutput.2.1 width', 'afterResources (Slice.from [] (by simp)) width',
             'Reviewed village preservation composition proof changed'),
            (proof, '#print axioms preserves_selected', '',
             'Every village preservation theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'VillagePreservationProof', VILLAGE_PRESERVATION_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, '        status_mutation.mkdir()', '        return',
             'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_early_resource_claims(self):
        claim = '[`EarlyResourceCarry.run`]('
        for old, new in (
            ('In the pinned Cargo development and release configurations on\n'
             '  `x86_64-unknown-linux-gnu` with default features,\n'
             '  `EarlyResourceCarry.run`', 'In every Cargo build, `EarlyResourceCarry.run`'),
            ('of starting resource, settlement visit, fairness, and primary trim jobs in\n  that order.',
             'of fairness, settlement visit, starting resource, and primary trim jobs in that order.'),
            ('helper, and those four resource writers together and checks the sequence\n  against that capture.',
             'helper, and the complete generator and checks every generator phase.'),
            ('The supplied visit centers must equal the row-major\n'
             '  list of positions with positive status in that placement output.',
             'The supplied visit centers may be any list of board indices.'),
            ('and passes\n  the updated chooser state from the first visit to the second.',
             'and reuses the initial chooser state for both visits.'),
            ('Preparing the\n  chooser must succeed and retain the incoming\n'
             '  RNG for every current tile slice of that length, in-bounds center, and valid\n  RNG state.',
             'Preparing the chooser may fail or change the incoming RNG.'),
            ('For every valid chooser state, both inner flags and every terrain,\n'
             '  the chooser must successfully return an optional string tag and leave a valid\n  RNG state.',
             'An inner visit may leave an invalid RNG state.'),
            ('checked `next_index` from the same configuration', 'checked development `next_index` in both configurations'),
            ('center must have status 2 in the placement input settlement slice.',
             'center may have any positive status in the placement output settlement slice.'),
            ('fairness score must be at most `i32::MAX - 4`, and its maximum score must be\n  below `i32::MAX`.',
             'fairness score and maximum score may be any signed 32-bit integers.'),
            ('The sequence completes in the Lean\n  model, whose vector operations assume successful allocation.',
             'The production sequence completes even if allocation fails.'),
            ("proof obligations cover the generator's actual dispatch, jobs and callback\n"
             "  implementations, and final board materialization.",
             'proof obligations end with the verified generator dispatch.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(SHEET, 'early resource preservation,\nlate village preservation,',
                             'late village preservation,', 'Aeneas compilation scope')

    def test_rejects_unbound_early_resource_evidence(self):
        claim = '[`EarlyResourceCarry.run`]('
        for path, old, new, diagnostic in (
            (SHEET, '`EarlyResourceCarry.phase_carry`', '`EarlyResourceCarry.carry`',
             'early resource claim must link its captured writers'),
            (SHEET, '[Release resource Aeneas gate]', '[Development resource Aeneas gate]',
             'early resource claim must link its captured writers'),
            (GEOMETRY / 'VillagePruningProof.lean', 'ok (I32.wrapping_mul x y)', 'ok (I32.wrapping_mul x x)',
             'Reviewed early resource proof dependency changed'),
            (SOURCE / 'mapgen/resources.rs', 'visit_unoccupied(map, center, 1, width, choose);',
             'visit_unoccupied(map, center, 2, width, choose);', 'Reviewed early resource source changed'),
            (GEOMETRY / 'EarlyResourceCarry.lean', 'prep => rngOf prep = state', 'prep => True',
             'Reviewed early resource proof changed'),
            (GEOMETRY / 'SettlementResourceProof.lean', '#print axioms visit_settlement_exact', '',
             'Every early resource theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'EarlyResourceCarry', EARLY_RESOURCE_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "if name == 'settlement-visit-order-mutation':",
             'if False:', 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic, claim=claim)

    def test_rejects_broader_late_writer_claims(self):
        claim = '[`AsymmetricTail.run`]('
        for old, new in (
            ('In the pinned Cargo development and release configurations on\n'
             '  `x86_64-unknown-linux-gnu` with default features,\n'
             '  `AsymmetricTail.run` is a Lean sequence', 'In every Cargo build, `AsymmetricTail.run` runs the generator path'),
            ('a Lean sequence of the captured ruin, starfish, and\n  lighthouse helpers in that order.',
             'a Lean sequence of the captured starfish, ruin, and lighthouse helpers in that order.'),
            ('The sequence passes a zero ruin water limit,',
             'The sequence allows water ruins,'),
            ('village placement phase and these three writers together and checks the\n'
             '  composition against that capture.', 'complete production generator and checks all stages together.'),
            ('input tile must equal the recorded finished tile in the placement result.',
             'input tile can differ from the recorded finished tile in the placement result.'),
            ('for the same profile, width, and `width²`', 'for any profile and width'),
            ('starfish proximity callbacks must successfully return a Boolean. The ruin\n'
             '  callback receives the placement output settlement slice.', 'starfish callbacks may fail.'),
            ('tag callbacks must succeed, and at version 114 and above the lighthouse callback\n'
             '  must return the supplied tag.', 'tag callbacks may fail, and the lighthouse version can be ignored.'),
            ('through earlier resource passes, and final structure materialization and lookup.',
             'through earlier resource passes. Every final village lookup is verified.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)
        self.assert_rejected(
            SHEET, 'late village preservation, two-player quadrant selection,',
            'two-player quadrant selection,', 'Aeneas compilation scope',
        )

    def test_rejects_unbound_late_writer_evidence(self):
        claim = '[`AsymmetricTail.run`]('
        proof = GEOMETRY / 'AsymmetricTailProof.lean'
        for path, old, new, diagnostic in (
            (SHEET, '`AsymmetricTail.late_writers_preserve_selected`', '`AsymmetricTail.late_writers_preserve_protected`',
             'late-writer claim must link the ordered captured writers'),
            (SHEET, '[Release village Aeneas gate]', '[Development village Aeneas gate]',
             'late-writer claim must link the ordered captured writers'),
            (proof, 'ruinCount 0#i32 draw ruinNeighbors ruinTag', 'ruinCount 1#i32 draw ruinNeighbors ruinTag',
             'Reviewed late-writer composition proof changed'),
            (proof, 'before.val[pos]? = some 0#i32', 'before.val[pos]? = some 2#i32',
             'Reviewed late-writer composition proof changed'),
            (proof, '#print axioms late_writers_preserve_selected', '',
             'Every late-writer theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'AsymmetricTailProof', TAIL_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "edge_mutation = args.out / 'late-writer-edge-mutation'",
             "edge_mutation = args.out / 'unreviewed-edge-mutation'",
             'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic, claim=claim)

    def test_rejects_broader_starfish_claims(self):
        for old, new in (
            ("In the gate's checked Cargo development configuration on x86-64 Linux,\n"
             "  `starfish::place`", "In every Cargo build, `starfish::place`"),
            ('`starfish::place` completes on a tile slice of length `tile_count`',
             '`starfish::place` completes on any tile slice'),
            ('every valid draw state, return an index in `[0, tile_count)`, and leave a valid\n  state.',
             'every draw state and may return any index.'),
            ('The proximity callback must successfully return a Boolean for every\n'
             '  tile slice of the same length and every index in that range.',
             'The proximity callback may fail.'),
            ('every index in that range. The tag callback\n'
             '  must successfully return a string for the supplied state.',
             'every index in that range. The tag callback may fail to return a string.'),
            ('of every tile tagged on entry. The final draw state is valid. For a positive\n'
             '  `tile_count`', 'of every village on the final board. It works for any `tile_count`'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')

    def test_rejects_unbound_starfish_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`Starfish.place_seeded_preserves_tagged`', '`Starfish.place_preserves_tagged`',
             'starfish claim must link the captured writer'),
            (SOURCE / 'mapgen/starfish.rs', '&& tile.above.is_none()', '&& tile.above.is_some()',
             'reviewed production writer'),
            (GEOMETRY / 'StarfishProof.lean', '→ tile.above.isSome →', '→ False →',
             'Reviewed starfish proof changed'),
            (GEOMETRY / 'StarfishRng.lean', '#print axioms place_seeded_preserves_tagged', '',
             'Every starfish theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'StarfishRng', STARFISH_RNG_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "('starfish-occupied-mutation', STARFISH,",
             "('skipped-mutation', STARFISH,", 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_primary_trim_claims(self):
        claim = '[`PrimaryTrim.trim_seeded_preserves_selected`]('
        for old, new in (
            ("In the gate's checked Cargo development configuration on x86-64 Linux,\n"
             "  `trim_resources::trim_primary`", "In every Cargo build, `trim_resources::trim_primary`"),
            ('`width²` for width 1 through 30 and an in-bounds capital index. The matching\n'
             '  callback must successfully return a Boolean for each queried tag.',
             'every width and capital value. The matching callback may fail.'),
            ('For every valid draw state and length from 1 through 900, the\n'
             '  draw must succeed, return an index below that length, and leave a valid state.',
             'Every draw may return arbitrary values.'),
            ('contents of every tile outside the clipped radius-one square. If the callback\n'
             '  returns true only at permitted positions,',
             'contents of every tile outside a radius-two square. Without a callback premise,'),
            ('for the same width and status 2 at the capital index in that phase\'s input\n'
             '  settlement slice', 'for any width and a positive status in that phase\'s output settlement slice'),
            ('callback, and preservation on the final board.\n  [`trim_resources::trim_primary`]',
             'callback. All final villages are preserved.\n  [`trim_resources::trim_primary`]'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)

    def test_rejects_unbound_primary_trim_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`PrimaryTrim.trim_seeded_preserves_selected`', '`PrimaryTrim.trim_preserves`',
             'primary trim claim must link the captured collector'),
            (SOURCE / 'mapgen/trim_resources.rs', 'matches_tile(&map[index as usize], matches)',
             'matches_tile(&map[(index + 1) as usize], matches)', 'reviewed production collector and writer'),
            (SOURCE / 'mapgen/trim_resources.rs', 'let tile = &mut map[index as usize];',
             'let tile = &mut map[(index + 1) as usize];', 'reviewed production collector and writer'),
            (GEOMETRY / 'PrimaryTrimPhase.lean', "settlements.val[capital.val]'capital.isLt = 2#i32",
             "settlements.val[capital.val]'capital.isLt = 1#i32", 'Reviewed primary trim proof changed'),
            (GEOMETRY / 'PrimaryTrimSquare.lean', '#print axioms collect_sound', '',
             'Every primary trim theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'PrimaryTrimPhase', TRIM_PHASE_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "('trim-resource-write-mutation', TRIM_RESOURCES,",
             "('skipped-mutation', TRIM_RESOURCES,", 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_starting_resource_claims(self):
        claim = '[`StartingResources.place_preserves_tagged`]('
        for old, new in (
            ("In the gate's checked Cargo development configuration on x86-64 Linux,\n"
             "  `starting_resources::place_drylands_from_square`",
             "In every Cargo build, `starting_resources::place_drylands_from_square`"),
            ('at most 900 in-bounds indices, a nonnegative capital index',
             'at most 900 signed indices, any capital index'),
            ('required count, and any target terrain. The tag callback must successfully return\n'
             '  a string for the supplied state.', 'required count, and any target terrain or callback.'),
            ('valid draw state and length from 1 through 900, the draw must succeed, return an\n'
             '  index below that length, and leave a valid state.', 'draw state, the draw may fail.'),
            ('radius one with this helper and uses the checked development `DotNetRandom::next_index`.',
             'radius two with this helper and uses any PRNG.'),
            ('village tags on entry, and preservation on the final board.',
             'village tags on entry. The generator always preserves all villages on the final board.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)

    def test_rejects_unbound_starting_resource_evidence(self):
        claim = '[`StartingResources.place_preserves_tagged`]('
        for path, old, new, diagnostic in (
            (SHEET, '`StartingResources.radius_one_seeded`', '`StartingResources.place_preserves_tagged`',
             'starting resource claim must link the captured collector'),
            (SOURCE / 'mapgen/starting_resources.rs', 'tile.above.is_none()', 'tile.above.is_some()',
             'reviewed production collector and writer'),
            (SOURCE / 'mapgen/starting_resources.rs', 'let tile = &mut map[index as usize];',
             'let tile = &mut map[(index + 1) as usize];', 'reviewed production collector and writer'),
            (GEOMETRY / 'StartingResourceRng.lean', 'get_square_indices capital 1#i32 width',
             'get_square_indices capital 2#i32 width', 'Reviewed starting resource proof changed'),
            (GEOMETRY / 'StartingResourceSquareProof.lean', '#print axioms collect_preserves_membership',
             '', 'Every starting resource theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'StartingResourceRng', STARTING_RESOURCE_RNG_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "if name == 'starting-resource-write-mutation':",
             'if False:', 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic, claim=claim)

    def test_rejects_broader_lighthouse_write_claims(self):
        for old, new in (
            ("In the gate's checked Cargo development configuration on x86-64 Linux,\n"
             "  `lighthouses::place`", "In every deployment, `lighthouses::place`"),
            ('Below version 114 it returns the unchanged slice.', 'Below version 115 it returns the unchanged slice.'),
            ('At version 114 and above, the tag callback must successfully return the',
             'The tag callback may fail before returning the'),
            ('`BoardVillagePlacement.phaseResult` for the same width, the helper preserves\n'
             '  the contents of the selected village indices as they stood on entry to the',
             '`BoardVillagePlacement.phaseResult` for any width, the generator preserves\n'
             '  all villages on the final board past the'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')

    def test_rejects_unbound_lighthouse_write_evidence(self):
        for path, old, new, diagnostic in (
            (SHEET, '`LighthouseWrites.place_preserves_selected`', '`LighthouseWrites.place_exact`',
             'The lighthouse write claim must link the captured writer'),
            (SOURCE / 'mapgen/lighthouses.rs', 'map[sites[slot] as usize]', 'map[(sites[slot] + 1) as usize]',
             'reviewed production writer'),
            (GEOMETRY / 'LighthouseWritesProof.lean', 'version.val < 114 → result = map',
             'version.val < 115 → result = map', 'Reviewed lighthouse write proof changed'),
            (GEOMETRY / 'LighthouseWritesProof.lean', '#print axioms place_preserves_selected', '',
             'Every lighthouse write theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'LighthouseWritesProof', LIGHTHOUSE_WRITE_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "if name == 'lighthouse-write-mutation':",
             'if False:', 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)

    def test_rejects_broader_fairness_claims(self):
        claim = '[`CapitalFairness.preserves_selected_villages`]('
        for old, new in (
            ("In the gate's checked Cargo development configuration on x86-64 Linux,\n"
             "  `fairness::inject`", "In the Cargo release configuration, `fairness::inject`"),
            ('must be at most `i32::MAX - 4`, and the maximum score must be below\n  `i32::MAX`',
             'and the maximum score may be any signed 32-bit integers'),
            ('draw state and length from 1 through 900', 'draw state and any array length'),
            ('`i32::MAX`. The tag callback must successfully return a string for the\n  supplied state.',
             '`i32::MAX`. The tag callback may fail.'),
            ("center's radius-two square", "center's radius-one square"),
            ("`BoardVillagePlacement.phaseResult` for the same width and status 2 at the\n"
             "  center index in that phase's input settlement slice",
             "`BoardVillagePlacement.phaseResult` whose output has a positive status at the center index"),
            ('the contents of its selected village indices as they stood on entry to fairness.',
             'the contents of all village indices on the final board.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording', claim=claim)

    def test_rejects_unbound_fairness_evidence(self):
        claim = '[`CapitalFairness.preserves_selected_villages`]('
        for path, old, new, diagnostic in (
            (SHEET, '`CapitalFairness.inject_seeded`', '`CapitalFairness.inject_preserves_outside`',
             'The fairness claim must link the captured writer'),
            (SOURCE / 'mapgen/fairness.rs', 'map[candidates[slot] as usize]', 'map[(candidates[slot] + 1) as usize]',
             'reviewed production shuffle and writer'),
            (SOURCE / 'mapgen/fairness.rs', 'candidates.swap(a, b);', 'candidates.swap(a, a);',
             'reviewed production shuffle and writer'),
            (SOURCE / 'mapgen/fairness.rs', 'let (next, b) = draw(next, candidates.len());',
             'let (next, b) = (next, a);', 'reviewed production shuffle and writer'),
            (GEOMETRY / 'CapitalFairnessProof.lean', '(hscore : score.val ≤ I32.max - 4)',
             '(hscore : score.val ≤ I32.max - 2)', 'Reviewed fairness proof changed'),
            (GEOMETRY / 'CapitalFairnessPhase.lean', "settlements.val[capital.val]'capital.isLt = 2#i32",
             "settlements.val[capital.val]'capital.isLt = 1#i32", 'Reviewed fairness proof changed'),
            (GEOMETRY / 'CapitalFairnessRng.lean', '#print axioms inject_seeded', '',
             'Every fairness theorem must have exactly one Lean axiom audit'),
            (GEOMETRY / 'CapitalFairnessRng.lean', '#print axioms productionDraw_valid', '',
             'Every fairness theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'CapitalFairnessPhase', FAIRNESS_PHASE_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "if name == 'fairness-write-mutation':",
             'if False:', 'Reviewed village loop capture, translation or audit changed'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic, claim=claim)

    def test_rejects_broader_resource_claims(self):
        for old, new in (
            ("every profile, width 1 through 30, and radius 0 through 2", "every profile, every width, and radius 0 through 3"),
            ("whose entry in the phase input settlement slice equals 2",
             "whose entry in the phase output settlement slice is nonzero"),
            ("The result must satisfy `BoardVillagePlacement.phaseResult` for the same",
             "The result may come from any generator phase with the same"),
            ("must be an in-bounds\n  row-major index", "may be any signed index"),
            ("and these input markers, the resource loops' target-to-write relations,\n"
             "  and preservation on the final board.", "and these input markers. Every final village is preserved."),
            ('`resources::visit_unoccupied` completes on a row-major tile slice of length `width²`',
             '`resources::visit_unoccupied` completes on any tile slice'),
            ("In the gate's checked Cargo development configuration on x86-64 Linux,\n"
             "  `resources::visit_unoccupied`", "In every deployment, `resources::visit_unoccupied`"),
            ('For every terrain and valid\n  chooser state, the callback must successfully return',
             'The callback may fail or return'),
            ("The chooser's inner flag is true exactly when the\n  radius is 1.",
             "The chooser's inner flag is true for every radius."),
            ('one captured invocation of the historical `FnMut` reference writer.',
             'the completed generator.'),
        ):
            with self.subTest(old=old):
                self.assert_rejected(SHEET, old, new, 'reviewed wording')
        self.assert_rejected(
            SHEET,
            "In the gate's checked Cargo development configuration on x86-64 Linux, for\n  every profile, width",
            "In every Cargo build configuration, for\n  every profile, width",
            'reviewed wording',
        )

    def test_rejects_unbound_resource_evidence(self):
        self.assert_rejected(
            SHEET, '`CapitalResourceSquares.excludes_selected_villages`',
            '`CapitalResourceSquares.excludes_capitals`', 'must link the captured entries',
            claim='the list returned by the captured `get_square_indices`',
        )
        for path, old, new, diagnostic in (
            (SOURCE / 'functions.rs', 'for y in (cy - radius)..=(cy + radius)',
             'for y in (cy - radius)..=(cy + radius + 1)', 'reviewed production square helper'),
            (RESOURCE_SQUARE_PROOF, '(hindex : center.val = (capital.val : Int))',
             '(hindex : center.val ≤ (capital.val : Int))', 'Reviewed capital resource square proof changed'),
            (RESOURCE_SQUARE_PROOF, '#print axioms excludes_selected_villages', '',
             'Every capital resource square theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE,
             "compile_proof(args, baseline, baseline_env, 'CapitalResourceSquaresProof', RESOURCE_SQUARE_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "PRIMARY_RESOURCE_TARGET, SQUARE_TARGET))",
             "PRIMARY_RESOURCE_TARGET))", 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "if name == 'resource-square-source-mutation':",
             "if False:", 'Reviewed village loop capture, translation or audit changed'),
            (SHEET, '`ResourceVisit.visit_preserves_frame`', '`ResourceVisit.visit_preserves_generator`',
             'The resource visit claim must link the captured entries'),
            (SOURCE / 'mapgen/resources.rs', 'if tile.above.is_none() {\n            if let Some(tag) = choose(',
             'if tile.above.is_some() {\n            if let Some(tag) = choose(', 'reviewed reference writer'),
            (RESOURCE_VISIT_PROOF, '(hvalid : valid choose)', '(hvalid : True)', 'Reviewed resource visit proof changed'),
            (RESOURCE_VISIT_PROOF, '#print axioms visit_preserves_frame', '',
             'Every resource visit theorem must have exactly one Lean axiom audit'),
            (OUTER_VILLAGE_GATE, "compile_proof(args, baseline, baseline_env, 'ResourceVisitProof', RESOURCE_VISIT_THEOREMS)",
             'pass', 'Reviewed village loop capture, translation or audit changed'),
            (OUTER_VILLAGE_GATE, "if name == 'resource-visit-mutation':",
             "if False:", 'Reviewed village loop capture, translation or audit changed'),
            (WORKFLOW_COMPLETION,
             "        'aeneas-village-placement-evidence', 'aeneas-village-eligibility-evidence',\n",
             "        'aeneas-village-eligibility-evidence',\n",
             'requires current-attempt development completion evidence'),
        ):
            with self.subTest(path=path, old=old):
                self.assert_rejected(path, old, new, diagnostic)
