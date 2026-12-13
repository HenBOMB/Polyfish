# Capital and resource generation: rules audit

This audit tracks capital placement, starting resources and fairness for
[the checklist](../../Specifications/mapgen.md). The V2 requirements below
are release criteria. The current generator still has open proof obligations.

## Evidence and input domain

The community [map-generation reference](https://wiki.polytopia.com/wiki/map-generation)
describes quadrant placement on Drylands, Lakes, Archipelago and Water World,
six board sizes, and player limits of nine on Tiny and 16 on other sizes. The
[official game listing](https://store.steampowered.com/app/874390/The_Battle_of_Polytopia/)
describes games with up to 16 players. Community documentation is evidence,
not a version-pinned formal specification; confirm discrepancies against game
captures where possible. The game's [2025 balance notes](https://store.steampowered.com/news/posts/?appgroupname=The+Battle+of+Polytopia&appids=874390&enddate=1757622397&feed=steam_community_announcements)
explicitly state Aquarion's two-fish starting guarantee.

The [tribe strategy reference](https://wiki.polytopia.com/wiki/strategiestribes)
supports the Imperius, Bardur, Kickoo, Zebasi, and Elyrion requirements, and
the [Cymanti reference](https://wiki.polytopia.com/wiki/cymanti) states a
two-spore guarantee. No reliable version-specific minimum was found for Ai-Mo,
Hoodrick, Luxidoor, Oumaji, Polaris, Quetzali, Vengir, Xin-xi, or Yădakk. This
is not proof that the game has no such guarantees; Polyfish currently defines
no forced quota for them. In particular, the official Aquarion source dates
from the Forgotten update, while Polyfish currently applies its fish target to
all versions. Older version behavior still needs confirmation.

| Input | Current interface | V2 requirement |
| --- | --- | --- |
| Size | Six widths: 11, 14, 16, 18, 20, 30. | Retain all six. |
| Map type | Drylands, Lakes, Continents, Pangea, Archipelago and Water World | Keep all six and accept `None` for compatibility. |
| Players | Up to six on every size | Prove complete starts for one through six. Keep empty rosters as board-only requests. |
| Tribes | Ordered lists may repeat tribes. | Cover all 16 playable tribes. Retain the `None` and `Nature` inputs separately. |
| Version | Any `i32` | Preserve the value and version rules, including lighthouses from 114. |
| Symmetry | Effective only in duels | Keep other roster sizes unaffected by the flag. Preserve each tribe's own quotas when mirroring. |
| Seed | Stored as `i64`, currently cast to `i32` for the RNG | Identical settings and seed must reproduce a V2 board. Historical boards may change. |
| Placement profile | Legacy works everywhere. The other profiles require asymmetric Drylands duels. | Preserve dispatch and rejection rules. |

For requests above six, `generate` and `generate_for_simulator` panic with a
diagnostic, while `generate_with_profile` returns an error. That
profile entry point also rejects incompatible profiles. Other new errors,
input restrictions, or gameplay fixes need approval.
See [`MapGenSettings` and entry points](../src/mapgen.rs),
[`MapSize` and `MapType`](../src/types.rs), and
[`MapgenProfile::supports`](../src/mapgen/placement.rs).

## V2 release criteria

All public paths must finish with a complete board for every accepted seed.
Reserve legal starts and separating water before filling terrain, villages,
ordinary resources and features. Prove the available choices are nonempty,
the RNG always selects in bounds and each later write preserves the rules.
Retire V1 only when the proofs reach the returned state. Retries and a
reduced fallback would leave the completion requirement open.

- Each seat must own one distinct marked capital. Its tribe record, city,
  coordinates and tile must agree. Count [required resources](../tests/starting_resource_requirements.rs)
  on distinct, owned, noncapital tiles in the city's territory at Chebyshev
  distance one, with the required terrain. Repeated tribes count separately.
- Keep existing border and spacing rules. Increase land coverage on crowded
  maps if needed. Allow fewer neutral villages when legal sites run out.
- On Continents, count [connected land](../tests/tiny_continents.rs#L712-L731)
  after every phase has finished. A diagonal connection joins two regions.
  Duels must start on separate landmasses on all sizes. Keep exactly two
  landmasses on Tiny duels and at least two neutral villages per home
  landmass on Tiny or symmetric duels.
- With three to six players on Continents, adapt the number of occupied
  landmasses to available space. Require at least two. The largest and
  smallest positive capital counts may differ by at most one.
  Empty islands do not count. Six players can split 3+3 or 2+2+2. A 4+2
  split fails.

The [Tiny capacity tests](../tests/mapgen_v2_capacity.rs) construct layouts
for five and six players on Continents and Water World. They exercise every
assignment of two land or two fish sites to seats, plus mixed tribe cases.
Changing a tile to connect continents diagonally or moving a capital to
make a 4+2 split fails the topology check. These are feasibility fixtures.
The public generator must still construct valid layouts itself.

## Current production routes

| Concern | Current behavior | Required evidence or decision |
| --- | --- | --- |
| Initial capitals | Drylands, Lakes, Archipelago, and Water World select unused regions; the grid has 4, 9, or 16 regions depending on player count. The selector stops when it exhausts them. | Prove selection and actual capital count for the approved domain; assess region scoring against game captures. |
| Other maps | Continents and Pangea select capitals from generated land and villages; selection can stop when candidates run out. `None` takes a fallback path. | Establish feasible counts and final placement for each supported route, including shortages. |
| Water and symmetry | Asymmetric two-player maps among the five named water types use shaped-water handling. Continents duels also use it when symmetric. Symmetric duels mirror later and may relocate or restamp capitals. | Prove final positions under each route, not only the initial regions. |
| Starting resources | Imperius gets a fruit target of 2; Bardur and Elyrion game 2; Zebasi crop 1; Kickoo and Aquarion fish 2; Cymanti spores 2. Other tribes have no forced quota in this pass. Final placement counts owned radius-one tiles and attempts to repair shortages after mirroring. | Prove that the generator and repair always return successfully. The final quota checks are proved for successful returns below. |
| Starting candidates | Empty eligible neighbors are selected until the deficit or candidates are exhausted. On shaped water, the water/land class is preserved. On unshaped non-Drylands maps, fish placement prefers water; Drylands draws among all eligible candidates. | Verify candidate eligibility and insufficiency for each route. |
| Ordinary resources | Settlement-centered passes use terrain and tribe-dependent choices and rolls over radius-one and radius-two squares. Empty inner tiles can be considered again in the second pass. | Prove the actual call order, eligibility and roll semantics; verify the intended tribe and terrain rules independently. |
| Fairness and trimming | The implementation snapshots radius-two capital scores, attempts to add fallback resources when a score is more than 4 below the maximum, then trims primary resources around each capital. | Specify and verify this best-effort policy, its shortages and overlaps. It does not by itself guarantee equal final scores. |
| Final writes | Later features and symmetry can change tiles; version 114 and later places corner lighthouses. Resources and structures are then materialized in the returned state. | Prove the approved claims survive those operations and are retrievable from actual production storage. |

Production references: [initial board](../src/mapgen/start_board.rs),
[capital selector](../src/mapgen/quadrant_capitals.rs),
[generator and starting resources](../src/mapgen.rs),
[resource chooser](../src/mapgen/resource_chooser.rs), and
[fairness and trimming order](../src/mapgen/post_settlement.rs).

## Known gaps to resolve

- Before the Tiny cap, Tiny Pangea with nine Imperius players, seed 0, version
  115, and symmetry off produced seven capitals. Requests above six are now
  rejected. Tiny Pangea with six Imperius players at seed 5 previously produced
  four capitals, and Tiny Continents with three Imperius players at seed 2
  produced two. A final pass fills the missing capitals in both cases.
  [Capital regressions](../tests/mapgen_capital_shortfall.rs) check these boards.
  Tiny asymmetric Continents, version 115, seed 0, with four Oumaji followed by
  Imperius previously ran out of land sites. The multiplayer fallback now also
  considers water sites when needed. The regression checks all five capitals
  and the last player's two owned fruit.
- Tiny asymmetric Continents, version 115, seed 80, with five Oumaji followed by
  Imperius previously returned five capitals. Existing capitals blocked all
  interior candidates at the required distance. The multiplayer fallback now
  reserves disjoint starting squares when the ordinary repair cannot meet the
  requirements. The regression checks six capitals and Imperius's two fruit.
  The [release layout proof](aeneas/geometry/ReservedStartProof.lean) checks
  that the production reservation gives each of up to six seats a distinct
  capital and two in-bounds sites inside only its radius-one square.
- Tiny Continents, version 115, seed 248, with Imperius and Bardur and symmetry
  requested previously produced only one capital. Tiny Continents duels now use
  a two-continent layout, with a capital and two neutral villages on each landmass.
  This change is tested on generated boards; a production-bound proof remains open.
- Small Continents with Imperius and Bardur, version 115, seed 0 and symmetry
  requested previously placed both capitals on the same landmass. The 1v1
  symmetric layout now mirrors separated mainland and offshore island pairs.
  Odd offshore-island counts are rounded down to preserve rotational symmetry;
  asymmetric maps retain their existing counts. These results are tested, not
  formally proved.
- The all-size change does not repair asymmetric village shortages: Small
  Continents, version 115, seed 5, with Imperius and Bardur has fewer than two
  land-connected neutral villages on one capital's landmass. This is recorded
  by the Continents integration test and requires separate work.
- Asymmetric Small Continents, version 115, seed 32, Imperius versus Oumaji,
  previously returned only one owned fruit next to the Imperius capital. A duel
  repair covers this reproduction. The successful-return proof below now checks
  these minima for every player up to the six-player cap.
- Symmetric Tiny Drylands, version 115, seed 0, previously returned no owned
  game for Bardur versus Oumaji and no owned fish for Kickoo versus Oumaji.
  The final placement pass repairs both regression cases.
- In symmetric Tiny Continents at version 115 and seed 8, Imperius in seat 1
  and Kickoo in seat 2 previously left Kickoo with no owned starting fish. The
  post-mirror repair now restores the existing seven tribe-specific quota rules
  for symmetric Continents duels. This is tested, not formally proved; requirements
  for the other tribes and other map routes still need evidence and verification.
- Before the all-size cap, a 197-player Small Drylands request at seed 0 and
  version 115 returned 16 capitals and 196 tiles. The public entry points now
  reject that request and every other request above six players.
- Existing Lean results include a Drylands duel's initial capital selection and
  conditional resource-stage results; they do not establish these three claims
  on the production generator's returned board. See the
  [proof ledger](../../Specifications/mapgen-proof-ledger.md) and
  [production `IndexMap` investigation](https://github.com/HenBOMB/Polyfish/issues/233).
- For behavior that conflicts with the approved rules, present the concrete
  counterexample and a proposed fix or input restriction for approval before
  changing gameplay or the public API.

## Production-storage proof boundary

Before the storage changes, Charon 0.1.338 captured
`functions::get_structure_at` and its `indexmap` dependencies on
`aarch64-apple-darwin` using Rust nightly 2026-11-25 and a locked release build.
Aeneas nightly 2026.12.09-0a8562f failed to translate that capture: it reported
an unendable abstraction in the getter's `and_then` closure and an inconsistent
`PtrMetadata` projection at `indexmap` 2.13.0 `src/map.rs:890`. It emitted only
partial Lean, so this is not a proof of production lookup. The getter also
flattens absent entries and entries containing `None`; a full storage proof
must account for that distinction where the specification requires it.

A separate release capture of the production resource getter with the same
versions on macOS also completed in Charon. Aeneas stopped at the same
`IndexMap` pointer metadata projection and at the borrowed closure in
`get_resource_at` (`Can't end abstraction 9 as it is set as non-endable`).
Making visibility opaque for this focused capture isolated the resource lookup.
It produced partial Lean and did not check the final-board property.
The same pinned release toolchain on x86-64 Linux reproduced both errors in
a focused `IndexMap<i32, Option<i32>>` lookup using `indexmap` 2.13.0 and
`hashbrown` 0.16.1. That probe isolates the dependency and closure pattern
from the full generator.

The same tools captured `water::tiny_continents`, but Aeneas could not complete
its translation of the iterator and borrowed closure, floating-point priority,
and RNG operations. That capture did not establish the separate-landmass property or the resource guarantee.

The full generator and production getter captures above ran on macOS.
The focused Linux result confirms a blocker in the real dependency. A proof
of the production generator and storage implementation is still needed to
compose the final-board claims. The prior research is preserved in
[issue #233](https://github.com/HenBOMB/Polyfish/issues/233).

Generated boards store resource entries in tile-indexed slots and preserve
insertion order. The [dense release gate](aeneas/geometry/verify_board_resources_dense.py)
captures the actual constructor, insert and lookup. The
[Lean proof](aeneas/geometry/BoardResourcesDenseProof.lean) checks empty slots
at construction, the effect of an in-bounds insert on slots and order, and
public readback. The opaque sparse fallback is outside the proved paths.
The public return check below reads ownership and resource values after materialization.

## Returned-board quotas

[QuotaProof.lean](aeneas/geometry/QuotaProof.lean) proves `generate_returns_quotas`,
`simulator_returns_quotas` and `profile_returns_quotas` for every input with at
most six requested tribes and any seed. Given a successful public return, the
width matches the request. For each input seat, the returned tile lookup gives
a capital marked and owned by that seat's one-based ID. The required resources
are on distinct, owned, non-capital tiles at Chebyshev distance one. Tile and
resource lookups use the same in-bounds index. The Lean table specifies fruit,
crop and spores on fields, game on forest and fish on water.

[StartPlan.lean](aeneas/geometry/StartPlan.lean) proves the production
[reservation loop](../src/mapgen/quota/reserve.rs) always finishes under
the release model's allocation assumptions. For any roster of up to six
tribes, including repeats, it reserves one capital per seat and the specified
terrain, resource and count. Both possible resource sites are distinct,
in bounds and exclusive to that capital's neighborhood. Duels use opposite
corners with horizontal sites at one end and diagonals at the other, so a
rotated resource cannot overwrite the other seat's reservation. In symmetric
recovery with matching requirements, both seats share the first pair of
sites and its rotation. This keeps both starts within the resource cap.

The `dispatch` theorem checks the actual call order. Reservations precede
the seeded draft. A valid draft is returned unchanged. A missing or rejected
draft routes the same plan to [fresh construction](../src/mapgen/quota/canonical.rs).
This path uses no random draws and reuses the normal board conversion. It
has simplified terrain and villages and omits ordinary resource rolls, ruins
and fairness passes. Forced recovery tests cover all six sizes and roster
lengths, all four Drylands profiles and both symmetry modes for Continents
duels. These tests check examples of the resulting geography.

The [release check](aeneas/geometry/verify_quota.py) captures all three public
functions, [validation](../src/mapgen/quota.rs), player, tile and resource
lookups, and distance arithmetic. In a disposable Rust copy, it reduces both the reservation
and the acceptance threshold for Imperius to one fruit. The unchanged Lean
specifications must fail in both `start_exact` and `seat_sound`. The compiler, Charon,
Aeneas and the Lean library models are trusted as in the dense release gate.
The gate qualifies the shadowed Coords type in the generated Lean.

### Writing and reading back players

[PlayerProof.lean](aeneas/geometry/PlayerProof.lean) proves that given one
prepared seat per requested tribe, [publication](../src/mapgen/players.rs)
always completes for up to six players. It replaces only the roster in
`GameState`. Looking up each one-based ID in [BoardTribes](../src/states/board_tribes.rs)
returns the requested tribe, its prepared starting coordinates and exactly
one city owned by that ID at the same index. The prepared units and city
territory survive unchanged. The proof allows repeated tribes and arbitrary
prior contents of the player and city records.

Both the seeded and recovery paths call this code before checking quotas.
The gate captures both callers and rejects a missing player lookup and a
write that assigns the capital city to player zero. The publication theorem
uses no `IndexMap` operations. Unrelated fields such as diplomacy maps and
unit payloads remain abstract types. Imported keys retain their insertion
order and use a linear search if the direct position misses. Tests cover
irregular keys and JSON compatibility.

### From prepared tiles to the returned board

[PublicQuota.lean](aeneas/geometry/PublicQuota.lean) proves normal return with
the specified quotas for all three public entry points, **conditional on
two preparation requirements**. It checks the player limit and routes
Legacy and the three asymmetric Drylands duel profiles for all six sizes.
For an explicitly requested profile the theorem requires that profile to
be supported. No hypothesis says the validator passes.

| Requirement | What still has to be proved about the Rust implementation |
| --- | --- |
| [Seeded draft](aeneas/geometry/ValidatorProof.lean) | Preparation finishes. It may report no draft. If it produces one, the tiles are in row-major order on a square of width 1–30, resource storage is dense, and each requested tribe has a prepared seat with an in-bounds capital. The draft may lack any or all of its resources. |
| [Recovery board](aeneas/geometry/ReservedBoard.lean) | Fresh construction must produce a row-major board of the requested size, dense resource storage and one seat per reserved capital. The required sites must start with the requested terrain and resource and no capital marker. In a symmetric duel with matching quotas, the second seat uses the first seat’s reflected sites. |

[TerritoryProof.lean](aeneas/geometry/TerritoryProof.lean) and
[FinishProof.lean](aeneas/geometry/FinishProof.lean) prove termination of
the actual ownership writes. Each player's city gets its radius-one square,
clipped at the board edge. A tile in just one such square keeps that
player's ownership through all later seats. The center becomes the capital.
Terrain stays unchanged. Lean proves this exclusivity for both resource
sites and the capital of each recovery seat using the reservation layout.

[SearchProof.lean](aeneas/geometry/SearchProof.lean) shows that searching a
city's territory finds two different matching sites whenever they exist.
[ValidatorProof.lean](aeneas/geometry/ValidatorProof.lean) proves that the
check terminates on finished dense boards and accepts exactly those meeting
the quota specification. An invalid draft triggers recovery. With the
preparation requirements above, the recovery assertion cannot fail.

The release gate also changes the Rust tile owner to zero and separately
returns the same site twice. The original ownership and search proofs must
reject those changes. Sparse map operations are present as abstract
declarations in the generated code. The new proofs select the indexed
tile and dense resource branches and assume no sparse lookup laws.

### V2 board construction

[BoardConstruction.from_cells](aeneas/geometry/BoardConstruction.lean) proves
normal return for a full square of typed cells, zero to six requested tribes
and one capital coordinate per tribe. Capacity equals the cell count, at
most 900. The `Valid` input requires unclaimed tiles with row-major coordinates
and blank capital and unit markers. Each capital needs a field village and
the tribe's minimum number of distinct, unobstructed adjacent resources on
matching terrain. The starting cities' radius-one squares must be disjoint.

Lean folds the captured [layout writes](aeneas/geometry/LayoutWrites.lean)
over the cells in row order. It then runs the actual
[board and seat constructor](../src/mapgen/board.rs) and
[territory and player writes](../src/mapgen/players.rs). The resulting
`GameState` has one player and city per seat, distinct capital indices, a
matching starting unit, and the required resources in the city's territory.
Each city lists its exact square. Every tile in it has the right owner and
ruler. All other tiles stay unclaimed. Every in-bounds tile can be read at
its canonical coordinates. There are no extra capital or unit markers.
The real structure and resource getters return the input entries at every
index. Dropping a resource in `Layout::push` must break the proof.

The [starting unit proof](aeneas/geometry/StartingUnit.lean) now establishes
normal return for any tribe, owner and capital. It checks unit type, owner,
current, previous and home coordinates, empty effects and 10 health. Fixed
enum sets use inline bits. Player IDs also support arbitrary signed overflow
keys. Imported structures outside the dense range use an indexed overflow
map. Unbounded maps allocate on first use and an empty name needs no string
construction. The [compatibility tests](../tests/mapgen_storage_compat.rs)
exercise the previous save and replay formats. Rust callers that directly
construct these fields need the new types.

The [quota gate](aeneas/geometry/verify_quota.py) and
[unit gate](aeneas/geometry/verify_starting_unit.py) trust the pinned Rust
compiler, Charon, Aeneas and Lean library models, including successful vector
allocation within the target bounds. The health adapter represents the stored
binary32 literal as its raw bits and rejects arithmetic or comparisons.
Changing 10 to 9 must fail Lean. The quota gate strips the unsupported signed
discriminant attribute from the generated technology enum and preserves its
constructors. No theorem relies on the numeric encoding of technologies.
Opaque payload types and sparse getters are present in the translation.
Dense readback proofs require no behavior from the sparse getters.

### Internal V2 generation

[`v2::generate`](../src/mapgen/v2/mod.rs) accepts every map type, size and
roster of zero to six tribes, including repeated and sentinel values.
Asymmetric Drylands duels permit every profile. Other configurations
use Legacy. Symmetry takes effect only for duels. Public calls still use V1.

The first draw orients the [starting positions](aeneas/geometry/V2Frame.lean).
Up to four players use separate quadrants. Five and six players use
the outer rows of a three-by-three grid. The radius-one city squares
never overlap. Each capital and its required terrain and resources take
precedence over mutable plots. Rotation shares one slot per pair.
Different quotas reserve both sets of sites under rotation. The version
gate for corner lighthouses is 114.

[Continents](../src/mapgen/v2/geography.rs) uses two home landmasses on
every size. Extra islands carry no capitals. The final projection keeps
a band of water between the two shores and connects all starts along
each shore. [The topology proof](aeneas/geometry/V2Paths.lean) uses
eight-way paths through actual board tiles. For two or more players,
both shores are occupied and the populations differ by at most one.
In a duel this puts the two players on separate landmasses.

[Other water maps](../src/mapgen/v2/water_shapes.rs) use fixed coastlines
by size, roster and symmetry, with extra space for crowded starts.
`None` uses the Pangea mainland. The seed varies orientation and contents.
[Water tests](../src/mapgen/v2/water_tests.rs) cover geography, terrain,
spacing and features. These tests do not prove island counts or harbors.

The remaining passes generate biomes, fill legal village sites, scatter
ordinary resources, adjust and trim them, then place ruins. V2 uses integer
thresholds and modular draws from the existing RNG. Historical seed output
changes. Fairness is best effort and does not promise equal yields.
The [tests](../src/mapgen/v2/tests.rs) exercise the assembled boards.

[`V2.generate_total`](aeneas/geometry/V2Generation.lean) proves that
the captured Rust call returns `Some(GameState)` for every seed, version and
roster in this domain. The capitals are distinct and each player
owns the required sites in their starting city. The proof starts with the
actual seed conversion and RNG constructor. It runs the biome, village,
resource, balance and ruin loops and proves the reserved sites survive
**any** mutable field contents. It then follows every layout write
through the shared board and player constructors described above.

The quota gate compiles the RNG lemmas against the same release capture.
An independent [contract](aeneas/geometry/V2Contract.lean#L10) checks
the inputs and returned starts. A separate theorem covers the empty roster
and the absence of capital and unit markers. Restricting the theorem to one seed fails
this check even when its name and axiom dependencies stay unchanged.
Duplicating the first quota site in Rust must fail `V2.make_home`.
Replacing the shared territory owner write with zero must fail
`TerritoryProof.claim_step`. Inserting a late land bridge across the strait
must fail `V2.output_total`. These checks exercise the proof dependencies
without assuming the generator succeeds. The proof does not establish
fairness, village saturation or the distribution of RNG choices.

### Remaining boundary

V1's loop converting raw terrain, structure and resource tags into typed
cells remains outside the theorem. The public return proof still treats
`prepare_draft` and `canonical::construct` as uninterpreted. Proving every
seed produces a valid layout and reaches construction, including all routes
and symmetry modes, remains open. Technology choices and `post_load` are
also outside the construction guarantee.
