# Capital and resource generation: rules audit

This audit tracks capital placement, starting resources and fairness for
[the checklist](../../Specifications/mapgen.md). The public proofs cover returned starts and
Continents connectivity. Ordinary resource fairness remains open.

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

## Map generation rules

The generator reserves starts and separating water before drawing terrain,
villages, ordinary resources and features. Every public call uses the same
construction. It runs once with no repair, retry or fallback.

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
## Public guarantees

[The three Lean theorems](aeneas/geometry/V2Public.lean) quantify over
the actual settings and return a board for every supported seed. They
prove that the Rust calls reach the same result as the internal generator.
`generate` uses Legacy. The simulator selects DenseDrylands for asymmetric
Drylands duels and Legacy otherwise. `generate_with_profile` returns
`Ok(board)` for every accepted profile. None of these proofs takes
successful preparation or available space as an assumption.

[Generated](aeneas/geometry/V2Public.lean) relates that exact board to the
requested players. [Started](aeneas/geometry/BoardConstruction.lean) checks
each player's city, owner, capital marker, field, coordinates, unit and
territory. [The quota specification](aeneas/geometry/QuotaProof.lean)
counts one crop on field for Zebasi and two distinct adjacent resources
for Imperius (field fruit), Bardur and Elyrion (forest game), Kickoo and
Aquarion (shallow fish), and Cymanti (field spores). The board has no
extra capitals. Zero tribes gives a complete board without players.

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

### V2 generation

[`v2::generate`](../src/mapgen/v2/mod.rs) accepts every map type, size and
roster of zero to six tribes, including repeated and sentinel values.
Asymmetric Drylands duels permit every profile. Other configurations
use Legacy. Symmetry takes effect only for duels. All public APIs share this path.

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
eight-way paths through actual board tiles. It calls the engine's
`is_water_terrain` and proves tile effects stay empty through initialization. For two or more players,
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
The [saved V1 boards](../tests/fixtures/mapgen_v1) keep replay and strategy
scenarios on their original terrain. The V2 fingerprints in
[drylands_placement](../tests/drylands_placement.rs) cover fresh generation.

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

### Limits

The proofs concern the returned state before gameplay. They do not cover
allocator exhaustion, the behavior of the compiler or translation tools,
alternative build profiles, arbitrary saved states or subsequent gameplay.
The gate checks the captured source, target and tool versions. It rejects
unknown generated assumptions and audits the transitive dependencies of
each public theorem. Display formatting in rejected-input panic branches
and unused sparse lookups have no assumed correctness or success laws.
