import re

from render_resource_probability import audit_source, entry_named, read_module
from render_settlement_resource_loop import audit_loop_capture


BRIDGE_OPAQUES = ('crate::dotnet_rng', 'crate::mapgen::resource_chooser')
EXPECTED_BRIDGE_OPAQUES = {
    'dotnet_rng.DotNetRandom : Type',
    'mapgen.resource_chooser.prepare : Slice mapgen.GenTile → Std.I32 → Std.I32 → Str → Result Std.Usize',
    'mapgen.resource_chooser.choose : dotnet_rng.DotNetRandom → Std.Usize → types.TribeType → Str → Bool → '
    'types.TerrainType → Result ((Option String) × dotnet_rng.DotNetRandom × Std.Usize)',
}
BLOCKS = {
    '[polyfish::mapgen::resources::ResourceRoll]': 1,
    '[polyfish::mapgen::resources::visit_unoccupied_with_roll]': 3,
    '[polyfish::mapgen::resources::visit_settlement_with_roll]': 1,
    '[polyfish::mapgen::settlement_resources::CenterResources]': 1,
    '[polyfish::mapgen::settlement_resources::{impl polyfish::mapgen::resources::ResourceRoll for ': 2,
    '[polyfish::mapgen::settlement_resources::visit_center]': 1,
    '[polyfish::mapgen::settlement_resources::visit_all]': 3,
}


def audit_bridge_capture(llbc, crate, target):
    audit_loop_capture(llbc, crate, target)
    module = read_module(llbc, target)
    for path, declarations, names in (
        ('src/mapgen/resources.rs', 'fun_decls', ('polyfish::mapgen::resources::visit_unoccupied_with_roll',
                                                 'polyfish::mapgen::resources::visit_settlement_with_roll')),
        ('src/mapgen/resources.rs', 'trait_decls', ('polyfish::mapgen::resources::ResourceRoll',)),
        ('src/mapgen/settlement_resources.rs', 'type_decls', ('polyfish::mapgen::settlement_resources::CenterResources',)),
        ('src/mapgen/resource_chooser.rs', 'fun_decls', ('polyfish::mapgen::resource_chooser::choose',)),
        ('src/functions.rs', 'fun_decls', ('polyfish::functions::get_square_indices',)),
    ):
        for name in names:
            audit_source(module, entry_named(module[declarations], name), crate / path, path)


def render_bridge(generated):
    _, raw = generated.split('namespace polyfish\n', 1)
    if not raw.endswith('end polyfish\n'):
        raise ValueError('Expected the pinned Aeneas settlement bridge namespace')
    blocks = re.split(r'(?=^/-- )', raw.removesuffix('end polyfish\n'), flags=re.M)
    declarations = [' '.join(item[1].split()) for block in blocks if (item := re.search(r'^axiom (.+)', block, re.M | re.S))]
    if len(declarations) != len(EXPECTED_BRIDGE_OPAQUES) or set(declarations) != EXPECTED_BRIDGE_OPAQUES:
        raise ValueError('Captured settlement bridge contains an unreviewed opaque operation')
    selected = []
    counts = dict.fromkeys(BLOCKS, 0)
    for block in blocks:
        heading = block.split('\n', 1)[0]
        for name in BLOCKS:
            if name in heading:
                counts[name] += 1
                selected.append(block)
    if counts != BLOCKS or any(re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', part, re.M) for part in selected):
        raise ValueError('Expected only the translated settlement bridge definitions')
    native = ''.join(selected).replace('mapgen.settlement_resources.visit_all', 'mapgen.settlement_resources.visit_all_concrete')
    return ('import SettlementResourceLoopProof\nopen Aeneas Aeneas.Std Result ControlFlow\nnamespace polyfish\n\n'
            + native + 'end polyfish\n')
