import re

from render_resource_probability import audit_source, entry_named, read_module


ROOT = 'polyfish::mapgen::settlement_resources::'
ENTRIES = ('visit_all', 'prepare_center')
OPAQUE_ROOTS = (
    'crate::dotnet_rng', 'crate::mapgen::resource_chooser', 'crate::mapgen::settlement_resources::visit_center',
)
EXPECTED_OPAQUES = {
    'dotnet_rng.DotNetRandom : Type',
    'mapgen.resource_chooser.prepare : Slice mapgen.GenTile → Std.I32 → Std.I32 → Str → Result Std.Usize',
    'mapgen.settlement_resources.visit_center : Slice mapgen.GenTile → Std.I32 → Std.I32 → dotnet_rng.DotNetRandom → '
    'Result ((Slice mapgen.GenTile) × dotnet_rng.DotNetRandom)',
}


def audit_loop_capture(llbc, crate, target):
    module = read_module(llbc, target)
    functions = module['fun_decls']
    sources = {
        'src/mapgen/settlement_resources.rs': tuple(ROOT + name for name in (*ENTRIES, 'visit_center')),
        'src/mapgen/settlement_centers.rs': ('polyfish::mapgen::settlement_centers::collect',),
        'src/mapgen/village_placement.rs': ('polyfish::mapgen::village_placement::collect',),
        'src/mapgen/resource_chooser.rs': ('polyfish::mapgen::resource_chooser::prepare',),
        'src/mapgen.rs': ('polyfish::mapgen::primary_resource',),
    }
    for path, names in sources.items():
        for name in names:
            audit_source(module, entry_named(functions, name), crate / path, path)
    types = module['type_decls']
    for name, path in (
        ('polyfish::types::TribeType', 'src/types.rs'),
        ('polyfish::mapgen::GenTile', 'src/mapgen.rs'),
    ):
        audit_source(module, entry_named(types, name), crate / path, path)
    # The RNG type is intentionally opaque in this slice. Its identity comes from the same source.
    audit_source(module, entry_named(types, 'polyfish::dotnet_rng::DotNetRandom'),
                 crate / 'src/dotnet_rng.rs', 'src/dotnet_rng.rs')


def exact_replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected captured settlement resource call: {old.strip()}')
    return text.replace(old, new)


def render_loop(generated):
    _, raw = generated.split('namespace polyfish\n', 1)
    if not raw.endswith('end polyfish\n'):
        raise ValueError('Expected the pinned Aeneas settlement resource namespace')
    blocks = re.split(r'(?=^/-- )', raw.removesuffix('end polyfish\n'), flags=re.M)
    declared = [re.search(r'^axiom (.+)', block, re.M | re.S) for block in blocks]
    declarations = [' '.join(item[1].split()) for item in declared if item]
    if len(declarations) != len(EXPECTED_OPAQUES) or set(declarations) != EXPECTED_OPAQUES:
        raise ValueError('Captured settlement loop contains an unreviewed opaque operation')
    (primary,) = [block for block in blocks if block.startswith('/-- [polyfish::mapgen::primary_resource]')]
    (prepare,) = [block for block in blocks if block.startswith(f'/-- [{ROOT}prepare_center]')]
    loops = [block for block in blocks if block.startswith(f'/-- [{ROOT}visit_all]')]
    if len(loops) != 3 or any(re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', part, re.M)
                             for part in (primary, prepare, *loops)):
        raise ValueError('Expected only the translated settlement loop and preparation definitions')
    # Parameterize the exact opaque visit operation without importing an axiom.
    loop = exact_replace(''.join(loops), 'mapgen.settlement_resources.visit_center map', 'visitCenter map')
    loop = exact_replace(loop, '=> mapgen.settlement_resources.visit_all_loop.body\n',
                         '=> mapgen.settlement_resources.visit_all_loop.body visitCenter\n')
    loop = exact_replace(loop, 'mapgen.settlement_resources.visit_all_loop map',
                         'mapgen.settlement_resources.visit_all_loop visitCenter map')
    preparation = ''.join((primary, prepare)).replace('mapgen.primary_resource', 'mapgen.settlement_resources.primary_resource')
    bridge = ('section\nvariable (visitCenter : Slice mapgen.GenTile → I32 → I32 → dotnet_rng.DotNetRandom → '
              'Result (Slice mapgen.GenTile × dotnet_rng.DotNetRandom))\n\n')
    return ('import ResourceChooserWiringProof\nimport SettlementCentersProof\n'
            'open Aeneas Aeneas.Std Result ControlFlow\n\nnamespace polyfish\n\n'
            + preparation + bridge + loop + 'end\nend polyfish\n')
