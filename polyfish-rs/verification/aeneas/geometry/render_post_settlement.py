import re

from audit_range_llbc import named
from render_resource_probability import audit_source, entry_named, path_of, read_module


ENTRY = 'crate::mapgen::post_settlement::run'
RUST_ROOT = 'polyfish::mapgen::post_settlement::'
OPAQUE_ROOTS = (
    'crate::dotnet_rng', 'crate::mapgen::settlement_resources::visit_all',
    'crate::mapgen::post_settlement::place_features',
)
EXPECTED_EXTERNALS = {
    'Str.Insts.CoreCmpPartialEqStr.eq : Str → Str → Result Bool',
    'alloc.string.String.as_str : String → Result Str',
    'alloc.string.String.Insts.CoreConvertFromShared0Str.from : Str → Result String',
    'dotnet_rng.DotNetRandom : Type',
    'dotnet_rng.DotNetRandom.next_index : dotnet_rng.DotNetRandom → Std.Usize → Result (Std.Usize × dotnet_rng.DotNetRandom)',
    'mapgen.settlement_resources.visit_all : Slice mapgen.GenTile → Slice Std.I32 → Std.I32 → Std.I32 → '
    'dotnet_rng.DotNetRandom → Result ((Slice mapgen.GenTile) × dotnet_rng.DotNetRandom)',
    'mapgen.post_settlement.place_features : Slice mapgen.GenTile → Slice Std.I32 → Slice Bool → Std.I32 → Std.I32 '
    '→ types.MapSize → types.MapType → Std.I32 → Bool → dotnet_rng.DotNetRandom → '
    'Result ((Slice mapgen.GenTile) × dotnet_rng.DotNetRandom)',
}
STANDALONE = ('polyfish::types::MapType', 'polyfish::types::MapSize', 'polyfish::mapgen::primary_resource')
STR_EQ_IMPL = '/-- Trait implementation: [core::str::traits::{impl core::cmp::PartialEq<str> for str}]'


def audit_post_settlement_capture(llbc, crate, target):
    module = read_module(llbc, target)
    functions = module['fun_decls']
    entries = {
        'src/mapgen/post_settlement.rs': tuple(RUST_ROOT + name for name in (
            'run', 'place_features', 'apply_fairness', 'score_capital', 'tag_score', 'fairness_fallback',
            'trim_all', 'matches_primary',
        )),
        'src/mapgen/fairness.rs': ('polyfish::mapgen::fairness::inject', 'polyfish::mapgen::fairness::shuffle'),
        'src/mapgen/trim_resources.rs': tuple('polyfish::mapgen::trim_resources::' + name for name in (
            'trim_primary', 'clear_excess', 'collect_matches', 'matches_tile',
        )),
        'src/mapgen/settlement_resources.rs': ('polyfish::mapgen::settlement_resources::visit_all',),
        'src/functions.rs': ('polyfish::functions::get_square_indices',),
        'src/mapgen.rs': ('polyfish::mapgen::primary_resource',),
    }
    for path, names in entries.items():
        for name in names:
            audit_source(module, entry_named(functions, name), crate / path, path)
    types = module['type_decls']
    for name in ('TerrainType', 'TribeType', 'MapType', 'MapSize'):
        audit_source(module, entry_named(types, f'polyfish::types::{name}'), crate / 'src/types.rs', 'src/types.rs')
    audit_source(module, entry_named(types, 'polyfish::mapgen::GenTile'), crate / 'src/mapgen.rs', 'src/mapgen.rs')
    audit_source(module, named(functions, module['crate_name'], 'next_index'),
                 crate / 'src/dotnet_rng.rs', 'src/dotnet_rng.rs')
    files = {file['id']: file for file in module['files'] if file}
    for prefix, method, path in (
        ('core::str::traits', 'eq', 'core/src/str/traits.rs'),
        ('alloc::string', 'as_str', 'alloc/src/string.rs'),
        ('alloc::string', 'from', 'alloc/src/string.rs'),
    ):
        head = path_of(prefix)
        (item,) = [decl['item_meta'] for decl in functions if decl and
                   decl['item_meta']['name'][:len(head)] == head and
                   decl['item_meta']['name'][-1] == {'Ident': [method, 0]}]
        file = files[item['span']['Untagged']['data']['file_id']]
        if item['is_local'] or file['name'].get('Local') != f'/rustc/library/{path}':
            raise ValueError(f'Unexpected captured sysroot declaration for {prefix}::{method}')


def declarations(generated, *, relevant=None):
    _, model = generated.split('namespace polyfish\n', 1)
    if not model.endswith('end polyfish\n'):
        raise ValueError('Expected the pinned Aeneas namespace')
    blocks = re.split(r'(?=^/-- )', model.removesuffix('end polyfish\n').strip(), flags=re.M)
    result = {}
    for block in filter(str.strip, blocks):
        if not block.startswith('/-- ') or ' -/\n' not in block:
            raise ValueError('Expected a documented Aeneas declaration')
        header, body = block.split(' -/\n', 1)
        key = header.splitlines()[0]
        if relevant is not None and key not in relevant:
            continue
        if key in result:
            raise ValueError(f'Duplicate generated declaration for {key}')
        result[key] = (header, body.strip())
    return result


def render_post_settlement(generated, shared):
    boilerplate = 'module\npublic import Aeneas\n@[expose] public section\n'
    prefix = generated.split('namespace polyfish\n', 1)[0]
    if prefix.count(boilerplate) != 1:
        raise ValueError('Expected the pinned Aeneas import header')
    prefix = prefix.replace(boilerplate, 'import ResourceWiringPrimitives\nimport NextIndexSlice\n\n')
    translated = declarations(generated)
    imported = declarations(shared, relevant=translated)
    externals = []
    definitions = []
    root = None
    for key, (header, body) in translated.items():
        external = re.search(r'^axiom (.+)', body, re.M | re.S)
        if external:
            externals.append(' '.join(external[1].split()))
            continue
        if re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', body, re.M):
            raise ValueError(f'Unexpected unresolved operation in {key}')
        if key in imported:
            if body != imported[key][1]:
                raise ValueError(f'Previously captured definition changed in {key}')
        elif key == f'/-- [{RUST_ROOT}run]:':
            root = header + ' -/\n' + body
        elif (key == STR_EQ_IMPL
              or key.startswith((f'/-- [{RUST_ROOT}', f'/-- Trait implementation: [{RUST_ROOT}'))
              or any(key.startswith(f'/-- [{name}]') for name in STANDALONE)):
            definitions.append(header + ' -/\n' + body + '\n\n')
        else:
            raise ValueError(f'Unexpected generated declaration {key}')
    if set(externals) != EXPECTED_EXTERNALS or len(externals) != len(EXPECTED_EXTERNALS) or root is None:
        raise ValueError('Expected the reviewed post-settlement entry and its seven external declarations')
    for old, new in (('mapgen.settlement_resources.visit_all', 'visitAll'),
                     ('mapgen.post_settlement.place_features', 'placeFeatures')):
        if root.count(old) != 1:
            raise ValueError(f'Expected exactly one call to {old}')
        root = root.replace(old, new)
    return (
        prefix + 'namespace polyfish\n\ndef dotnet_rng.DotNetRandom.next_index := OuterVillage.nextIndex\n\n'
        + ''.join(definitions) +
        'section\n'
        'variable (visitAll : Slice mapgen.GenTile → Slice I32 → I32 → I32 → dotnet_rng.DotNetRandom → '
        'Result (Slice mapgen.GenTile × dotnet_rng.DotNetRandom))\n'
        'variable (placeFeatures : Slice mapgen.GenTile → Slice I32 → Slice Bool → I32 → I32 → types.MapSize → '
        'types.MapType → I32 → Bool → dotnet_rng.DotNetRandom → '
        'Result (Slice mapgen.GenTile × dotnet_rng.DotNetRandom))\n\n'
        + root + '\n\nend\nend polyfish\n'
    )
