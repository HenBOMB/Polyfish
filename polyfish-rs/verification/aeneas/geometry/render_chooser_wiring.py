import hashlib
import re

from render_resource_probability import audit_source, entry_named, path_of, read_module


OPAQUE_ROOTS = (
    'crate::mapgen::resource_probability', 'crate::mapgen::resource_rolls', 'crate::dotnet_rng',
)
RUST_ROOT = 'polyfish::mapgen::resource_chooser::'
PUBLIC_ENTRIES = ('choose', 'prepare')
STDLIB = {
    'alloc/src/string.rs': '3c1c4d64fa190307552f809f68841c073777515c224e27a49a521f3d2beab75a',
    'core/src/str/mod.rs': '1a0eac7b12af204c61537bc46a7a91a1a29b1a62127199fd4ca46f02e113f571',
    'core/src/str/traits.rs': '9e4f51a60ae74ad2b6e5ab4718b80cd5d475f0b7b6a050cbf0895c45ed25c998',
}
MODELED_DECLARATIONS = {
    'core.str.Str.is_empty : Str → Result Bool',
    'Str.Insts.CoreCmpPartialEqStr.eq : Str → Str → Result Bool',
    'alloc.string.String.as_str : String → Result Str',
    'alloc.string.String.Insts.CoreConvertFromShared0Str.from : Str → Result String',
    'dotnet_rng.DotNetRandom : Type',
    'dotnet_rng.DotNetRandom.next_float : dotnet_rng.DotNetRandom → Result (F32 × dotnet_rng.DotNetRandom)',
    'mapgen.resource_rolls.single : F32 → F32 → Str → Std.Usize → Bool → Result ((Option Str) × Std.Usize)',
    'mapgen.resource_rolls.field : F32 → F32 → F32 → Str → Std.Usize → Bool → Bool → Result ((Option Str) × Std.Usize)',
    'mapgen.resource_probability.capped : F32 → Std.Usize → Bool → Result F32',
    'mapgen.resource_probability.chance : types.ResourceType → types.TribeType → Bool → Result F32',
}


def stdlib_digests(sysroot):
    directory = sysroot / 'lib/rustlib/src/rust/library'
    for path, digest in STDLIB.items():
        if hashlib.sha256((directory / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected sysroot implementation of resource string operation: {path}')
    return STDLIB


def audit_wiring_capture(llbc, crate, target):
    module = read_module(llbc, target)
    functions = module['fun_decls']
    named_sources = {
        'src/mapgen/resource_chooser.rs': tuple(RUST_ROOT + name for name in (
            *PUBLIC_ENTRIES, 'plan', 'farm_key', 'counted', 'matches_primary', 'own',
        )),
        'src/mapgen/resource_probability.rs': (
            'polyfish::mapgen::resource_probability::chance', 'polyfish::mapgen::resource_probability::capped',
        ),
        'src/mapgen/resource_rolls.rs': ('polyfish::mapgen::resource_rolls::field', 'polyfish::mapgen::resource_rolls::single'),
        'src/mapgen/resource_preparation.rs': ('polyfish::mapgen::resource_preparation::count_matching',),
        'src/functions.rs': ('polyfish::functions::get_square_indices',),
    }
    for path, names in named_sources.items():
        for name in names:
            audit_source(module, entry_named(functions, name), crate / path, path)
    types = module['type_decls']
    for name in ('TerrainType', 'TribeType', 'ResourceType'):
        audit_source(module, entry_named(types, f'polyfish::types::{name}'), crate / 'src/types.rs', 'src/types.rs')
    audit_source(module, entry_named(types, 'polyfish::mapgen::GenTile'), crate / 'src/mapgen.rs', 'src/mapgen.rs')
    (draw,) = [decl for decl in functions if decl and
               decl['item_meta']['name'][:2] == path_of('polyfish::dotnet_rng') and
               len(decl['item_meta']['name']) == 4 and
               decl['item_meta']['name'][2].get('Impl', {}).get('Ty', {}).get('kind') == 'InherentImplBlock' and
               decl['item_meta']['name'][-1] == {'Ident': ['next_float', 0]}]
    audit_source(module, draw, crate / 'src/dotnet_rng.rs', 'src/dotnet_rng.rs')
    files = {file['id']: file for file in module['files'] if file}
    for prefix, method, path in (
        ('core::str', 'is_empty', 'core/src/str/mod.rs'),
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


def render_wiring(generated):
    _, raw = generated.split('namespace polyfish\n', 1)
    if not raw.endswith('end polyfish\n'):
        raise ValueError('Expected the pinned Aeneas chooser namespace')
    blocks = re.split(r'(?=^/-- )', raw.removesuffix('end polyfish\n'), flags=re.M)
    declared = [re.search(r'^axiom (.+)', block, re.M | re.S) for block in blocks]
    declarations = [' '.join(item[1].split()) for item in declared if item]
    if len(declarations) != len(MODELED_DECLARATIONS) or set(declarations) != MODELED_DECLARATIONS:
        raise ValueError('Captured chooser contains an unreviewed opaque operation')
    parts = tuple(block for block in blocks if block.startswith(
        (f'/-- [{RUST_ROOT}', f'/-- Trait implementation: [{RUST_ROOT}')))
    if len(parts) != 15 or any(re.search(r'^\s*(axiom|opaque)\s|\b(sorry|admit)\b', part, re.M) for part in parts):
        raise ValueError('Expected only the translated chooser data, functions and closure instances')
    return ('import ResourceWiringPrimitives\n\nopen Aeneas Aeneas.Std Result\n\nnamespace polyfish\n\n'
            + ''.join(parts) + 'end polyfish\n')
