import json
import re
import subprocess

from audit_range_llbc import RUNTIME_CHECKS, must


MODULE = 'polyfish::mapgen::resource_probability'
FACTOR = f'{MODULE}::factor_bits'
CHANCE = f'{MODULE}::chance'
CAPPED = f'{MODULE}::capped'
CAP = 'polyfish::mapgen::PRIMARY_RESOURCE_CAP'
TYPE_NAMES = ('polyfish::types::ResourceType', 'polyfish::types::TribeType')
PROBABILITY_ERROR = 'Captured resource probability instructions differ from the checked multiplication'
CAP_CONSTANT_ERROR = 'Expected the captured resource cap of three'
EXPECTED = '''fn chance(resource: ResourceType, tribe: TribeType, inner: bool) -> f32
{
    let mut _0: f32; // return
    let resource: ResourceType; // arg #1
    let tribe: TribeType; // arg #2
    let inner: bool; // arg #3
    let base: u32; // local
    let multiplier: u32; // local
    let mut _6: (u32, u32); // anonymous local
    let mut _7: ResourceType; // anonymous local
    let mut _8: TribeType; // anonymous local
    let mut _9: bool; // anonymous local
    let mut _10: f32; // anonymous local
    let mut _11: u32; // anonymous local
    let mut _12: f32; // anonymous local
    let mut _13: u32; // anonymous local

    _7 = copy resource
    _8 = copy tribe
    _9 = copy inner
    _6 = factor_bits(move _7, move _8, move _9)
    ↳⚡ unwind_continue
    base = copy _6.0
    multiplier = copy _6.1
    _11 = copy base
    _10 = from_bits(move _11)
    ↳⚡ unwind_continue
    _13 = copy multiplier
    _12 = from_bits(move _13)
    ↳⚡ unwind_continue
    _0 = move _10 wrap.* move _12
    return
}'''
EXPECTED_CAP = '''fn capped(chance: f32, count: usize, count_tag: bool) -> f32
{
    let mut _0: f32; // return
    let chance: f32; // arg #1
    let count: usize; // arg #2
    let count_tag: bool; // arg #3
    let mut _4: bool; // anonymous local
    let mut _5: bool; // anonymous local
    let mut _6: usize; // anonymous local

    _4 = copy count_tag
    if move _4 {
        _6 = copy count
        _5 = move _6 >= read PRIMARY_RESOURCE_CAP
        if move _5 {
            _0 = const 0f32
            return
        } else {
        }
    } else {
    }
    _0 = copy chance
    return
}'''
MODEL = '''import ResourceProbabilityBits
import Init.Data.Float.Model

open Aeneas Aeneas.Std Result polyfish

namespace ResourceProbability

def binary32 (bits : U32) : Float32.Model := Float32.Model.ofBits (UInt32.ofNat bits.val)

def chance (resource : types.ResourceType) (tribe : types.TribeType) (inner : Bool) : Result Float32.Model := do
  let (base, multiplier) ← mapgen.resource_probability.factor_bits resource tribe inner
  ok ((binary32 base).mul (binary32 multiplier))

def capped (chance : Float32.Model) (count : UInt64) (countTag : Bool) : Float32.Model :=
  if countTag && decide (3 ≤ count.toNat) then Float32.Model.ofBits 0 else chance

end ResourceProbability
'''


def path_of(name):
    return [{'Ident': [part, 0]} for part in name.split('::')]


def entry_named(decls, name):
    (entry,) = [decl for decl in decls if decl and decl['item_meta']['name'] == path_of(name)]
    return entry


def read_module(llbc, target):
    data = json.loads(llbc.read_bytes())
    module = data['translated']
    must(data['has_errors'] is False and data['charon_version'] == '0.1.338' and module['preset'] == 'Aeneas',
         'Expected successful capture with the pinned Charon schema')
    must(module['crate_name'] == 'polyfish' and module['runtime_checks'] == RUNTIME_CHECKS['release'],
         'Expected the release capture of the production crate')
    (machine,) = module['target_information']
    must(machine['key'] == target and machine['value']['target_pointer_size'] == 8,
         f'Expected a 64-bit {target} capture')
    return module


def audit_source(module, entry, source, relative):
    files = {f['id']: f for f in module['files'] if f}
    item = entry['item_meta']
    file = files[item['span']['Untagged']['data']['file_id']]
    must(item['is_local'] and not item['is_extern'] and not item['has_errors'] and
         file['name'].get('Local') in {str(source.resolve()), relative} and
         file['contents'].encode('utf-8') == source.read_bytes(), 'Captured resource probability source mismatch')


def audit_chance(module, entry, factors):
    sig = entry['signature']
    must(not sig['is_unsafe'] and sig['abi'] == 'Rust' and not sig['is_variadic'],
         'Expected a safe fixed-arity probability function')
    from_bits = [decl for decl in module['fun_decls'] if decl and
                 decl['item_meta']['name'][:2] == path_of('core::f32') and
                 decl['item_meta']['name'][-1] == {'Ident': ['from_bits', 0]}]
    (from_bits,) = from_bits
    primitive = from_bits['item_meta']
    primitive_file_id = primitive['span']['Untagged']['data']['file_id']
    (primitive_file,) = [file for file in module['files'] if file and file['id'] == primitive_file_id]
    must(len(primitive['name']) == 4 and
         primitive['name'][2].get('Impl', {}).get('Ty', {}).get('kind') == 'InherentImplBlock' and
         not primitive['is_local'] and not primitive['has_errors'] and
         primitive_file['name'].get('Local') == '/rustc/library/core/src/num/f32.rs',
         'Expected the pinned sysroot core f32::from_bits declaration')
    calls = []
    for instruction in entry['body']['Structured']['body']['statements']:
        value = instruction['kind']
        if value == 'Return':
            continue
        must(isinstance(value, dict) and len(value) == 1, PROBABILITY_ERROR)
        command, detail = next(iter(value.items()))
        must(command in ('StorageLive', 'StorageDead', 'Assign', 'Call'), PROBABILITY_ERROR)
        if command == 'Call':
            call = detail['call']
            must(call['safety'] == 'Inherit', PROBABILITY_ERROR)
            unwind = [line['kind'] for line in detail['on_unwind']['statements']]
            must(unwind and unwind[-1] == 'UnwindResume' and
                 all(isinstance(item, dict) and 'StorageDead' in item for item in unwind[:-1]), PROBABILITY_ERROR)
            calls.append(call['func']['Regular']['kind'])
    must(calls == [{'Fun': identifier} for identifier in (factors['def_id'], from_bits['def_id'], from_bits['def_id'])],
         PROBABILITY_ERROR)


def audit_capped(module, wrapper, generator):
    cap = entry_named(module['global_decls'], CAP)
    initializer = entry_named(module['fun_decls'], CAP)
    audit_source(module, initializer, generator, 'src/mapgen.rs')
    function, args = cap['value']['Value'][1]['kind']['Call']
    must(function['kind'] == {'Fun': initializer['def_id']} and not args, 'Unexpected resource cap initializer')
    initial = initializer['body']['Structured']['body']['statements']
    assignment, returned = [line['kind'] for line in initial if not isinstance(line['kind'], dict) or
                            not ('StorageLive' in line['kind'] or 'StorageDead' in line['kind'])]
    must(returned == 'Return', 'Unexpected resource cap initializer control flow')
    destination, rhs = assignment['Assign']
    must(destination['kind'] == {'Local': 0} and
         rhs['Use'][0]['Const']['Value'][1]['kind'] == {'Integer': {'Unsigned': ['Usize', '3']}},
         CAP_CONSTANT_ERROR)
    outer = wrapper['body']['Structured']['body']['statements']
    (branch,) = [line['kind']['Switch'] for line in outer if isinstance(line['kind'], dict) and 'Switch' in line['kind']]
    (comparison,) = [node['kind']['Assign'][1]['BinaryOp'] for node in branch['branches'][0]['statements']
                    if isinstance(node['kind'], dict) and 'Assign' in node['kind']
                    and 'BinaryOp' in node['kind']['Assign'][1]]
    operator, _, threshold = comparison
    must(operator == 'Ge' and threshold['Read']['kind']['Global']['id'] == cap['def_id'],
         'The probability cap comparison must read the captured production constant')
    (zero_branch,) = [node['kind']['Switch'] for node in branch['branches'][0]['statements']
                      if isinstance(node['kind'], dict) and 'Switch' in node['kind']]
    (zero,) = [node['kind']['Assign'][1]['Use'][0]['Const']['Value'][1]['kind']
               for node in zero_branch['branches'][0]['statements']
               if isinstance(node['kind'], dict) and 'Assign' in node['kind']]
    must(zero == {'Float': {'bits': '0', 'ty': 'F32', 'value': '0'}}, 'Expected a positive binary32 zero cap')


def pretty_entry(pretty, name):
    sections = re.findall(rf'^// Full name: {re.escape(name)}\n(.*?)^\}}', pretty, re.M | re.S)
    (definition,) = sections
    return definition + '}'


def render_probability(bits, chance, source, types, generator, charon, dest, target):
    bit_module = read_module(bits, target)
    chance_module = read_module(chance, target)
    source_name = 'src/mapgen/resource_probability.rs'
    for module in (bit_module, chance_module):
        audit_source(module, entry_named(module['fun_decls'], FACTOR), source, source_name)
        for name in TYPE_NAMES:
            audit_source(module, entry_named(module['type_decls'], name), types, 'src/types.rs')
    wrapper = entry_named(chance_module['fun_decls'], CHANCE)
    audit_source(chance_module, wrapper, source, source_name)
    audit_chance(chance_module, wrapper, entry_named(chance_module['fun_decls'], FACTOR))
    cap_wrapper = entry_named(chance_module['fun_decls'], CAPPED)
    audit_source(chance_module, cap_wrapper, source, source_name)
    audit_capped(chance_module, cap_wrapper, generator)
    pretty_bits, pretty_chance = (
        subprocess.check_output([charon, 'pretty-print', '--hide-storage-statements', llbc], text=True)
        for llbc in (bits, chance)
    )
    (dest / 'factor-bits.llbc.txt').write_text(pretty_bits)
    (dest / 'resource-probability.llbc.txt').write_text(pretty_chance)
    for name in (FACTOR, *TYPE_NAMES):
        must(pretty_entry(pretty_bits, name) == pretty_entry(pretty_chance, name),
             f'Probability factor capture differs at {name}')
    must(pretty_entry(pretty_chance, CHANCE) == EXPECTED, PROBABILITY_ERROR)
    must(pretty_entry(pretty_chance, CAPPED) == EXPECTED_CAP, 'Captured resource cap instructions differ')
    (dest / 'CapturedResourceProbability.lean').write_text(MODEL)
