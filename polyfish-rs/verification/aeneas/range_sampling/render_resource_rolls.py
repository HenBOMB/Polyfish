import argparse
import json
import re
import subprocess
from pathlib import Path

from audit_range_llbc import RUNTIME_CHECKS, local, must, tag


PATH = ('polyfish', 'mapgen', 'resource_rolls')
ROOTS = ('selected', 'field', 'single')
PREFIX = '::'.join(PATH) + '::'
REVIEWED = Path(__file__).with_name('ResourceRolls.llbc.txt')
PROOF = Path(__file__).with_name('ResourceRollProof.lean')
INSTRUCTION_ERROR = 'Unexpected resource roll instruction sequence'
SNAPSHOT_ERROR = 'Captured resource roll pretty-program differs from the reviewed instructions'
THEOREMS = tuple(f'ResourceRoll.{name}' for name in (
    'selected_exact', 'field_exact', 'single_exact', 'field_count_step', 'single_count_step',
    'field_capped', 'single_capped', 'nonnegative_sample_not_lt_zero', 'fruit_threshold_add_zero',
    'field_primary_cap', 'single_primary_cap',
))

MODEL = '''import Init.Data.Float.Model

namespace CapturedResourceRolls

def selected (tag : String) (count : UInt64) (countTag : Bool) : Option String × UInt64 :=
  (some tag, if countTag then count + 1 else count)

def field (sample fruit farm : Float32.Model) (farmTag : String) (count : UInt64)
    (countFruit countFarm : Bool) : Option String × UInt64 :=
  if sample.lt fruit then selected "fruit" count countFruit
  else if sample.lt (fruit.add farm) then selected farmTag count countFarm
  else (none, count)

def single (sample threshold : Float32.Model) (tag : String) (count : UInt64)
    (countTag : Bool) : Option String × UInt64 :=
  if sample.lt threshold then selected tag count countTag else (none, count)

end CapturedResourceRolls
'''


def path_of(name):
    return [{'Ident': [part, 0]} for part in (*PATH, name)]


def audit_assignment(detail, literal_id):
    dest, rhs = detail
    local(dest)
    kind, operands = tag(rhs)
    if kind == 'BinaryOp':
        op, _, _ = operands
        must(op in ('Lt', {'Add': 'Wrap'}), INSTRUCTION_ERROR)
    elif kind == 'Ref':
        must(operands['kind'] == 'Shared', 'Expected a shared string reference')
        form, place = tag(operands['place']['kind'])
        if form == 'Global':
            must(place['id'] == literal_id, 'Reference did not resolve to the checked fruit literal')
        else:
            must(form == 'Projection' and place[1] == 'Deref' and local(place[0]) == 1,
                 'Expected a reborrow of the selected tag argument')
    else:
        must(kind in ('Use', 'Aggregate'), f'Unsupported resource roll assignment: {kind}')


def audit_block(block, selected, literal_id):
    for instruction in block['statements']:
        value = instruction['kind']
        if value == 'Return':
            continue
        kind, detail = tag(value)
        if kind in ('StorageLive', 'StorageDead'):
            must(type(detail) is int, 'Invalid storage local')
        elif kind == 'Switch':
            must(len(detail['branches']) == 2, 'Expected exactly two Boolean branch bodies')
            switch = detail['data']
            (label, target), = switch['branches']
            variant, label_value = tag(label)
            must(target == 1 and switch['fallback'] == 0 and
                 (variant == 'Deduplicated' or (variant == 'Value' and label_value[1]['kind'] == {'Bool': False})),
                 'Unexpected Boolean switch encoding')
            for branch in detail['branches']:
                audit_block(branch, selected, literal_id)
        elif kind == 'Call':
            call = detail['call']
            must(call['func']['Regular']['kind'] == {'Fun': selected} and call['safety'] == 'Inherit',
                 'Unexpected resource roll call target or safety')
            unwind = [line['kind'] for line in detail['on_unwind']['statements']]
            must(unwind and unwind[-1] == 'UnwindResume' and
                 all(tag(value)[0] == 'StorageDead' for value in unwind[:-1]), 'Unexpected unwind continuation')
        elif kind == 'Assign':
            audit_assignment(detail, literal_id)
        else:
            raise ValueError(f'Unsupported resource roll statement: {kind}')


def audit_capture(llbc, source, target):
    data = json.loads(llbc.read_bytes())
    module = data['translated']
    must(data['has_errors'] is False and data['charon_version'] == '0.1.338' and module['preset'] == 'Aeneas',
         'Expected successful capture with the pinned Charon schema')
    must(module['crate_name'] == PATH[0] and module['runtime_checks'] == RUNTIME_CHECKS['release'],
         'Expected a release capture of the production crate')
    targets = module['target_information']
    must(len(targets) == 1 and targets[0]['key'] == target and targets[0]['value']['target_pointer_size'] == 8,
         f'Expected a 64-bit {target} capture')
    entries = {}
    contents = source.read_bytes().decode('utf-8')
    source_paths = {str(source.resolve()), 'src/mapgen/resource_rolls.rs'}
    files = {f['id']: f for f in module['files'] if f}
    for root in ROOTS:
        (entry,) = [decl for decl in module['fun_decls'] if decl and decl['item_meta']['name'] == path_of(root)]
        item = entry['item_meta']
        file = files[item['span']['Untagged']['data']['file_id']]
        must(item['is_local'] and not item['is_extern'] and not item['has_errors'] and
             file['name'].get('Local') in source_paths and file['contents'] == contents,
             f'Missing production source binding for {root}')
        sig = entry['signature']
        must(not sig['is_unsafe'] and sig['abi'] == 'Rust' and not sig['is_variadic'],
             f'Expected safe fixed-arity Rust entry: {root}')
        entries[root] = entry
    (literal,) = [decl for decl in module['global_decls'] if decl and
                  decl['item_meta']['name'] == [*path_of('field'), {'Builtin': ['PromotedConst', 0]}]]
    must(literal['value']['Value'][1]['kind'] == {'Str': 'fruit'}, 'Unexpected field tag literal')
    for entry in entries.values():
        audit_block(entry['body']['Structured']['body'], entries['selected']['def_id'], literal['def_id'])


def extract_program(pretty):
    sections = {}
    for section in pretty.split('// Full name: ')[1:]:
        full_name, _, body = section.partition('\n')
        if full_name in {*(PREFIX + root for root in ROOTS), 'core::option::Option'}:
            definition = re.match(r'^.*?^\}', body, re.M | re.S)
            must(definition is not None, f'Missing body of {full_name}')
            text = definition[0]
        elif full_name == PREFIX + 'field::{promoted_const}':
            text = body.splitlines()[0]
        else:
            continue
        must(full_name not in sections, f'Duplicate resource roll entry {full_name}')
        sections[full_name] = text
    return sections


def render_capture(llbc, source, charon, out, target):
    audit_capture(llbc, source, target)
    pretty = subprocess.check_output([charon, 'pretty-print', '--hide-storage-statements', llbc], text=True)
    (out / 'ResourceRolls.pretty.txt').write_text(pretty)
    must(extract_program(pretty) == extract_program(REVIEWED.read_text()), SNAPSHOT_ERROR)
    (out / 'CapturedResourceRolls.lean').write_text(MODEL)


def main():
    parser = argparse.ArgumentParser(description='Validate and lower release resource roll LLBC')
    for name in ('llbc', 'source', 'charon', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--target', default='x86_64-unknown-linux-gnu')
    args = parser.parse_args()
    render_capture(args.llbc, args.source, args.charon, args.out, args.target)


if __name__ == '__main__':
    main()
