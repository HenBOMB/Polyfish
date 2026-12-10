import json


INTEGER_MODE = {'development': 'Panic', 'release': 'Wrap'}
RUNTIME_CHECKS = {
    profile: {'ub_checks': checked, 'overflow_checks': checked, 'contract_checks': False}
    for profile, checked in (('development', True), ('release', False))
}
CAST_TYPES = ({'Integer': {'Signed': 'I32'}}, {'Integer': {'Signed': 'I64'}}, {'Float': 'F64'})


def must(test, message):
    if not test:
        raise ValueError(message)


def tag(value):
    must(isinstance(value, dict) and len(value) == 1, f'Invalid LLBC variant {value}')
    return next(iter(value.items()))


def local(place):
    variant, index = tag(place['kind'])
    must(variant == 'Local' and type(index) is int, 'Expected scalar local')
    return index


def operand(value, mbig):
    variant, detail = tag(value)
    if variant == 'Copy':
        place, evidence = detail
        local(place)
        must(tag(evidence)[0] in ('Value', 'Deduplicated'), 'Unexpected Copy evidence')
    elif variant == 'Move':
        local(detail)
    elif variant == 'Read':
        name, glob = tag(detail['kind'])
        must(name == 'Global' and glob['id'] == mbig, 'Only the MBIG global can be read')
    else:
        must(variant == 'Const' and tag(detail)[0] in ('Value', 'Deduplicated'), 'Unsupported operand')


def assignment(detail, mbig, operators):
    dest, rhs = detail
    local(dest)
    kind, args = tag(rhs)
    if kind == 'Use':
        value, assignment_kind = args
        must(assignment_kind == 'Yes', 'Unsupported assignment mode')
        operand(value, mbig)
    elif kind == 'UnaryOp':
        operator, value = args
        name, cast = tag(operator)
        must(name == 'Cast' and tag(cast)[0] == 'Scalar' and cast['Scalar'] in CAST_TYPES,
             f'Unsupported LLBC cast: {operator}')
        operand(value, mbig)
    elif kind == 'BinaryOp':
        operator, lhs, rhs = args
        must(operator in operators, f'Unsupported LLBC binary operation: {operator}')
        operand(lhs, mbig)
        operand(rhs, mbig)
    elif kind == 'Ref':
        name, projection = tag(args['place']['kind'])
        origin, field = projection
        must(args['kind'] == 'TwoPhaseMut' and name == 'Projection' and
             local(origin) == 1 and field == 'Deref', 'Unsupported borrow')
    else:
        raise ValueError(f'Unsupported LLBC assignment form: {kind}')


def audit_call(detail, callee):
    call = detail['call']
    kind, func = tag(call['func'])
    must(call['safety'] == 'Inherit' and kind == 'Regular' and func['kind'] == {'Fun': callee},
         'Unexpected LLBC call target or safety')
    args = call['args']
    must(len(args) == 1 and tag(args[0])[0] == 'Move', 'Expected single mutable receiver')
    local(args[0]['Move'])
    local(detail['dest'])
    unwind = [statement['kind'] for statement in detail['on_unwind']['statements']]
    must(unwind and unwind[-1] == 'UnwindResume' and
         all(tag(value)[0] == 'StorageDead' for value in unwind[:-1]),
         'Unsupported unwind continuation')


def audit_block(block, mbig, callee, operators, allow_switch):
    for instruction in block['statements']:
        value = instruction['kind']
        if value == 'Return':
            continue
        kind, detail = tag(value)
        if kind == 'Assign':
            assignment(detail, mbig, operators)
        elif kind == 'Borrowck':
            borrow_kind, place = tag(detail)
            must(borrow_kind == 'FakeRead', 'Unexpected borrow-check statement')
            local(place)
        elif kind == 'Call':
            audit_call(detail, callee)
        elif kind == 'Switch':
            must(allow_switch and len(detail['branches']) == 2, 'Unexpected branch')
            switch = detail['data']
            local(switch['scrutinee']['Value']['Move'])
            (label, target), = switch['branches']
            must(label['Value'][1]['kind'] == {'Bool': False} and target == 1 and
                 switch['fallback'] == 0, 'Unexpected bool switch encoding')
            for branch in detail['branches']:
                audit_block(branch, mbig, callee, operators, allow_switch=False)
        else:
            must(kind in ('StorageLive', 'StorageDead') and type(detail) is int,
                 f'Unsupported LLBC statement: {kind}')


def named(declarations, crate, name):
    results = []
    for decl in declarations:
        if decl is None:
            continue
        path = decl['item_meta']['name']
        if (path[:2] == [{'Ident': [crate, 0]}, {'Ident': ['dotnet_rng', 0]}]
                and path[-1] == {'Ident': [name, 0]}):
            results.append(decl)
    must(len(results) == 1, f'Expected one captured {name}')
    return results[0]


def audit_capture(llbc, rust_source, relative_to=None, *, profile='development', target=None, crate_name=None):
    data = json.loads(llbc.read_bytes())
    module = data['translated']
    must(not data['has_errors'] and data['charon_version'] == '0.1.338' and module['preset'] == 'Aeneas',
         'Expected successful capture with the pinned Charon schema')
    must(module['runtime_checks'] == RUNTIME_CHECKS[profile], f'Unexpected {profile} runtime checks in the capture')
    if target is not None:
        targets = module['target_information']
        must(len(targets) == 1 and targets[0]['key'] == target and targets[0]['value']['target_pointer_size'] == 8,
             f'Expected a 64-bit {target} capture')
    crate = module['crate_name']
    if crate_name is not None:
        must(crate == crate_name, f'Expected capture of library {crate_name}')
    mode = INTEGER_MODE[profile]
    operators = ('Le', {'Sub': mode}, {'Add': mode}, {'Mul': 'Wrap'}, {'Div': 'UB'})
    files = {f['id']: f for f in module['files'] if f is not None}
    funcs = module['fun_decls']
    sample = named(funcs, crate, 'sample')
    draw = named(funcs, crate, 'next_range')
    internal = named(funcs, crate, 'internal_sample')
    mbig = named(module['global_decls'], crate, 'MBIG')['def_id']
    source_paths = {str(rust_source)}
    if relative_to is not None:
        source_paths.add(str(rust_source.relative_to(relative_to)))
    source_bytes = rust_source.read_bytes()
    for function, callee in ((sample, internal), (draw, sample)):
        meta = function['item_meta']['span']['Untagged']['data']
        file = files[meta['file_id']]
        must(file['name'].get('Local') in source_paths and file['contents'].encode('utf-8') == source_bytes,
             'Captured method is missing the intended Rust source bytes')
        signature = function['signature']
        must(not signature['is_unsafe'] and signature['abi'] == 'Rust' and not signature['is_variadic'],
             'Expected safe, fixed-arity Rust methods')
        audit_block(function['body']['Structured']['body'], mbig, callee['def_id'], operators, function is draw)
