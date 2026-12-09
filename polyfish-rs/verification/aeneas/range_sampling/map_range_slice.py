"""Translate the admitted Charon instructions for the two RNG methods."""
import re
import sys
from pathlib import Path

from audit_range_llbc import INTEGER_MODE


SCALAR = {'i32': 'I32', 'i64': 'I64', 'f64': 'Float', 'bool': 'Bool'}
CAST = {
    ('i32', 'i64'): 'IScalar.cast .I64',
    ('i64', 'i32'): 'IScalar.cast .I32',
    ('i32', 'f64'): 'signedToF64',
    ('i64', 'f64'): 'signedToF64',
    ('f64', 'i64'): 'f64ToI64',
}
BINOP = {
    ('<=', 'i64'): ('bool', False, lambda a, b: f'I64Le {a} {b}'),
    ('wrap.*', 'f64'): ('f64', False, lambda a, b: f'{a} * {b}'),
    ('ub./', 'f64'): ('f64', False, lambda a, b: f'{a} / {b}'),
}
INTEGER_OPS = {'-': 'rangeSub', '+': 'rangeAdd'}


def must(test, message):
    if not test:
        raise ValueError(message)


def rng_surface(source):
    patterns = (
        r"fn MBIG\(\) -> i32\n\{\n.*?\n\}\n",
        r"const MBIG: i32 = MBIG\(\)",
        r"pub struct DotNetRandom \{.*?\n\}",
        r"pub fn internal_sample[^\n]*\n\{\n.*?\n\}",
    )
    signature = tuple(re.findall(pattern, source, re.S) for pattern in patterns)
    must(all(len(item) == 1 for item in signature), 'missing or ambiguous RNG dependencies')
    return signature


def capture(source, name, args, result):
    heading = rf'// Full name: [\w]+::dotnet_rng::\{{DotNetRandom\}}::{name}\n'
    full = heading + rf"pub fn {name}<'_0>\(self: &'_0 mut DotNetRandom{args}\) -> {result}\n\{{\n(.*?)\n\}}"
    matches = re.findall(full, source, flags=re.S)
    must(len(matches) == 1, f'unsupported or missing signature for {name}')
    declarations, body = matches[0].split('\n\n', 1)
    types = {}
    for line in declarations.splitlines():
        match = re.fullmatch(r"    let (?:mut )?(\w+): (\w+|&'\d+ mut DotNetRandom); // .+", line)
        must(match is not None, f'unsupported local declaration {line}')
        local, ty = match.groups()
        must(local not in types and (ty in SCALAR or ty.endswith('mut DotNetRandom')), f'unknown type {line}')
        types[local] = ty
    must(types.get('_0') == result, 'wrong return type')
    return types, body


def translate(body, types, declared, call_name, call_result, outcome, indent='  ', receiver=False,
              *, integer_mode):
    lines = []
    aliases = set()
    has_return = False
    state = 'rng'
    reciprocal_divisor = None

    def emit(line):
        lines.append(indent + line)

    def atom(text):
        if match := re.fullmatch(r'(?:copy|move) (\w+)', text):
            var = match[1]
            must(var in declared and types[var] in SCALAR, f'unbound or non-scalar operand {text}')
            return f'v{var}', types[var]
        if text == 'read MBIG':
            return 'polyfish.dotnet_rng.MBIG', 'i32'
        if text == 'const 1f64':
            return '(Float.ofBits 0x3ff0000000000000)', 'f64'
        if text == 'const 0i64':
            return '0#i64', 'i64'
        raise ValueError(f'unsupported operand {text}')

    def bind(target, value, ty, monadic=False):
        must(types.get(target) == ty and target not in declared, f'wrong destination type for {target}')
        declared.add(target)
        emit(f'let v{target} : {SCALAR[ty]} {"←" if monadic else ":="} {value}')

    pending_unwind = False
    for line in body.splitlines():
        line = line.strip()
        if pending_unwind:
            must(line == '↳⚡ unwind_continue', f'unexpected call unwind {line}')
            pending_unwind = False
            continue
        must(not has_return, f'unreachable unexpected instruction {line}')
        if match := re.fullmatch(r'fake_read\((\w+)\)', line):
            must(match[1] in declared, f'fake read of unbound local {line}')
        elif line == 'return':
            must('_0' in declared, 'no returned value')
            has_return = True
            emit(f'ok (v_0, {state})')
        elif match := re.fullmatch(r'(\w+) = &two-phase-mut \(\*self\)', line):
            must(receiver and types[match[1]].endswith('mut DotNetRandom'), 'bad self borrow')
            must(not aliases, 'multiple simultaneous aliases')
            aliases.add(match[1])
        elif match := re.fullmatch(r"(\w+) = (\w+)<'\d+>\(move (\w+)\)", line):
            target, func, ref = match.groups()
            must(state == 'rng' and aliases == {ref} and func == call_name, f'unsupported call {line}')
            must(types[target] == call_result and target not in declared, f'wrong call return {line}')
            aliases.remove(ref)
            declared.add(target)
            emit(f'let (v{target}, updated) ← {outcome} {state}')
            state = 'updated'
            pending_unwind = True
        elif match := re.fullmatch(r'(\w+) = cast<(\w+)>\((.*)\)', line):
            target, to_type, operand = match.groups()
            value, from_type = atom(operand)
            bind(target, f'{CAST[(from_type, to_type)]} {value}', to_type)
            if operand == 'read MBIG' and to_type == 'f64':
                reciprocal_divisor = target
        elif match := re.fullmatch(
            r'(\w+) = ((?:copy|move|const) \w+) ((?:panic|wrap)\.[+-]|<=|wrap\.\*|ub\./) (.*)', line
        ):
            target, lhs, operator, rhs = match.groups()
            left, left_type = atom(lhs)
            right, right_type = atom(rhs)
            must(left_type == right_type, f'operand type mismatch {line}')
            must(operator != 'ub./' or (lhs == 'const 1f64' and call_name == 'internal_sample' and
                 rhs == f'move {reciprocal_divisor}'),
                 f"division outside sample's reciprocal {line}")
            mode, _, symbol = operator.partition('.')
            if symbol in INTEGER_OPS:
                must(mode == integer_mode and left_type == 'i64', f'unexpected integer operation {line}')
                bind(target, f'{INTEGER_OPS[symbol]} rangeWraps {left} {right}', 'i64', monadic=True)
            else:
                ty, monadic, expression = BINOP[(operator, left_type)]
                bind(target, expression(left, right), ty, monadic)
        elif match := re.fullmatch(r'(\w+) = (.*)', line):
            target, operand = match.groups()
            value, ty = atom(operand)
            bind(target, value, ty)
        else:
            raise ValueError(f'unsupported LLBC instruction {line}')
    must(not aliases and not pending_unwind, 'incomplete mutable call')
    return lines, has_return


def main(source, certified, *, profile='development'):
    integer_mode = INTEGER_MODE[profile].lower()
    must(rng_surface(source) == rng_surface(certified), 'range and verified RNG captures differ')
    must('_0 = const 2147483647i32\n    return' in rng_surface(source)[0][0],
         'expected the positive reciprocal denominator')
    types, sample = capture(source, 'sample', '', 'f64')
    samp, returns = translate(sample, types, set(), 'internal_sample', 'i32',
                             'DotNetRandom.internal_sample', receiver=True, integer_mode=integer_mode)
    must(returns, 'sample has no return')
    types, next_range = capture(source, 'next_range', ', min: i32, max: i32', 'i32')
    shape = re.fullmatch(r'(.*?)\n    if move (\w+) \{\n    \} else \{\n(.*?)\n    \}\n(.*)', next_range, re.S)
    must(shape is not None, 'unsupported range control flow')
    pre, condition, positive, degenerate = shape.groups()
    env = {'min', 'max'}
    setup, returns = translate(pre, types, env, None, None, None, integer_mode=integer_mode)
    must(not returns and condition in env and types[condition] == 'bool', 'invalid condition')
    no_draw, no_draw_returns = translate(degenerate, types, env.copy(), None, None, None, '    ',
                                         integer_mode=integer_mode)
    draw, draw_returns = translate(positive, types, env.copy(), 'sample', 'f64', 'sample', '    ', True,
                                   integer_mode=integer_mode)
    must(no_draw_returns and draw_returns, 'missing branch return')
    print('\n'.join([
        'import Rng', 'import FloatRangePrimitives', '', 'open Aeneas Aeneas.Std Result',
        'open polyfish.dotnet_rng', '', 'set_option backward.do.legacy true', '',
        'namespace CapturedFloatRange', '',
        f'def rangeWraps : Bool := {str(profile == "release").lower()}', '',
        'def I64Le (a b : I64) : Bool := decide (a ≤ b)', '',
        'def sample (rng : DotNetRandom) : Result (Float × DotNetRandom) := do',
        *samp, '', 'def nextRange (rng : DotNetRandom) (vmin vmax : I32) : Result (I32 × DotNetRandom) := do',
        *setup, f'  if v{condition} then', *no_draw, '  else', *draw, '',
        'end CapturedFloatRange',
    ]))


if __name__ == '__main__':
    main(Path(sys.argv[1]).read_text(), Path(sys.argv[2]).read_text())
