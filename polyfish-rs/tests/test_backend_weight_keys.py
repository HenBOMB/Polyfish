#!/usr/bin/env python3
"""Check the MPSGraph checkpoint-key contract without Apple hardware.

Read the names requested by the Rust graph and compare them with the parity
fixture and the state dict produced by init_model.py.
"""
import json
import os
import re
import struct
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import torch  # noqa: F401

    import train

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - exercised only on a torch-less runner
    HAVE_TORCH = False
    train = None

METAL_NETWORK = "src/ai/metal_network.rs"
METAL_PARITY = "examples/metal_parity.rs"
# Helpers that take a weight *prefix* and load `<prefix>.weight` + `<prefix>.bias`.
PAIR_HELPERS = ("linear", "conv2d", "group_norm")
# Helpers that take a full tensor name.
BARE_HELPERS = ("const_natural", "const_shape", "get")
CALL = re.compile(r"self\.(" + "|".join(PAIR_HELPERS + BARE_HELPERS) + r")\s*\(")
LIT = re.compile(r'"([^"]+)"')


def _read(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return f.read()


def _arglist(src, open_paren):
    """Text between a call's parens, respecting nesting and string literals."""
    depth, i, n = 0, open_paren, len(src)
    while i < n:
        c = src[i]
        if c == '"':
            i += 1
            while i < n and src[i] != '"':
                i += 2 if src[i] == "\\" else 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return src[open_paren + 1 : i]
        i += 1
    raise AssertionError("unbalanced call expression")


def required_keys(rel):
    """Every safetensors key this backend loads by name."""
    src = _read(rel)
    n_blocks = int(re.search(r"NUM_RES_BLOCKS: usize = (\d+)", src).group(1))
    # `let p = format!("res_blocks.{i}")` and friends.
    binds = dict(re.findall(r'let\s+(\w+)\s*=\s*format!\("([^"]+)"\)', src))
    keys = set()
    for m in CALL.finditer(src):
        helper = m.group(1)
        args = _arglist(src, m.end() - 1)
        lit = LIT.search(args)
        if lit is None:
            continue  # argument is a variable: a generic helper forwarding a prefix
        name = lit.group(1)
        for var, expansion in binds.items():
            name = name.replace("{" + var + "}", expansion)
        if "{prefix}" in name:
            continue  # inside a helper body; the caller supplies the prefix
        expanded = (
            [name.replace("{i}", str(i)) for i in range(n_blocks)]
            if "{i}" in name
            else [name]
        )
        for key in expanded:
            assert "{" not in key, f"unresolved format placeholder {key!r} in {rel}"
            if helper in PAIR_HELPERS:
                keys.update((key + ".weight", key + ".bias"))
            else:
                keys.add(key)
    assert keys, f"extracted no weight keys from {rel} — the parser has drifted"
    return keys


def parity_table_keys(rel):
    """The key set declared by the parity example."""
    src = _read(rel)
    body = src[src.index("fn expected_shapes()") :]
    body = body[: body.index("\nfn ", 1)]
    keys = set(re.findall(r'"([A-Za-z_][A-Za-z_0-9.]*)"\s*\.into\(\)', body))
    leaves = re.findall(r'\(\s*"([a-z0-9_.]+)"\s*,\s*vec!', body)
    n_blocks = int(re.search(r"RES_BLOCKS: usize = (\d+)", src).group(1))
    for i in range(n_blocks):
        keys.update(f"res_blocks.{i}.{leaf}" for leaf in leaves)
    return keys


def init_model_state_dict_keys():
    """Key set of the model `init_model.py` writes, built the way it builds it."""
    src = _read("init_model.py")
    dims = {
        name: int(re.search(rf"^\s*{name} = (\d+)", src, re.M).group(1))
        for name in ("MAP_SIZE", "SPATIAL_CHANNELS", "PLAYER_STATE_DIM")
    }
    model = train.PolyZeroNet(
        dims["SPATIAL_CHANNELS"], dims["PLAYER_STATE_DIM"], dims["MAP_SIZE"], dims["MAP_SIZE"]
    )
    return set(model.state_dict().keys())


def safetensors_header_keys(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return {k for k in header if k != "__metadata__"}


class BackendKeyContractTest(unittest.TestCase):
    def test_metal_does_not_look_up_batchnorm_keys(self):
        keys = required_keys(METAL_NETWORK)
        offenders = sorted(key for key in keys if re.search(r"(^|\.)bn\d", key))
        self.assertEqual(offenders, [])

    def test_metal_parity_covers_exactly_what_the_backend_loads(self):
        self.assertEqual(parity_table_keys(METAL_PARITY), required_keys(METAL_NETWORK))

    @unittest.skipUnless(HAVE_TORCH, "building the reference state_dict requires torch")
    def test_every_required_key_exists_in_a_fresh_model(self):
        available = init_model_state_dict_keys()
        self.assertEqual(sorted(required_keys(METAL_NETWORK) - available), [])

    def test_every_required_key_exists_in_the_local_checkpoint(self):
        """Same contract against the real model.safetensors when one is present.
        It is gitignored, so this skips in CI and covers a dev box instead."""
        path = os.path.join(ROOT, "model.safetensors")
        if not os.path.exists(path):
            self.skipTest("model.safetensors not present")
        available = safetensors_header_keys(path)
        self.assertEqual(sorted(required_keys(METAL_NETWORK) - available), [])


if __name__ == "__main__":
    unittest.main()
