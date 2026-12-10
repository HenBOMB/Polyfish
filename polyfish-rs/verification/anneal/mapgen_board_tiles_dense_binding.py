import hashlib

from mapgen_aeneas_completion import COMPLETION_HELPERS, LANES
from mapgen_release_capital_binding import REVIEWED_GATE_FILES, SHARED_HELPERS, helper_digest
from mapgen_release_village_binding import REVIEWED_COMPLETION_HELPERS, REVIEWED_GATE as REVIEWED_CAPTURE
from mapgen_resource_roll_binding import REVIEWED_SETUP
from mapgen_structure_tag_binding import REVIEWED_HELPERS


BOARD_TILES_DENSE_CLAIM = (
    "In the pinned Cargo release capture of the production library for "
    "`x86_64-unknown-linux-gnu` with default features, the dense `BoardTiles` initializer helper "
    "returns an empty row vector. When stored keys equal their zero-based positions, "
    "appending at the current length with fewer than 900 rows returns no previous payload "
    "and preserves the positional invariant. For signed 32-bit keys from 0 through 900, "
    "lookup returns the optional payload at the corresponding position and mutable misses preserve all rows. "
    "Given the positional invariant and an occupied position in that range, a mutable hit "
    "returns the current payload and updating the borrow changes only that payload. "
    "Replacement insertion under the same premises returns the previous payload and changes only that payload. "
    "The results rely on the pinned compiler, Charon, Aeneas, and its slice and vector models "
    "with successful allocation. Wrapper default construction and forwarding are bound by source review only. "
    "Sparse fallback, real `IndexMap` operations, and actual generator execution or reachability "
    "of these helpers remain separate proof obligations."
)
NAMESPACE = "BoardTilesDenseProof"
THEOREMS = tuple(f"{NAMESPACE}.{name}" for name in (
    "empty_exact", "get_exact", "key_at_slot", "get_mut_exact", "get_mut_miss", "append_exact", "replace_exact",
))
EVIDENCE = "aeneas-board-tiles-dense-release-evidence"
REVIEWED_SOURCE = "d4e5ce9ef93b9e884f3be3a4ad5ea319acffb872161ab40c2c4b453a592716bb"
REVIEWED_WRAPPER = "49b30e495f3db7fbb7cc57748ac5b73804e966225c4d3edb5ccee5d4b889704f"
REVIEWED_PROOF = "90884556e43dd113f8ca8e9f7b8f3e61276e3630b2c13daeab6289c8107d0ccc"
REVIEWED_GATE = "4f78a91ce2941a583d944e4b5a1baa91e5796a7fee93270c82cc467a6b65bed6"


def check_board_tiles_dense_binding(links, repo, gate, workflow, check_lean_audits):
    wrapper = repo / "polyfish-rs/src/states/board_tiles.rs"
    source = wrapper.with_suffix("") / "indexed.rs"
    geometry = gate.parent
    proof = geometry / "BoardTilesDenseProof.lean"
    expected_links = [
        ("Dense tile helpers", source),
        ("`BoardTiles` reviewed wrapper", wrapper),
        *((f"`{name}`", proof) for name in THEOREMS),
        ("Aeneas gate", gate),
        ("CI workflow", workflow),
    ]
    if links != expected_links:
        raise ValueError("The dense BoardTiles claim must link the production helpers, reviewed wrapper, "
                         "audited theorems and release gate")
    check_lean_audits(proof, NAMESPACE, set(THEOREMS), "dense BoardTiles")
    reviewed = (
        (source, REVIEWED_SOURCE, "production dense BoardTiles helpers"),
        (wrapper, REVIEWED_WRAPPER, "dense BoardTiles wrapper forwarding"),
        (proof, REVIEWED_PROOF, "dense BoardTiles theorem or premises"),
        (gate, REVIEWED_GATE, "dense BoardTiles release capture, proof or mutation binding"),
        (geometry / "verify_village_release.py", REVIEWED_CAPTURE, "dense BoardTiles release capture helper"),
        (geometry / "verify_capital_release.py", REVIEWED_GATE_FILES["verify_capital_release.py"],
         "dense BoardTiles release target and checks"),
        (repo / ".github/actions/setup-aeneas/action.yml", REVIEWED_SETUP, "dense BoardTiles toolchain setup"),
    )
    for path, digest, label in reviewed:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reviewed {label} changed")
    if helper_digest(geometry / "verify.py", SHARED_HELPERS | {"compile_model", "parse_gate_args"}) != REVIEWED_HELPERS:
        raise ValueError("Reviewed dense BoardTiles capture or proof helper changed")
    completion = geometry.parents[1] / "anneal/mapgen_aeneas_completion.py"
    if (
        LANES["release-independent"].count(EVIDENCE) != 1
        or LANES["release"].count(EVIDENCE) != 1
        or EVIDENCE in LANES["development"]
        or hashlib.sha256((geometry / "verify_completion.py").read_bytes()).hexdigest()
        != REVIEWED_GATE_FILES["verify_completion.py"]
        or helper_digest(completion, COMPLETION_HELPERS) != REVIEWED_COMPLETION_HELPERS
    ):
        raise ValueError("The dense BoardTiles claim requires current-attempt release-independent completion evidence")
