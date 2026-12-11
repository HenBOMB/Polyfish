import hashlib


MODULE_END = b"\nfn tribe_to_climate("
CALLER_START = b"\nfn generate_map(settings: MapGenSettings, profile: MapgenProfile) -> GameState {\n"
CALLER_END = b"\n    // Tiny Island Villages (Pangea/Continents/WaterWorld)\n"
REVIEWED_MODULES = "aee31856efee9bba30657196ee499ccf3adeeddbbf32c34688791be330851b0e"
REVIEWED_CALLER = "9be1c75c07ec8d846f5653ca475e418377481f4b51452827dd0c792e5ccc8e3f"
REVIEWED_WRAPPER = "59ae77ac2cc3560489a4603ec538d8c908046ea9b65e7b811b5b3a5adccb5fc8"


def check_settlement_handoff_source(generator: bytes, wrapper: bytes) -> None:
    header, _, body = generator.partition(CALLER_START)
    if generator.count(CALLER_START) != 1 or body.count(CALLER_END) != 1:
        raise ValueError("Expected the reviewed Drylands settlement handoff caller boundaries")
    modules, _, _ = header.partition(MODULE_END)
    if header.count(MODULE_END) != 1 or hashlib.sha256(modules).hexdigest() != REVIEWED_MODULES:
        raise ValueError("Reviewed Drylands settlement handoff module declarations changed")
    caller, _, _ = body.partition(CALLER_END)
    if hashlib.sha256(caller).hexdigest() != REVIEWED_CALLER:
        raise ValueError("Reviewed Drylands settlement handoff caller prefix changed")
    if hashlib.sha256(wrapper).hexdigest() != REVIEWED_WRAPPER:
        raise ValueError("Reviewed Drylands settlement handoff wrapper changed")
