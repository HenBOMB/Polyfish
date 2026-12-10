import hashlib


MODULE_END = b"\nfn tribe_to_climate("
CALLER_START = b"\nfn generate_map(settings: MapGenSettings, profile: MapgenProfile) -> GameState {\n"
CALLER_END = b"\n    // Tiny Island Villages (Pangea/Continents/WaterWorld)\n"
REVIEWED_MODULES = "3c652ec724bacb5774071d814ed2da62a2c300349b8625b40c5c56c845ddf801"
REVIEWED_CALLER = "f3111811dbe18f4586cae9e7610011afa613700d560fe8bb5e8acde2affe3e0f"
REVIEWED_WRAPPER = "1d840713d8ccb95e05533f1a708db825993ad5e2772080d0cf7f420a83555acb"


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
