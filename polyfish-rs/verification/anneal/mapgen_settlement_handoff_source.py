import hashlib


MODULE_END = b"\nfn tribe_to_climate("
CALLER_START = b"\nfn generate_map(settings: MapGenSettings, profile: MapgenProfile) -> Option<players::Prepared> {\n"
CALLER_END = b"\n    // Tiny Island Villages (Pangea/Continents/WaterWorld)\n"
REVIEWED_MODULES = "fda87f8478e3f5af74549db4f692722b8a1b74e9805f5175cf8a0a9b68735bf9"
REVIEWED_CALLER = "6f2157c82832857708bd3f343e5c69ec229054c3c4db45702b9234a13e4e4844"
REVIEWED_WRAPPER = "8641987d46bb432f7888ca26bd93d128d1d27b444ae0861dc9673cf19f7be78a"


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
