import hashlib


START = b"    // Overlapping village areas and the fairness pass can add resources after a capital's roll.\n"
END = b"    // --- Symmetric Map Preset (CreateFromPreset / Competitive 1v1 Mirroring) ---\n"
REVIEWED_DISPATCH = "283289ecbdb85b6b2d7f7193c81e1b14962890f2006fe82d1aebb54fd39ac07f"
REVIEWED_WRAPPER = "e263da652f82e962368c005bb00cef63987678e78b6006fa00b26f52dbff45d6"


def check_late_feature_sources(generator: bytes, wrapper: bytes) -> None:
    declarations = b"\nmod fairness;\nmod late_features;\nmod lighthouses;\n"
    if generator.count(declarations) != 1 or generator.count(START) != 1 or generator.count(END) != 1:
        raise ValueError("Expected the reviewed generator late-feature boundaries and declaration")
    dispatch, end, _ = generator.partition(START)[2].partition(END)
    if not end or hashlib.sha256(dispatch).hexdigest() != REVIEWED_DISPATCH:
        raise ValueError("Reviewed generator late-feature dispatch changed")
    production = wrapper.partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(production).hexdigest() != REVIEWED_WRAPPER:
        raise ValueError("Reviewed late-feature wrapper changed")
