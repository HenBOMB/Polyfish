import hashlib


START = b"    // Guaranteed Starting Resources\n"
END = b"    // --- Symmetric Map Preset (CreateFromPreset / Competitive 1v1 Mirroring) ---\n"
REVIEWED_DISPATCH = "f6bb6d0b22e75984802e1163f7fb77739563a40c4104e4f0596dbc95da50cc43"
REVIEWED_CONTINUATION = "138aa0dc8ee684aa3234dfebbf26d8232e4ea08c3298bb08bebe467f547fe43d"
REVIEWED_WRAPPER = "e263da652f82e962368c005bb00cef63987678e78b6006fa00b26f52dbff45d6"


def check_late_feature_sources(generator: bytes, wrapper: bytes, continuation: bytes) -> None:
    declarations = b"\nmod fairness;\nmod late_features;\nmod lighthouses;\n"
    if (generator.count(declarations) != 1 or generator.count(b"\nmod post_settlement;\n") != 1
            or generator.count(START) != 1 or generator.count(END) != 1):
        raise ValueError("Expected the reviewed generator late-feature boundaries and declaration")
    dispatch, end, _ = generator.partition(START)[2].partition(END)
    if not end or hashlib.sha256(dispatch).hexdigest() != REVIEWED_DISPATCH:
        raise ValueError("Reviewed generator late-feature dispatch changed")
    if hashlib.sha256(continuation).hexdigest() != REVIEWED_CONTINUATION:
        raise ValueError("Reviewed post-settlement continuation changed")
    production = wrapper.partition(b"#[cfg(test)]")[0]
    if hashlib.sha256(production).hexdigest() != REVIEWED_WRAPPER:
        raise ValueError("Reviewed late-feature wrapper changed")
