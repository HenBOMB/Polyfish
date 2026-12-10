import re


def start_board_sources(generator):
    flags = re.MULTILINE | re.DOTALL
    generator_body = re.search(r"^fn generate_map\([^\n]*\{\n(.*?)^\}",
                               generator.read_text(encoding="utf-8"), flags)
    prefix = generator.parent / "mapgen/start_board.rs"
    prefix_body = re.search(r"^pub\(super\) fn initialize\(.*?\{\n(.*?)^\}",
                            prefix.read_text(encoding="utf-8"), flags)
    return tuple(" ".join(body[1].split()) if body else "" for body in (generator_body, prefix_body))


def start_board_dispatch_is_bound(generator_body):
    launch = (
        "let start_board::InitialBoard { size, tile_count, mut map, mut is_land, mut capital_cells, "
        "mut village_map, } = start_board::initialize( settings.size, settings.map_type, &settings.tribes, "
    )
    return generator_body.count(launch) == 1


def start_board_calls_are_bound(generator_body, prefix_body):
    board = "let (size, tile_count, mut map, mut is_land) = board_init::initial_board(map_size);"
    return start_board_dispatch_is_bound(generator_body) and prefix_body.count(board) == 1
