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
        "village_map, } = start_board::initialize( settings.size, settings.map_type, &settings.tribes, "
    )
    return generator_body.count(launch) == 1


def start_board_calls_are_bound(generator_body, prefix_body):
    board = "let (size, tile_count, mut map, mut is_land) = board_init::initial_board(map_size);"
    return start_board_dispatch_is_bound(generator_body) and prefix_body.count(board) == 1


def start_board_generator_is_bound(path):
    source = path.read_text(encoding="utf-8")
    if len(re.findall(r"^mod start_board;$", source, re.M)) != 1:
        return False
    prefix = " ".join(re.sub(r"//[^\n]*", "", source).split())
    boundary = (
        "fn generate_map(settings: MapGenSettings, profile: MapgenProfile) -> Option<players::Prepared> { "
        "let mut rng = DotNetRandom::new(start_board::rng_seed(settings.seed)); "
        "let start_board::InitialBoard { size, tile_count, mut map, mut is_land, mut capital_cells, "
        "village_map, } = start_board::initialize( settings.size, settings.map_type, &settings.tribes, "
        '&mut |low, high| rng.next_range(low, high), &|| "capital".to_string(), );'
    )
    return prefix.count(boundary) == 1
