import hashlib
import re


CHOOSER_CALLS = (
    'let village_positions = settlement_centers::collect(tile_count, &village_map); '
    'for &v in &village_positions { '
    'let tribe = map[v as usize] .tribe_affinity .unwrap_or(TribeType::Luxidoor); '
    'let primary_res = primary_resource(tribe); '
    'let mut current_res_count = resource_chooser::prepare(&map, v, size, primary_res); '
    'resources::visit_settlement(&mut map, v, size, &mut |inner, terrain| { '
    'resource_chooser::choose(&mut rng, &mut current_res_count, tribe, primary_res, inner, terrain) }); }'
)
REVIEWED_CHOOSER = "9d7ec0d40e233daffa84ead4d222329688b7e5df061df0d225b5060e8a14045f"


def check_resource_chooser_source(generator, chooser):
    generator_text = generator.read_text(encoding='utf-8')
    function = re.search(r'^fn generate_map\([^\n]*\{\n(.*?)^\}', generator_text, re.M | re.S)
    calls = ' '.join(re.sub(r'^ +//[^\n]*', '', function[1], flags=re.M).split()) if function else ''
    if generator_text.count('\nmod resource_chooser;\n') != 1 or calls.count(CHOOSER_CALLS) != 1:
        raise ValueError('Missing the reviewed resource preparation and chooser calls in generate_map')
    source = chooser.read_bytes().partition(b'#[cfg(test)]')[0]
    if hashlib.sha256(source).hexdigest() != REVIEWED_CHOOSER:
        raise ValueError('Reviewed production resource chooser wiring changed')
    return source.decode('utf-8')
