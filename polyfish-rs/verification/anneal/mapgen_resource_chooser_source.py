import hashlib
import re


CHOOSER_CALLS = (
    'rng = post_settlement::run( &mut map, &village_map, &capital_cells, &is_land, '
    'tile_count, size, settings.size, settings.map_type, settings.version, shape_water, rng, );'
)
VISIT_CALL = 'settlement_resources::visit_all(map, village_map, tile_count, size, &mut rng);'
REVIEWED_CHOOSER = "9d7ec0d40e233daffa84ead4d222329688b7e5df061df0d225b5060e8a14045f"
REVIEWED_VISIT_LOOP = "1216769c584982ae6a5cb770fc4765cb344623a37fb8db5d4716b1ca13a32c65"
REVIEWED_RESOURCE_WRITER = "7ed92488edc96fb41b332f7e699e745ca59d2d64d4f7c40abd16f109fac4b4b0"


def check_settlement_resource_loop_source(generator, loop):
    generator_text = generator.read_text(encoding='utf-8')
    function = re.search(r'^fn generate_map\([^\n]*\{\n(.*?)^\}', generator_text, re.M | re.S)
    calls = ' '.join(re.sub(r'^ +//[^\n]*', '', function[1], flags=re.M).split()) if function else ''
    if generator_text.count('\nmod settlement_resources;\n') != 1 or calls.count(CHOOSER_CALLS) != 1:
        raise ValueError('Missing the reviewed resource preparation and chooser calls in generate_map')
    continuation = loop.with_name('post_settlement.rs').read_text(encoding='utf-8')
    if continuation.count(VISIT_CALL) != 1:
        raise ValueError('Missing the reviewed settlement visit call in the post-settlement continuation')
    source = loop.read_bytes().partition(b'#[cfg(test)]')[0]
    if hashlib.sha256(source).hexdigest() != REVIEWED_VISIT_LOOP:
        raise ValueError('Reviewed settlement collector and visit-loop call site changed')


def check_resource_chooser_source(generator, chooser):
    check_settlement_resource_loop_source(generator, chooser.with_name('settlement_resources.rs'))
    if generator.read_text(encoding='utf-8').count('\nmod resource_chooser;\n') != 1:
        raise ValueError('Missing the reviewed resource chooser module declaration')
    source = chooser.read_bytes().partition(b'#[cfg(test)]')[0]
    if hashlib.sha256(source).hexdigest() != REVIEWED_CHOOSER:
        raise ValueError('Reviewed production resource chooser wiring changed')
    return source.decode('utf-8')


def check_settlement_resource_bridge_source(generator, loop, writer):
    check_settlement_resource_loop_source(generator, loop)
    source = writer.read_bytes().partition(b'#[cfg(test)]')[0]
    if hashlib.sha256(source).hexdigest() != REVIEWED_RESOURCE_WRITER:
        raise ValueError('Reviewed settlement resource writer and explicit borrow dispatch changed')
