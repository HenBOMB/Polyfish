import hashlib
import re


CHOOSER_CALLS = (
    'settlement_resources::visit_all(&mut map, &village_map, tile_count, size, &mut rng);'
)
REVIEWED_CHOOSER = "9d7ec0d40e233daffa84ead4d222329688b7e5df061df0d225b5060e8a14045f"
REVIEWED_VISIT_LOOP = "46736841496e052962bc99d884711f6875a9bedd10b964e10331b6377cc71bcd"


def check_settlement_resource_loop_source(generator, loop):
    generator_text = generator.read_text(encoding='utf-8')
    function = re.search(r'^fn generate_map\([^\n]*\{\n(.*?)^\}', generator_text, re.M | re.S)
    calls = ' '.join(re.sub(r'^ +//[^\n]*', '', function[1], flags=re.M).split()) if function else ''
    if generator_text.count('\nmod settlement_resources;\n') != 1 or calls.count(CHOOSER_CALLS) != 1:
        raise ValueError('Missing the reviewed resource preparation and chooser calls in generate_map')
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
