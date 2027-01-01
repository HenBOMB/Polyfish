#include <metal_stdlib>
using namespace metal;

// NCHW feedback planes from the visible tile fields used by recursive_feedback.encode.
inline void encode_tile(device float *out, device const float *tile) {
    for (uint k = 0; k < 9; ++k)
        out[121*k] = float(k == uint(tile[0]));
    for (uint k = 0; k < 6; ++k) {
        out[121*(9+k)] = float((uint(tile[1]) >> k) & 1);
        out[121*(15+k)] = float((uint(tile[2]) >> k) & 1);
    }
    for (uint k = 0; k < 3; ++k) {
        out[121*(21+k)] = float(k == uint(tile[3]));
        out[121*(24+k)] = float(k == uint(tile[4]));
    }
    for (uint k = 0; k < 10; ++k)
        out[121*(27+k)] = float(k == uint(tile[5]));
    for (uint k = 0; k < 16; ++k)
        out[121*(37+k)] = tile[6+k];
}

// Fetch the four learned action embeddings and two local features once per edge.
kernel void action_inputs(
    device float *inputs, device float *local, device float *src, device float *dst,
    device const float *h, device const long *moves,
    device const float *kinds, device const float *sources,
    device const float *targets, device const float *options,
    uint i [[thread_position_in_grid]]) {
    uint r = i / 121, t = i % 121;
    device const long *m = moves + 4*r;
    src[i] = float(t == m[1]);
    dst[i] = float(t == m[2]);
    if (t < 16) {
        inputs[r*80+t] = kinds[m[0]*16+t];
        inputs[r*80+16+t] = sources[m[1]*16+t];
        inputs[r*80+32+t] = targets[m[2]*16+t];
    }
    if (t < 32) {
        inputs[r*80+48+t] = options[m[3]*32+t];
        device const float *channel = h + (r*32+t)*121;
        local[r*64+t] = m[1] < 121 ? channel[m[1]] : 0.f;
        local[r*64+32+t] = m[2] < 121 ? channel[m[2]] : 0.f;
    }
}

kernel void update_board(
    device float *current, device const float *mem, device const float *previous,
    device const long *parent, device const long *moves,
    uint i [[thread_position_in_grid]]) {
    uint r = i / 121, t = i % 121;
    device float *out = current + r * 53 * 121 + t;
    if (t == moves[4*r+1] || t == moves[4*r+2]) {
        encode_tile(out, mem + 23*i);
    } else {
        device const float *old = previous + uint(parent[r]) * 53 * 121 + t;
        for (uint k = 0; k < 53; ++k)
            out[121*k] = old[121*k];
    }
}

kernel void endpoints(
    device float *h, device float *z, device const float *maps, device const float *summaries,
    device const long *ids, uint i [[thread_position_in_grid]]) {
    constexpr uint channels = 32 * 121;
    uint row = i / channels, k = i % channels;
    uint src = uint(ids[row]);
    h[i] = maps[src * channels + k];
    if (k < 256)
        z[row * 256 + k] = summaries[src * 256 + k];
}

kernel void difference(
    device float *delta, device const float *values, device const long *ids,
    constant int &rows, constant int &width, uint i [[thread_position_in_grid]]) {
    uint r = i / width, k = i % width;
    delta[i] = values[ids[r]*width + k] - values[ids[rows+r]*width + k];
}
