use crate::types::MapType;

fn absolute(x: i32) -> i32 {
    if x < 0 { 0 - x } else { x }
}

fn lakes(w: i32, high: i32, sym: bool, x: i32, y: i32) -> bool {
    if x == 0 || x == w - 1 || y < 3 || y >= high {
        return true;
    }
    let shore_width = high + 1;
    if y == 3 || y == high - 1 {
        return x > shore_width;
    }
    let inner_rows = high - 5;
    let remaining = 30 * w * w / 100 - 2 * shore_width;
    if sym {
        absolute(2 * x - (w - 1)) * inner_rows >= remaining
    } else {
        (x - 1) * inner_rows + (y - 4) >= remaining
    }
}

fn arch_center(w: i32, middle: i32, n: usize, sym: bool, x: i32) -> bool {
    let width = if w == 30 {
        6
    } else if w == 11 && (n >= 5 || sym) {
        1
    } else {
        2
    };
    if sym {
        (w - width) / 2 <= x && x < (w + width) / 2
    } else {
        let end = if n >= 5 { middle } else { w / 2 };
        end - width < x && x <= end
    }
}

fn archipelago(w: i32, high: i32, middle: i32, n: usize, sym: bool, x: i32, y: i32) -> bool {
    if y < 1 || y >= w - 1 {
        return false;
    }
    let cut = (high + 2) / 2;
    if arch_center(w, middle, n, sym, x) {
        if n >= 5 {
            return absolute(y - cut) > 1 || (y == cut && x == middle);
        }
        if w == 11 {
            return if sym {
                y != 4 && y != 6
            } else {
                3 <= y && y <= 7
            };
        }
        return y != w / 2 - 1 && y != w / 2 && (w != 14 || !sym || 3 <= y && y <= 10);
    }
    let left_width = if w >= 18 || sym && w >= 14 { 3 } else { 2 };
    let right_width = if w >= 16 || sym && w >= 14 { 3 } else { 2 };
    (3 - left_width <= x && x <= 2 || high <= x && x < high + right_width)
        && y != cut
        && (!sym || y != w - 1 - cut)
}

fn world_duel(w: i32, high: i32, sym: bool, x: i32, y: i32) -> bool {
    if w == 11 {
        let top = absolute(y - 2);
        let bottom = absolute(y - high);
        let homes = ((x == 2) | (x == high)) & ((top <= 1) | (bottom <= 1));
        if sym {
            let wings = ((x == 1) | (x == high + 1)) & ((top == 1) | (bottom == 1));
            return homes | wings | ((x == 5) & (y == 5));
        }
        return homes | ((x == 5) & (3 <= y) & (y <= 6));
    }
    let reach = match w {
        14 => 3,
        16 => 4,
        18 => 5,
        20 => 6,
        _ => 11,
    };
    let central = match w {
        14 | 16 | 18 => 2,
        20 => 3,
        _ => 11,
    };
    let rim = (x == 1) | (x == 2) | (x == high) | (x == high + 1);
    let ends = ((1 <= y) & (y <= reach)) | ((w - 1 - reach <= y) & (y < w - 1));
    let center = ((x == w / 2 - 1) | (x == w / 2))
        & (w / 2 - central <= y)
        & (y < w / 2 + central)
        & ((w != 30) | ((y != 14) & (y != 15)));
    (rim & ends) | center
}

fn water_world(w: i32, high: i32, middle: i32, n: usize, sym: bool, x: i32, y: i32) -> bool {
    if n <= 4 {
        return world_duel(w, high, sym, x, y);
    }
    if y < 1 || y >= w - 1 {
        return false;
    }
    let wide = w == 30;
    x == 2
        || wide && x == 1
        || x == middle
        || wide && x == middle - 1
        || (x == high || wide && x == high + 1) && y != (high + 2) / 2 + 1
}

fn pangea_inset(w: i32) -> i32 {
    if w == 11 {
        2
    } else if w == 14 {
        3
    } else {
        4
    }
}

fn pangea_width(w: i32) -> i32 {
    match w {
        11 => 9,
        14 => 12,
        16 => 14,
        18 | 20 => 16,
        _ => 20,
    }
}

fn offshore(w: i32, n: usize, sym: bool, x: i32, y: i32) -> bool {
    let count = match w {
        11 => 0,
        14 => 1,
        16 => 2,
        18 => 3,
        20 => 4,
        _ => 9,
    };
    if w == 14 {
        return !sym && n < 5 && x == 5 && y == 1;
    }
    if y == 1 && x >= 2 {
        return (x - 2) % 3 == 0 && (x - 2) / 3 < if sym { count / 2 } else { (count + 1) / 2 };
    }
    let from_right = w - 3 - x;
    y == w - 2 && from_right >= 0 && from_right % 3 == 0 && from_right / 3 < count / 2
}

pub(super) fn land(
    kind: MapType,
    w: i32,
    high: i32,
    middle: i32,
    n: usize,
    sym: bool,
    x: i32,
    y: i32,
) -> bool {
    if x < 0 || y < 0 || x >= w || y >= w {
        return false;
    }
    match kind {
        MapType::Lakes => lakes(w, high, sym, x, y),
        MapType::Archipelago => archipelago(w, high, middle, n, sym, x, y),
        MapType::WaterWorld => water_world(w, high, middle, n, sym, x, y),
        MapType::Pangea | MapType::None => {
            let x0 = (w - pangea_width(w)) / 2;
            let y0 = pangea_inset(w);
            (x0 <= x && x < w - x0 && y0 <= y && y < w - y0)
                || kind == MapType::Pangea && offshore(w, n, sym, x, y)
        }
        _ => false,
    }
}

fn corner_row(w: i32, high: i32, sym: bool, y: i32) -> bool {
    if w == 11 && !sym {
        y == 1 || y == high + 1
    } else {
        y == 2 || y == high
    }
}

pub(super) fn settlement(
    kind: MapType,
    w: i32,
    high: i32,
    middle: i32,
    n: usize,
    sym: bool,
    x: i32,
    y: i32,
) -> bool {
    if x < 0 || y < 0 || x >= w || y >= w {
        return false;
    }
    match kind {
        MapType::Lakes => n <= 2 && (x == 2 || x == w - 3) && (y == 2 || y == w - 3),
        MapType::Archipelago if n >= 5 => x == middle && y == (high + 2) / 2,
        MapType::Archipelago | MapType::WaterWorld if n <= 4 => {
            let corner = corner_row(w, high, sym, y);
            let world = kind == MapType::WaterWorld;
            let extra = world & (n <= 2) & (w >= 18) & ((y == 5) | (y == w - 6));
            let outer = ((x == 2) | (x == high)) & (corner | extra);
            let center = if w != 11 {
                ((x == w / 2 - 1) & (y == w / 2 - 2))
                    | ((x == w / 2) & (y == w / 2 + 1))
                    | (world & (w == 30) & (((x == 14) & (y == 10)) | ((x == 15) & (y == 19))))
            } else {
                (x == 5) & ((y == 5) | (!sym & (y == 4)) | (sym & !world & ((y == 2) | (y == 8))))
            };
            (outer | center) && land(kind, w, high, middle, n, sym, x, y)
        }
        MapType::WaterWorld => x == high && y == (high + 2) / 2,
        MapType::Pangea => offshore(w, n, sym, x, y),
        _ => false,
    }
}
