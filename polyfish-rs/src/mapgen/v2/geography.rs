use super::*;

pub(super) fn offshore(w: i32, sym: bool, x: i32, y: i32) -> bool {
    let count = match w {
        11 => 0,
        14 => 1,
        16 => 2,
        18 => 3,
        20 => 4,
        _ => 9,
    };
    let row = (w + 2) / 4 + 2;
    if y == row && x >= 2 {
        return (x - 2) % 3 == 0 && (x - 2) / 3 < if sym { count / 2 } else { count };
    }
    let back = w - 3 - x;
    sym && y == w - 1 - row && back >= 0 && back % 3 == 0 && back / 3 < count / 2
}

impl Plan {
    fn land(&self, axes: &Frame, x: i32, y: i32) -> bool {
        let w = self.width;
        match self.kind {
            MapType::Drylands => true,
            MapType::Continents => {
                let depth = (w + 2) / 4;
                (x > 0 && x < w - 1 && (y < depth || y >= w - depth))
                    || (w == 11 && self.homes.len() == 6 && x == 5 && y == 5)
                    || offshore(w, self.symmetric, x, y)
            }
            _ => water_shapes::land(
                self.kind,
                w,
                axes.x1,
                axes.middle,
                self.homes.len(),
                self.symmetric,
                x,
                y,
            ),
        }
    }

    pub(super) fn seeded_site(&self, pos: Coords) -> bool {
        let w = self.width;
        let x = pos.x;
        let y = pos.y;
        match self.kind {
            MapType::Drylands => false,
            MapType::Continents => {
                let opposite = w - 3;
                let mid = if y == 2 { w / 2 } else { w - 1 - w / 2 };
                ((x == 2 || x == mid || x == opposite) && (y == 2 || y == opposite))
                    || (w == 11 && self.homes.len() == 6 && x == 5 && y == 5)
                    || offshore(w, self.symmetric, x, y)
            }
            _ => {
                let n = self.homes.len();
                let f = Frame::axes(w, n >= 5, self.symmetric, self.kind);
                water_shapes::settlement(self.kind, w, f.x1, f.middle, n, self.symmetric, x, y)
            }
        }
    }

    pub(super) fn surface(&self, key: i32, biome: TerrainType) -> TerrainType {
        if matches!(self.kind, MapType::Drylands) {
            return biome;
        }
        let w = self.width;
        let pos = Coords::from_index(key, w);
        let (x, y) = (pos.x, pos.y);
        let f = Frame::axes(w, self.homes.len() >= 5, self.symmetric, self.kind);
        if self.land(&f, x, y) {
            if self.seeded_site(pos) {
                TerrainType::Field
            } else {
                biome
            }
        } else if self.land(&f, x - 1, y)
            || self.land(&f, x + 1, y)
            || self.land(&f, x, y - 1)
            || self.land(&f, x, y + 1)
        {
            TerrainType::Water
        } else {
            TerrainType::Ocean
        }
    }

    // The two home banks and their channels belong to the layout, independent of mutable plots.
    pub(super) fn output(&self, fields: &Fields, key: i32) -> Plot {
        let mut plot = self.read(fields, key);
        if matches!(self.kind, MapType::Continents) {
            let pos = Coords::from_index(key, self.width);
            plot.ground = bank(self.width, pos, plot.ground);
        }
        plot
    }
}

pub(super) fn bank(w: i32, pos: Coords, terrain: TerrainType) -> TerrainType {
    let depth = (w + 2) / 4;
    if pos.y == depth || pos.y == w - depth - 1 {
        TerrainType::Water
    } else if pos.x > 0 && pos.x < w - 1 && (pos.y < depth || pos.y >= w - depth) {
        match terrain {
            TerrainType::Water | TerrainType::Ocean => TerrainType::Field,
            _ => terrain,
        }
    } else {
        terrain
    }
}
