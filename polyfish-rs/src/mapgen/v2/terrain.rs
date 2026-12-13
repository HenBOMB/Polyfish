use super::*;
use crate::functions::get_chebyshev_distance as distance;

// Cumulative mountain and forest cutoffs per 10,000, rounded from the biome rates.
fn biome(tribe: TribeType, roll: i32) -> TerrainType {
    use TribeType::*;
    let (mountain, forest) = match tribe {
        XinXi | AiMo => (2100, 5591),
        Hoodrick => (700, 6864),
        Oumaji => (700, 1522),
        Kickoo | Elyrion => (700, 4809),
        Zebasi | Yadakk => (700, 2755),
        Cymanti => (1680, 5356),
        Aquarion => (1400, 3300),
        Bardur => (1400, 4440),
        _ => (1400, 5200),
    };
    if roll < mountain {
        TerrainType::Mountain
    } else if roll < forest {
        TerrainType::Forest
    } else {
        TerrainType::Field
    }
}

fn feature_allowed(water: bool, starfish: bool, left: i32) -> bool {
    if water { left > 0 } else { !starfish }
}

fn ruin_budget(width: i32) -> i32 {
    match width {
        11 => 4,
        14 => 5,
        16 => 7,
        18 => 9,
        20 => 11,
        _ => 23,
    }
}

impl Plan {
    fn affinity(&self, key: i32, rng: &mut DotNetRandom) -> TribeType {
        let mut best = 100;
        let mut climate = TribeType::Nature;
        let mut i = 0;
        while i < self.homes.len() {
            let home = &self.homes[i];
            let score = distance(key, home.start.capital, self.width) + rng.internal_sample() % 4;
            if score < best {
                best = score;
                climate = home.tribe;
            }
            i += 1;
        }
        climate
    }

    fn clear(&self, profile: MapgenProfile, key: i32) -> bool {
        let mut i = 0;
        while i < self.homes.len() {
            if profile.blocks_village(key, self.homes[i].start.capital, self.width, true) {
                return false;
            }
            i += 1;
        }
        true
    }

    pub(super) fn biomes(&self, rng: &mut DotNetRandom) -> Fields {
        let empty = Plot {
            ground: TerrainType::Field,
            climate: TribeType::Nature,
            feature: Feature::Empty,
        };
        let mut fields = [empty; 900];
        let mut key = 0;
        while key < self.area {
            if self.slot(key) == key && self.reserved(key).is_none() {
                let climate = self.affinity(key, rng);
                let ground = self.surface(key, biome(climate, rng.internal_sample() % 10_000));
                let feature = if self.lights
                    && (key == 0
                        || key == self.width - 1
                        || key == self.area - self.width
                        || key == self.last)
                {
                    Feature::Lighthouse
                } else {
                    Feature::Empty
                };
                fields[key as usize] = Plot {
                    ground,
                    climate,
                    feature,
                };
            }
            key += 1;
        }
        fields
    }

    fn eligible(&self, profile: MapgenProfile, key: i32, seeded: bool) -> bool {
        if matches!(self.kind, MapType::Drylands) {
            return profile.village_edge_allows(key, self.width);
        }
        let pos = Coords::from_index(key, self.width);
        let border = if seeded { 1 } else { 2 };
        if pos.x < border
            || pos.y < border
            || pos.x >= self.width - border
            || pos.y >= self.width - border
        {
            return false;
        }
        if seeded {
            return self.seeded_site(pos);
        }
        !matches!(self.kind, MapType::Archipelago | MapType::WaterWorld)
    }

    fn can_settle(&self, fields: &Fields, profile: MapgenProfile, key: i32, seeded: bool) -> bool {
        if self.slot(key) != key
            || !self.eligible(profile, key, seeded)
            || self.reserved(key).is_some()
            || (self.symmetric
                && key != self.last - key
                && profile.blocks_village(key, self.last - key, self.width, false))
            || !matches!(
                fields[key as usize].ground,
                TerrainType::Field | TerrainType::Forest
            )
            || !self.clear(profile, key)
        {
            return false;
        }
        let mut other = 0;
        while other < self.area {
            if matches!(fields[self.slot(other) as usize].feature, Feature::Village)
                && profile.blocks_village(key, other, self.width, false)
            {
                return false;
            }
            other += 1;
        }
        true
    }

    pub(super) fn villages(
        &self,
        fields: &mut Fields,
        profile: MapgenProfile,
        rng: &mut DotNetRandom,
    ) {
        if !matches!(self.kind, MapType::Drylands) {
            self.pack(
                fields,
                profile,
                Order {
                    offset: 0,
                    stride: 1,
                },
                true,
            );
        }
        self.pack(fields, profile, Order::draw(rng, self), false);
    }

    fn pack(&self, fields: &mut Fields, profile: MapgenProfile, order: Order, seeded: bool) {
        let mut step = 0;
        while step < self.area {
            let key = order.at(step, self.area);
            if self.can_settle(fields, profile, key, seeded) {
                fields[key as usize].ground = TerrainType::Field;
                fields[key as usize].feature = Feature::Village;
            }
            step += 1;
        }
    }

    fn can_ruin(&self, fields: &Fields, key: i32) -> bool {
        if self.slot(key) != key || !matches!(self.read(fields, key).feature, Feature::Empty) {
            return false;
        }
        let mirror = self.last - key;
        if self.symmetric && key != mirror && distance(key, mirror, self.width) <= 1 {
            return false;
        }
        let mut other = 0;
        while other < self.area {
            if distance(key, other, self.width) <= 1
                && matches!(
                    self.read(fields, other).feature,
                    Feature::Village
                        | Feature::Ruin
                        | Feature::Lighthouse
                        | Feature::Resource(ResourceType::Starfish)
                )
            {
                return false;
            }
            other += 1;
        }
        true
    }

    fn water_area(&self, fields: &Fields) -> i32 {
        let mut n = 0;
        let mut key = 0;
        while key < self.area {
            if matches!(
                self.read(fields, key).ground,
                TerrainType::Water | TerrainType::Ocean
            ) {
                n += 1;
            }
            key += 1;
        }
        n
    }

    fn features(&self, fields: &mut Fields, order: Order, mut remaining: i32, starfish: bool) {
        if self.symmetric {
            remaining /= 2;
        }
        let mut water_left = if starfish { remaining } else { remaining / 3 };
        let mut step = 0;
        while step < self.area && remaining > 0 {
            let key = order.at(step, self.area);
            let water = matches!(
                self.read(fields, key).ground,
                TerrainType::Water | TerrainType::Ocean
            );
            let eligible = feature_allowed(water, starfish, water_left);
            if eligible && self.can_ruin(fields, key) {
                fields[key as usize].feature = if starfish {
                    Feature::Resource(ResourceType::Starfish)
                } else {
                    Feature::Ruin
                };
                if water {
                    water_left -= 1;
                }
                remaining -= 1;
            }
            step += 1;
        }
    }

    pub(super) fn ruins(&self, fields: &mut Fields, rng: &mut DotNetRandom) {
        self.features(
            fields,
            Order::draw(rng, self),
            ruin_budget(self.width),
            false,
        );
        if !matches!(self.kind, MapType::Drylands) {
            let stars = self.water_area(fields) / 25;
            self.features(fields, Order::draw(rng, self), stars, true);
        }
    }
}

#[cfg(test)]
#[test]
fn biome_cutoffs_follow_tribe_rates() {
    use strum::IntoEnumIterator;
    for tribe in TribeType::iter() {
        let rates = crate::mapgen::get_tribe_biome_rates(tribe);
        let mountain = (rates.mountain * 10_000.0).round() as i32;
        let forest = ((rates.mountain + rates.forest) * 10_000.0).round() as i32;
        for (roll, expected) in [
            (mountain - 1, TerrainType::Mountain),
            (mountain, TerrainType::Forest),
            (forest - 1, TerrainType::Forest),
            (forest, TerrainType::Field),
        ] {
            assert_eq!(biome(tribe, roll), expected, "{tribe:?} roll {roll}");
        }
    }
}
