use super::*;
use crate::functions::get_chebyshev_distance as distance;

fn chance(kind: ResourceType, tribe: TribeType, inner: bool) -> i32 {
    use ResourceType::*;
    use TribeType::*;
    let base = match kind {
        Fruit | Crop | Spores => {
            if inner {
                180
            } else {
                60
            }
        }
        Game => {
            if inner {
                190
            } else {
                60
            }
        }
        Metal => {
            if inner {
                110
            } else {
                30
            }
        }
        Fish => 500,
        _ => 0,
    };
    let tenths = match (kind, tribe) {
        (Metal, XinXi) | (Fruit, Yadakk) | (Crop, Elyrion) | (Fish, Kickoo) => 15,
        (Metal, Vengir) | (Fruit, Imperius | Quetzali) | (Game, Bardur) | (Crop, Zebasi) => 20,
        (Fruit | Game | Fish, Vengir) | (Crop, AiMo | Quetzali) => 1,
        (Fruit, Zebasi) | (Game, Imperius) => 5,
        (Game, Oumaji) => 2,
        (Crop, Bardur | Cymanti) => 0,
        _ => 10,
    };
    base * tenths / 10
}

fn roll(ground: TerrainType, tribe: TribeType, inner: bool, sample: i32) -> Feature {
    use ResourceType::{Crop, Fish, Fruit, Game, Metal, Spores};
    let kind = match ground {
        TerrainType::Field => {
            let farm = if matches!(tribe, TribeType::Cymanti) {
                Spores
            } else {
                Crop
            };
            let fruit = chance(Fruit, tribe, inner);
            return if sample < fruit {
                Feature::Resource(Fruit)
            } else if sample < fruit + chance(farm, tribe, inner) {
                Feature::Resource(farm)
            } else {
                Feature::Empty
            };
        }
        TerrainType::Mountain => Metal,
        TerrainType::Forest => Game,
        TerrainType::Water => Fish,
        _ => return Feature::Empty,
    };
    if sample < chance(kind, tribe, inner) {
        Feature::Resource(kind)
    } else {
        Feature::Empty
    }
}

fn matches_resource(feature: Feature, kind: ResourceType) -> bool {
    match feature {
        Feature::Resource(resource) => resource == kind,
        _ => false,
    }
}

fn primary(tribe: TribeType) -> ResourceType {
    use TribeType::*;
    match tribe {
        Imperius | Quetzali | Yadakk => ResourceType::Fruit,
        Bardur | Elyrion | Hoodrick => ResourceType::Game,
        Kickoo | Aquarion => ResourceType::Fish,
        Zebasi => ResourceType::Crop,
        Cymanti => ResourceType::Spores,
        _ => ResourceType::None,
    }
}

fn fallback(tribe: TribeType) -> (ResourceType, TerrainType) {
    match primary(tribe) {
        ResourceType::Game => (ResourceType::Game, TerrainType::Forest),
        ResourceType::Fish => (ResourceType::Fish, TerrainType::Water),
        ResourceType::Crop => (ResourceType::Crop, TerrainType::Field),
        ResourceType::Spores => (ResourceType::Spores, TerrainType::Field),
        _ => (ResourceType::Fruit, TerrainType::Field),
    }
}

impl Plan {
    fn scatter(
        &self,
        fields: &mut Fields,
        rng: &mut DotNetRandom,
        center: i32,
        tribe: TribeType,
        radius: i32,
    ) {
        let mut key = 0;
        while key < AREA {
            if distance(center, key, WIDTH) <= radius {
                let plot = self.read(fields, key);
                if matches!(plot.feature, Feature::Empty) {
                    let sample = rng.internal_sample() % 1000;
                    fields[self.slot(key) as usize].feature =
                        roll(plot.ground, tribe, radius == 1, sample);
                }
            }
            key += 1;
        }
    }

    pub(super) fn resources(&self, fields: &mut Fields, rng: &mut DotNetRandom) {
        let mut center = 0;
        while center < AREA {
            let plot = self.read(fields, center);
            if self.slot(center) == center && matches!(plot.feature, Feature::Village) {
                self.scatter(fields, rng, center, plot.climate, 1);
                self.scatter(fields, rng, center, plot.climate, 2);
            }
            center += 1;
        }
    }

    fn score(&self, fields: &Fields, center: i32) -> i32 {
        let mut score = 0;
        let mut key = 0;
        while key < AREA {
            if distance(center, key, WIDTH) <= 2 {
                let plot = self.read(fields, key);
                score += match plot.feature {
                    Feature::Resource(ResourceType::Metal) => 3,
                    Feature::Resource(_) => 2,
                    _ => 0,
                };
                if matches!(plot.ground, TerrainType::Forest) {
                    score += 1;
                }
            }
            key += 1;
        }
        score
    }

    fn inject(&self, fields: &mut Fields, home: &Home, mut gap: i32, order: Order) {
        let (resource, ground) = fallback(home.tribe);
        let mut step = 0;
        while step < AREA && gap > 4 {
            let key = order.at(step);
            if distance(home.start.capital, key, WIDTH) <= 2 {
                let plot = self.read(fields, key);
                if plot.ground == ground && matches!(plot.feature, Feature::Empty) {
                    fields[self.slot(key) as usize].feature = Feature::Resource(resource);
                    gap -= 2;
                }
            }
            step += 1;
        }
    }

    fn trim(&self, fields: &mut Fields, home: &Home, order: Order) {
        let kind = primary(home.tribe);
        let mut remaining = super::super::PRIMARY_RESOURCE_CAP;
        let mut key = 0;
        while key < AREA {
            if distance(home.start.capital, key, WIDTH) == 1 {
                if let Some(plot) = self.reserved(key) {
                    if matches_resource(plot.feature, kind) {
                        remaining -= 1;
                    }
                }
            }
            key += 1;
        }
        let mut step = 0;
        while step < AREA {
            let key = order.at(step);
            if distance(home.start.capital, key, WIDTH) == 1 && self.reserved(key).is_none() {
                let slot = self.slot(key) as usize;
                if matches_resource(fields[slot].feature, kind) {
                    if remaining == 0 {
                        fields[slot].feature = Feature::Empty;
                    } else {
                        remaining -= 1;
                    }
                }
            }
            step += 1;
        }
    }

    pub(super) fn balance(&self, fields: &mut Fields, rng: &mut DotNetRandom) {
        let a = self.score(fields, self.first.start.capital);
        let b = self.score(fields, self.second.start.capital);
        if a + 4 < b {
            self.inject(fields, &self.first, b - a, Order::draw(rng));
        } else if b + 4 < a {
            self.inject(fields, &self.second, a - b, Order::draw(rng));
        }
        self.trim(fields, &self.first, Order::draw(rng));
        self.trim(fields, &self.second, Order::draw(rng));
    }
}

#[cfg(test)]
#[test]
fn balance_injects_until_within_four_and_preserves_reserved_fruit_when_trimming() {
    let plan = Plan::choose(TribeType::Imperius, TribeType::Imperius, false, 115, 0);
    let mut fields = [Plot {
        ground: TerrainType::Field,
        climate: TribeType::Imperius,
        feature: Feature::Empty,
    }; AREA as usize];
    let a = plan.first.start.capital;
    let b = plan.second.start.capital;
    for key in 0..AREA {
        if distance(b, key, WIDTH) == 2 {
            fields[key as usize].feature = Feature::Resource(ResourceType::Crop);
        }
    }
    assert_eq!(plan.score(&fields, b) - plan.score(&fields, a), 32);
    plan.inject(
        &mut fields,
        &plan.first,
        32,
        Order {
            offset: 0,
            stride: 1,
        },
    );
    assert_eq!(plan.score(&fields, b) - plan.score(&fields, a), 4);
    for key in 0..AREA {
        if distance(a, key, WIDTH) == 1 && plan.reserved(key).is_none() {
            fields[key as usize].feature = Feature::Resource(ResourceType::Fruit);
        }
    }
    plan.balance(&mut fields, &mut DotNetRandom::new(0));
    assert_eq!(
        (0..AREA)
            .filter(|&key| distance(a, key, WIDTH) == 1
                && matches_resource(plan.read(&fields, key).feature, ResourceType::Fruit))
            .count(),
        3
    );
    for key in [plan.first.start.first, plan.first.start.second] {
        assert!(matches_resource(
            plan.read(&fields, key).feature,
            ResourceType::Fruit
        ));
    }
}

#[cfg(test)]
#[test]
fn integer_resource_odds_match_the_rules() {
    use strum::IntoEnumIterator;
    for tribe in TribeType::iter() {
        for inner in [true, false] {
            for kind in ResourceType::iter() {
                let expected = super::super::resource_probability::chance(kind, tribe, inner);
                assert_eq!(
                    chance(kind, tribe, inner),
                    (expected * 1000.0).round() as i32
                );
            }
        }
    }
}
