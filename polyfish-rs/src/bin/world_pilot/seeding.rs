#![cfg(feature = "world-pilot")]

use super::*;
use polyfish::mapgen::{MapGenSettings, generate};
use std::collections::HashSet;

const CORE_TRIBES: [TribeType; 12] = [
    TribeType::Imperius,
    TribeType::Bardur,
    TribeType::Oumaji,
    TribeType::Kickoo,
    TribeType::XinXi,
    TribeType::Zebasi,
    TribeType::AiMo,
    TribeType::Vengir,
    TribeType::Luxidoor,
    TribeType::Quetzali,
    TribeType::Hoodrick,
    TribeType::Yadakk,
];

#[derive(Clone, Copy)]
pub(crate) struct SeedEntry {
    pub seed: i64,
    pub tribes: Option<(TribeType, TribeType)>,
}

#[derive(Deserialize)]
struct SeedManifest {
    seeds: Vec<ManifestEntry>,
}

#[derive(Deserialize)]
struct ManifestEntry {
    seed: i64,
    tribe1: Option<String>,
    tribe2: Option<String>,
}

fn core_tribe(name: &str) -> Result<TribeType, String> {
    polyfish::research::research_tribe(name)
        .filter(|tribe| CORE_TRIBES.contains(tribe))
        .ok_or_else(|| format!("unsupported tribe in seed manifest: {name}"))
}

pub(super) fn seeds(args: &Args) -> Result<Vec<SeedEntry>, String> {
    let rows = if let Some(path) = &args.seed_file {
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let manifest: SeedManifest =
            serde_json::from_reader(file).map_err(|e| format!("{}: {e}", path.display()))?;
        if manifest.seeds.len() < args.games {
            return Err("seed manifest has fewer rows than requested games".into());
        }
        let mut seen = HashSet::new();
        manifest
            .seeds
            .into_iter()
            .take(args.games)
            .map(|row| {
                if !seen.insert(row.seed) {
                    return Err(format!("duplicate map seed {}", row.seed));
                }
                let tribes = match (row.tribe1, row.tribe2) {
                    (Some(left), Some(right)) => Some((core_tribe(&left)?, core_tribe(&right)?)),
                    (None, None) => None,
                    _ => return Err(format!("seed {} specifies only one tribe", row.seed)),
                };
                Ok(SeedEntry {
                    seed: row.seed,
                    tribes,
                })
            })
            .collect::<Result<Vec<_>, String>>()?
    } else {
        (0..args.games)
            .map(|i| {
                let seed = args
                    .base_seed
                    .checked_add(i as i64)
                    .ok_or("map seed overflow")?;
                Ok(SeedEntry {
                    seed,
                    tribes: Some((
                        CORE_TRIBES[i % CORE_TRIBES.len()],
                        CORE_TRIBES[(i + 3) % CORE_TRIBES.len()],
                    )),
                })
            })
            .collect::<Result<Vec<_>, String>>()?
    };
    if args.actor_chunks_split.is_some()
        || (args.mode == Mode::GraphPortfolio && args.output.is_some())
        || matches!(
            args.mode,
            Mode::GreedyReplay
                | Mode::StrategistReplay
                | Mode::GraphForkPanel
                | Mode::GraphMoveForks
                | Mode::GraphSequenceCorpus
                | Mode::GraphMirror
                | Mode::PpoCollect
        )
    {
        check_training_seeds(&rows)?;
    }
    Ok(rows)
}

pub(super) fn check_training_seeds(rows: &[SeedEntry]) -> Result<(), String> {
    let fixed: SeedManifest =
        serde_json::from_str(include_str!("../../../tests/fixtures/eval_seeds.json"))
            .map_err(|error| format!("invalid held-out seeds: {error}"))?;
    let reserved: HashSet<_> = fixed.seeds.into_iter().map(|row| row.seed).collect();
    if let Some(entry) = rows.iter().find(|row| reserved.contains(&row.seed)) {
        return Err(format!(
            "map seed {} is reserved for held-out evaluation",
            entry.seed
        ));
    }
    Ok(())
}

pub(super) fn seed_game(entry: SeedEntry, max_turns: i32) -> Game {
    seed_game_at_size(entry, max_turns, MapSize::Tiny)
}

pub(super) fn seed_game_at_size(entry: SeedEntry, max_turns: i32, size: MapSize) -> Game {
    seed_game_with_rules(entry, max_turns, size, ModeType::Domination)
}

pub(super) fn seed_game_with_rules(
    entry: SeedEntry,
    max_turns: i32,
    size: MapSize,
    mode: ModeType,
) -> Game {
    let (left, right) = entry
        .tribes
        .unwrap_or((TribeType::Imperius, TribeType::Oumaji));
    let mut game = Game::new();
    game.state = generate(MapGenSettings {
        size,
        map_type: MapType::Drylands,
        tribes: vec![left, right],
        seed: entry.seed,
        ..Default::default()
    });
    game.state.initial_seed = entry.seed;
    game.state.settings.mode = mode;
    game.state.settings.win_by_capital = mode == ModeType::Might;
    game.state.settings.max_turns = max_turns;
    game.state.settings._fow = true;
    game.post_load();
    game
}
