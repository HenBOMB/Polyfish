use std::collections::{BTreeMap, BTreeSet};

use crate::{
    MapType, PlayerId, ResourceType, StructureType, TerrainType,
    functions::{get_structure_type_at, is_resource_visible_to_tribe},
    game::Game,
};

use super::{
    NoopReplayObserver, Replay, ReplayCommand, ReplayError, ReplayExecutor, ReplayMoveContext,
};

/// Seekable playback session. Backward seeks deterministically reconstruct
/// from `initial_state`; no game-rule undo logic is duplicated here.
pub struct ReplayPlayback {
    replay: Replay,
    game: Game,
    cursor: usize,
    ruin_sites: Vec<i32>,
    observed_ruins: BTreeMap<PlayerId, BTreeSet<i32>>,
    unchanged_resources: Vec<(i32, ResourceType)>,
    observed_resources: BTreeMap<PlayerId, BTreeMap<i32, ResourceType>>,
}

impl ReplayPlayback {
    pub fn new(replay: Replay) -> Result<Self, ReplayError> {
        let game = ReplayExecutor::initialize(&replay)?;
        let ruin_sites = game
            .state
            .structures
            .iter()
            .filter_map(|(&index, structure)| {
                (structure.as_ref()?.structure_type == StructureType::Ruin).then_some(index)
            })
            .collect();
        let unchanged_resources = Self::initial_resources(&game);
        let mut playback = Self {
            replay,
            game,
            cursor: 0,
            ruin_sites,
            observed_ruins: BTreeMap::new(),
            unchanged_resources,
            observed_resources: BTreeMap::new(),
        };
        playback.observe_clues();
        Ok(playback)
    }

    pub fn replay(&self) -> &Replay {
        &self.replay
    }
    pub fn game(&self) -> &Game {
        &self.game
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }
    pub fn total_commands(&self) -> usize {
        self.replay.command_count()
    }

    pub fn observed_ruins(&self, player: PlayerId) -> impl Iterator<Item = i32> + '_ {
        self.observed_ruins
            .get(&player)
            .into_iter()
            .flatten()
            .copied()
    }

    pub fn observed_resources(
        &self,
        player: PlayerId,
    ) -> impl Iterator<Item = (i32, ResourceType)> + '_ {
        self.observed_resources
            .get(&player)
            .into_iter()
            .flatten()
            .map(|(&index, &resource)| (index, resource))
    }

    fn initial_resources(game: &Game) -> Vec<(i32, ResourceType)> {
        let state = &game.state;
        if !state.settings._fow
            || state.settings.map_type != MapType::Drylands
            || state.settings.research.is_none()
        {
            return Vec::new();
        }
        let starts_at_opening = state.settings.turn == 0 && state._history.is_empty();
        state
            .resources
            .iter()
            .filter_map(|(&index, resource)| {
                let kind = resource.as_ref()?.resource_type;
                // Algae can create fruit on water; metal and land fruit have no such source.
                let known_origin = kind == ResourceType::Metal
                    || (kind == ResourceType::Fruit
                        && state.tiles.get(&index).is_some_and(|tile| {
                            matches!(tile.terrain_type, TerrainType::Field | TerrainType::Forest)
                                && !tile.is_water_terrain()
                        }));
                (starts_at_opening || known_origin).then_some((index, kind))
            })
            .collect()
    }

    fn observe_clues(&mut self) {
        self.observe_ruins();
        let state = &self.game.state;
        self.unchanged_resources.retain(|&(index, expected)| {
            state
                .resources
                .get(&index)
                .and_then(Option::as_ref)
                .is_some_and(|resource| resource.resource_type == expected)
        });
        for &player in state.tribes.keys() {
            let observed = self.observed_resources.entry(player).or_default();
            for &(index, resource) in &self.unchanged_resources {
                if !observed.contains_key(&index)
                    && is_resource_visible_to_tribe(state, resource, player, Some(index))
                {
                    observed.insert(index, resource);
                }
            }
        }
    }

    fn observe_ruins(&mut self) {
        for &index in &self.ruin_sites {
            if get_structure_type_at(&self.game.state, index) != Some(StructureType::Ruin) {
                continue;
            }
            if let Some(tile) = self.game.state.tiles.get(&index) {
                for &player in self.game.state.tribes.keys() {
                    if tile.explorers.contains(&player) {
                        self.observed_ruins.entry(player).or_default().insert(index);
                    }
                }
            }
        }
    }

    pub fn current_command(&self) -> Option<&ReplayCommand> {
        self.command_at(self.cursor).map(|(_, c)| c)
    }

    pub fn advance(&mut self) -> Result<bool, ReplayError> {
        let Some((context, command)) = self
            .command_at(self.cursor)
            .map(|(ctx, cmd)| (ctx, cmd.clone()))
        else {
            return Ok(false);
        };
        ReplayExecutor::execute_command(
            &mut self.game,
            &command,
            &context,
            &mut NoopReplayObserver,
        )?;
        self.cursor += 1;
        self.observe_clues();
        Ok(true)
    }

    pub fn seek(&mut self, target: usize) -> Result<(), ReplayError> {
        if target > self.total_commands() {
            return Err(ReplayError::validation(format!(
                "playback index {target} exceeds {} commands",
                self.total_commands()
            )));
        }
        if target < self.cursor {
            self.game = ReplayExecutor::initialize(&self.replay)?;
            self.cursor = 0;
            self.observed_ruins.clear();
            self.unchanged_resources = Self::initial_resources(&self.game);
            self.observed_resources.clear();
            self.observe_clues();
        }
        while self.cursor < target {
            self.advance()?;
        }
        Ok(())
    }

    pub fn context(&self) -> Option<ReplayMoveContext> {
        self.command_at(self.cursor).map(|(ctx, _)| ctx)
    }

    fn command_at(&self, wanted: usize) -> Option<(ReplayMoveContext, &ReplayCommand)> {
        let mut global = 0;
        for (turn_index, turn) in self.replay.turns.iter().enumerate() {
            for (command_index, command) in turn.commands.iter().enumerate() {
                if global == wanted {
                    return Some((
                        ReplayMoveContext {
                            turn_index,
                            turn_number: turn.turn_number,
                            player_id: turn.player_id,
                            command_index,
                            global_command_index: global,
                        },
                        command,
                    ));
                }
                global += 1;
            }
        }
        None
    }
}
