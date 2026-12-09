use std::collections::{BTreeMap, BTreeSet};

use crate::{
    MapType, PlayerId, ResourceType, StructureType,
    game::Game,
    settlement::{MapBelief, MapBeliefCache, Observation},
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
    settlement_cache: MapBeliefCache,
    other_observed_ruins: Option<BTreeMap<PlayerId, BTreeSet<i32>>>,
}

impl ReplayPlayback {
    pub fn new(replay: Replay) -> Result<Self, ReplayError> {
        let game = ReplayExecutor::initialize(&replay)?;
        let settings = &game.state.settings;
        let other_observed_ruins =
            (!settings._fow || settings.map_type != MapType::Drylands).then(BTreeMap::new);
        let mut playback = Self {
            game,
            replay,
            cursor: 0,
            settlement_cache: MapBeliefCache::default(),
            other_observed_ruins,
        };
        playback.observe_other_ruins();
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
        match &self.other_observed_ruins {
            Some(observed) => observed.get(&player),
            None => self
                .game
                .state
                ._settlement_memory
                .as_ref()
                .and_then(|memory| memory.history(player))
                .map(|history| &history.ruins),
        }
        .into_iter()
        .flat_map(|ruins| ruins.iter().copied())
    }

    pub fn settlement_observation(&mut self, player: PlayerId) -> (&Observation, &MapBelief) {
        let (observation, belief) = self.settlement_cache.observe(&self.game.state, player);
        (observation, belief.as_ref())
    }

    fn observe_other_ruins(&mut self) {
        let Some(observed) = &mut self.other_observed_ruins else {
            return;
        };
        let state = &self.game.state;
        for (&index, structure) in &state.structures {
            if structure
                .as_ref()
                .is_some_and(|s| s.structure_type == StructureType::Ruin)
                && let Some(tile) = state.tiles.get(&index)
            {
                for player in tile.explorers.iter() {
                    observed.entry(player).or_default().insert(index);
                }
            }
        }
    }

    pub fn observed_resources(
        &self,
        player: PlayerId,
    ) -> impl Iterator<Item = (i32, ResourceType)> + '_ {
        self.game
            .state
            ._settlement_memory
            .as_ref()
            .and_then(|memory| memory.history(player))
            .into_iter()
            .flat_map(|history| {
                history
                    .resources
                    .iter()
                    .map(|(&index, &resource)| (index, resource))
            })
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
        self.observe_other_ruins();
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
            if let Some(observed) = &mut self.other_observed_ruins {
                observed.clear();
                self.observe_other_ruins();
            }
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
