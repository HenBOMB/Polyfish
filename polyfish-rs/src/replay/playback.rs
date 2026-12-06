use crate::{PlayerId, ResourceType, game::Game};

use super::{
    NoopReplayObserver, Replay, ReplayCommand, ReplayError, ReplayExecutor, ReplayMoveContext,
};

/// Seekable playback session. Backward seeks deterministically reconstruct
/// from `initial_state`; no game-rule undo logic is duplicated here.
pub struct ReplayPlayback {
    replay: Replay,
    game: Game,
    cursor: usize,
}

impl ReplayPlayback {
    pub fn new(replay: Replay) -> Result<Self, ReplayError> {
        let game = ReplayExecutor::initialize(&replay)?;
        Ok(Self {
            game,
            replay,
            cursor: 0,
        })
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
        self.game
            .state
            ._settlement_memory
            .as_ref()
            .and_then(|memory| memory.history(player))
            .into_iter()
            .flat_map(|history| history.ruins.iter().copied())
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
