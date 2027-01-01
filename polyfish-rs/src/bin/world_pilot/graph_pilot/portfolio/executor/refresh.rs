use super::*;
use catalog::{Code, Input};
use native::Line;
use polyfish::{Action, TurnRotation};

// Each frontier is indexed by the retained Metal slot, never by move kind.
#[derive(Default)]
pub(super) struct Choices {
    base: usize,
    root_ids: Vec<(Code, usize)>,
    layers: Vec<Vec<Vec<u32>>>,
    witnesses: Vec<(Vec<Code>, Code)>,
    pub expanded: usize,
}

impl Choices {
    #[cfg(test)]
    pub fn fixture(base: usize, layers: Vec<Vec<Vec<u32>>>) -> Self {
        Self {
            base,
            layers,
            ..Self::default()
        }
    }

    pub fn latest(&self) -> (usize, &[Vec<u32>]) {
        (self.base, self.layers.last().unwrap())
    }
    pub fn added(&self) -> usize {
        self.witnesses.len()
    }

    pub fn pack(&self, out: &mut Vec<u32>, count: usize) -> u32 {
        if self.layers.is_empty() {
            return 0;
        }
        let offset = out.len();
        out.push(self.base as u32);
        out.push(self.layers.len() as u32);
        out.resize(offset + 2 + self.layers.len() * 24, 0);
        for (t, layer) in self.layers.iter().enumerate() {
            for (slot, actions) in layer.iter().enumerate() {
                let i = offset + 2 + t * 24 + slot * 2;
                out[i] = out.len() as u32;
                out[i + 1] = actions.len() as u32;
                debug_assert!(actions.iter().all(|&id| (id as usize) < count));
                out.extend_from_slice(actions);
            }
        }
        offset as u32
    }

    pub fn missing(&self, input: &Input, path: &[Code]) -> Option<usize> {
        let n = if self.layers.is_empty() {
            input.rows.len()
        } else {
            self.base
        };
        path.iter().enumerate().position(|(t, &a)| {
            !(0..n).any(|j| input.code(j) == a)
                && !self
                    .witnesses
                    .iter()
                    .any(|(prefix, code)| prefix == &path[..t] && *code == a)
        })
    }
}

pub(super) struct Branch {
    ids: Vec<usize>,
    game: Game,
}

fn step(game: &mut Game, b: &Board, input: &Input, ids: &[usize]) -> Result<bool, String> {
    let last = *ids.last().ok_or("empty refresh prefix")?;
    let result = if ids.len() == 1 {
        let mv = &b.decision.as_ref().unwrap().legal[last];
        let action = Action::from_move(mv.as_ref()).map_err(|e| e.to_string())?;
        game.simulate(&action, TurnRotation::SamePlayer)
    } else {
        let code = input.code(last);
        let decision = game.decision();
        let mut matches = decision.moves().iter().enumerate().filter(|(_, m)| {
            m.move_type() != MoveType::Resign && move_code(m.as_ref(), 11) == code
        });
        let Some((i, _)) = matches.next() else {
            return Ok(false);
        };
        if matches.next().is_some() {
            return Ok(false);
        }
        decision.simulate_index(i, TurnRotation::SamePlayer)
    };
    match result {
        Ok(_) => Ok(true),
        Err(polyfish::ActionError::IllegalAction | polyfish::ActionError::AmbiguousAction) => {
            Ok(false)
        }
        Err(e) => Err(format!("observed branch simulation failed: {e}")),
    }
}

fn candidates(
    b: &Board,
    game: &Game,
    input: &mut Input,
    prefix: &[usize],
    blind: bool,
) -> Result<Vec<u32>, String> {
    let mut moves: Vec<_> = game
        .legal_moves()
        .into_iter()
        .filter(|m| m.move_type() != MoveType::Resign)
        .map(|m| (move_code(m.as_ref(), 11), m))
        .collect();
    moves.sort_unstable_by_key(|(code, _)| *code);
    let mut ids = Vec::with_capacity(moves.len());
    let mut ctx = None;
    let mut obs = None;
    let mut at = 0;
    for group in moves.chunk_by(|a, b| a.0 == b.0) {
        // Only a unique semantic code is executable after the root.
        let [(code, mv)] = group else { continue };
        let root = &input.branches.root_ids;
        while at < root.len() && root[at].0 < *code {
            at += 1;
        }
        if at < root.len() && root[at].0 == *code {
            ids.push(root[at].1 as u32);
            continue;
        }
        let ctx =
            ctx.get_or_insert_with(|| Context::new(game, b.portfolio.as_ref().unwrap(), blind));
        let mut row = catalog::describe(ctx, mv.as_ref());
        // The beam already adds its prefix delta to the root's actor features.
        row[11..23].copy_from_slice(&input.rows[0][11..23]);
        let id = input.rows.len();
        if code[0] == 1 && row[34] > 0. && row[37] > 0. {
            if obs.is_none() {
                obs = crate::features::observation(&game.state, ctx.seat);
            }
            input.fights.push(catalog::battle_features(
                obs.as_deref().ok_or("missing branch observation")?,
                id,
                &row,
            ));
        }
        input
            .branches
            .witnesses
            .push((prefix.iter().map(|&j| input.code(j)).collect(), *code));
        input.rows.push(row);
        ids.push(id as u32);
    }
    ids.sort_unstable();
    Ok(ids)
}

pub(super) fn expand(
    b: &Board,
    input: &mut Input,
    lines: &[Line],
    cache: &mut Vec<Branch>,
    cfg: &Config,
) -> Result<(), String> {
    let depth = input.branches.layers.len() + 1;
    if depth == 1 {
        input.branches.base = input.rows.len();
        input.branches.root_ids = (0..input.rows.len()).map(|i| (input.code(i), i)).collect();
        input.branches.root_ids.sort_unstable();
    }
    let seat = b.game.current_player_id();
    let mut view = None;
    let mut next = Vec::new();
    let mut layer = vec![vec![]; lines.len()];
    for (slot, line) in lines.iter().enumerate() {
        let ids = &line.ids;
        let last = *ids.last().ok_or("empty branch")?;
        if ids.len() != depth
            || input.code(last)[0] == 10
            || input.rows[last][62] > 0.
            || (depth == 1 && input.code(last)[0] == 9)
        {
            continue;
        }
        let parent = if depth == 1 {
            &*view.get_or_insert_with(|| observation(&b.game, seat))
        } else {
            let Some(parent) = cache.iter().find(|p| p.ids == ids[..depth - 1]) else {
                continue;
            };
            &parent.game
        };
        let mut game = parent.clone();
        if !step(&mut game, b, input, ids)?
            || game.current_player_id() != seat
            || is_game_over(&game.state)
        {
            continue;
        }
        if game.state.tiles.values().any(|tile| {
            tile.explorers.contains(&seat)
                && !parent.state.tiles[&tile.coords.idx]
                    .explorers
                    .contains(&seat)
        }) {
            continue;
        }
        layer[slot] = candidates(b, &game, input, ids, cfg.blind)?;
        input.branches.expanded += 1;
        if depth < cfg.refresh {
            next.push(Branch {
                ids: ids.clone(),
                game,
            });
        }
    }
    *cache = next;
    input.branches.layers.push(layer);
    Ok(())
}
