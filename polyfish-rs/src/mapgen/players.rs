use super::tribe_to_climate;
use crate::coords::Coords;
use crate::functions::get_square_indices;
use crate::states::{BoardTiles, BoardTribes, CityState, GameState, PlayerId, TribeState};
use crate::types::{TerrainType, TribeType};

pub(super) struct Seat {
    pub player: TribeState,
    pub city: CityState,
    pub capital: Coords,
}

pub(super) struct Prepared {
    pub board: GameState,
    pub seats: Vec<Seat>,
}

fn roster(tribes: &[TribeType], seats: Vec<Seat>) -> BoardTribes {
    let mut players = BoardTribes::with_capacity(seats.len());
    for seat in seats {
        let index = players.len();
        let id = index as i32 + 1;
        let mut city = seat.city;
        city.owner = id;
        city.idx = seat.capital.idx;
        let mut player = seat.player;
        player.id = id;
        player.tribe_type = tribes[index];
        player.starting_tile_coords = seat.capital;
        let mut cities = Vec::with_capacity(1);
        cities.push(city);
        player.cities = cities;
        players.push_seat(id, player);
    }
    players
}

fn publish(mut prepared: Prepared, tribes: &[TribeType]) -> GameState {
    prepared.board.tribes = roster(tribes, prepared.seats);
    prepared.board
}

fn claim_territory(
    tiles: &mut BoardTiles,
    territory: &[i32],
    pid: PlayerId,
    cap_coords: Coords,
    tribe: TribeType,
) {
    let mut i = 0;
    while i < territory.len() {
        let key = territory[i];
        if let Some(tile) = tiles.get_mut(&key) {
            if key == cap_coords.idx {
                tile.capital_of = pid;
                tile._unit_owner_id = Some(pid);
            }
            tile.owner = pid;
            tile.ruling_city_coords = Some(cap_coords);
            if tile.terrain_type != TerrainType::Water && tile.terrain_type != TerrainType::Ocean {
                tile.climate = tribe_to_climate(tribe);
            }
        }
        i += 1;
    }
}

pub(super) fn finish(mut prepared: Prepared, tribes: &[TribeType]) -> GameState {
    let mut i = 0;
    while i < prepared.seats.len() {
        let capital = prepared.seats[i].capital;
        let territory = get_square_indices(capital.idx, 1, prepared.board.settings.size);
        claim_territory(
            &mut prepared.board.tiles,
            &territory,
            i as i32 + 1,
            capital,
            tribes[i],
        );
        prepared.seats[i].city._territory = territory;
        i += 1;
    }
    publish(prepared, tribes)
}
