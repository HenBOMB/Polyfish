use crate::TribeType;
use crate::coords::Coords;
use crate::states::{BoardTribes, CityState, GameState, TribeState};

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

pub(super) fn publish(mut prepared: Prepared, tribes: &[TribeType]) -> GameState {
    prepared.board.tribes = roster(tribes, prepared.seats);
    prepared.board
}
