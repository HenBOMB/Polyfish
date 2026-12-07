use super::frame::{BOARD, Frame, NODES, OBS};
use serde::Serialize;

pub const SCHEMA: &str = "polyfish-graph-input-v3";
const LOCAL_FIELDS: [usize; 30] = [
    8, 9, 10, 11, 12, 13, 25, 26, 28, 29, 31, 34, 36, 38, 39, 40, 41, 42, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 56, 57,
];
const CITY_FIELDS: [usize; 5] = [32, 35, 33, 37, 55];
pub const MAP_CHANNELS: usize = 5 + LOCAL_FIELDS.len();
pub const SUMMARY_WIDTH: usize = 38;
pub const NODE_FIELDS: usize = 12;

#[derive(Serialize, PartialEq, Debug)]
pub struct Input {
    pub map: Vec<f32>,
    pub summary: Vec<f32>,
    pub edges: Vec<[i64; 3]>,
    pub nodes: Vec<[f32; NODE_FIELDS]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit_indices: Option<Vec<i64>>,
}

impl Input {
    pub fn from_frame(frame: &Frame) -> Self {
        Self::build(frame, true)
    }

    pub fn from_frame_unpadded(frame: &Frame) -> Self {
        Self::build(frame, false)
    }

    fn build(frame: &Frame, padded: bool) -> Self {
        Self::from_parts(&frame.observation, &frame.nodes, &frame.village, padded)
    }

    #[cfg(feature = "metal-eval")]
    pub(crate) fn unpack_compact(packed: &[f32]) -> Result<Self, String> {
        let (observation, rest) = packed
            .split_at_checked(OBS)
            .ok_or("short graph observation")?;
        let split = rest
            .len()
            .checked_sub(BOARD)
            .ok_or("short graph village plane")?;
        let (nodes, village) = rest.split_at(split);
        let (rows, remainder) = nodes.as_chunks();
        if rows.len() < 2 || !remainder.is_empty() {
            return Err("invalid graph node rows".into());
        }
        let mut result = Self::from_parts(observation, rows, village, false);
        result.append_units();
        Ok(result)
    }

    fn from_parts(
        observation: &[f32],
        rows: &[[f32; super::frame::NODE]],
        village: &[f32],
        padded: bool,
    ) -> Self {
        const MAP: usize = 70 * BOARD;
        let cell = |channel: usize, tile: usize| observation[channel * BOARD + tile];
        let category = |start: usize, end: usize, tile| {
            (start..end)
                .find(|&channel| cell(channel, tile) > 0.5)
                .map_or(0.0, |index| (index - start + 1) as f32)
        };
        let bits = |start: usize, tile| {
            (0..6)
                .map(|bit| cell(start + bit, tile) * (1 << bit) as f32)
                .sum::<f32>()
        };
        let mut map = Vec::with_capacity(MAP_CHANNELS * BOARD);
        map.extend((0..BOARD).map(|tile| category(0, 8, tile)));
        map.extend((0..BOARD).map(|tile| category(16, 25, tile)));
        map.extend((0..BOARD).map(|tile| bits(58, tile)));
        map.extend((0..BOARD).map(|tile| bits(64, tile)));
        for channel in LOCAL_FIELDS {
            let start = channel * BOARD;
            map.extend_from_slice(&observation[start..start + BOARD]);
        }
        map.extend_from_slice(village);

        let mut summary = Vec::with_capacity(SUMMARY_WIDTH);
        summary.extend_from_slice(&observation[MAP + 1..MAP + 34]);
        summary.push(observation[OBS - 1]);
        summary.extend_from_slice(&rows[0][4..8]);

        let mut nodes = Vec::with_capacity(if padded { NODES } else { rows.len() });
        let mut edges = Vec::with_capacity(nodes.capacity());
        for (i, row) in rows.iter().enumerate() {
            let mut node = [0.0; NODE_FIELDS];
            node.copy_from_slice(&row[..NODE_FIELDS]);
            if i < 2 {
                node[4..].fill(0.0);
            } else if node[0] == 2.0 {
                let tile = node[2] as usize;
                for (field, channel) in node[4..9].iter_mut().zip(CITY_FIELDS) {
                    *field = cell(channel, tile);
                }
            }
            nodes.push(node);
            edges.push(std::array::from_fn(|j| row[NODE_FIELDS + j] as i64 - 1));
        }
        if padded {
            nodes.resize(NODES, [0.0; NODE_FIELDS]);
            edges.resize(NODES, [-1; 3]);
        }
        Self {
            map,
            summary,
            edges,
            nodes,
            unit_indices: None,
        }
    }

    pub fn append_units(&mut self) {
        const OWNER: usize = 10;
        const STATUS: [usize; 6] = [11, 12, 13, 22, 24, 27];
        let mut unit_indices = vec![-1; BOARD];
        for (tile, index) in unit_indices.iter_mut().enumerate() {
            let unit = self.map[3 * BOARD + tile];
            let owner = self.map[OWNER * BOARD + tile];
            if unit == 0.0 || owner == 0.0 {
                continue;
            }
            *index = self.nodes.len() as i64;
            let mut node = [0.0; NODE_FIELDS];
            node[..4].copy_from_slice(&[5.0, owner, tile as f32, unit]);
            for (field, channel) in node[4..10].iter_mut().zip(STATUS) {
                *field = self.map[channel * BOARD + tile];
            }
            node[10] = (tile % 11) as f32 / 10.0;
            node[11] = (tile / 11) as f32 / 10.0;
            self.nodes.push(node);
            self.edges.push([i64::from(owner < 0.0), -1, -1]);
        }
        self.unit_indices = Some(unit_indices);
    }
}
