use super::Goal;

#[derive(Clone)]
pub(super) struct ActorInput {
    pub(super) obs: Vec<f32>,
    pub(super) goal: Goal,
    pub(super) target: Vec<f32>,
    pub(super) legal: Vec<[usize; 4]>,
}

#[derive(Clone)]
pub(super) struct PlanInput {
    pub(super) obs: Vec<f32>,
    pub(super) goals: Vec<Goal>,
}
