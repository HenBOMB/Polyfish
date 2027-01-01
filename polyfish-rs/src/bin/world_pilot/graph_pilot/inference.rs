use super::*;
use crate::native_batch::{NativeBatchClient, NativeBatchPool};

const LATENT: usize = 256;
const PLAN_WIDTH: usize = LATENT + 3;

fn select(args: &Args, goals: &[Goal], plans: &[f32]) -> Result<usize, String> {
    if plans.len() != goals.len() * PLAN_WIDTH || plans.iter().any(|x| !x.is_finite()) {
        return Err("invalid graph plan output".into());
    }
    let rows: Vec<_> = plans.chunks_exact(PLAN_WIDTH).collect();
    let values: Vec<_> = rows.iter().map(|r| r[2]).collect();
    let proposal: Vec<_> = rows.iter().map(|r| r[0]).collect();
    choice::select(&values, &proposal, args.goal_choice)
}

fn best(scores: &[f32]) -> Result<usize, String> {
    if scores.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite graph actor score".into());
    }
    (0..scores.len())
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a)))
        .ok_or("empty actor scores".into())
}

fn parity(args: &Args, client: &NativeBatchClient) -> Result<(), String> {
    for entry in seeds(args)? {
        let game = seed_game(entry, args.max_turns);
        let pov = game.current_player_id();
        let view = polyfish::research::observation(&game, pov);
        let goals = catalog(&view.state, pov);
        let frame = frame::observed_frame(&game, &view.state, pov, false)?;
        let plans = client.plan_scores(frame.pack_compact(), goals.clone())?;
        let chosen = select(args, &goals, &plans)?;
        let start = chosen * PLAN_WIDTH + 3;
        let target = &plans[start..start + LATENT];
        let codes: Vec<_> = legal_in_view(&game, &view)
            .iter()
            .map(|mv| move_code(mv.as_ref(), 11))
            .collect();
        let scores = client.actor_scores(
            frame.pack_compact(),
            goals[chosen].clone(),
            target.to_vec(),
            codes.clone(),
        )?;
        let picked = best(&scores)?;
        let model_input = input::Input::from_frame(&frame);
        println!(
            "{}",
            json!({"schema":SCHEMA, "seed":entry.seed, "seat":pov,
                "frame":frame, "goals":goals, "goal":chosen, "moves":codes, "plan":plans,
                "actor":scores, "picked":picked, "model_input":model_input})
        );
    }
    Ok(())
}

pub(super) fn run(args: &Args) -> Result<(), String> {
    let start = Instant::now();
    let directory = args
        .native_model
        .as_deref()
        .ok_or("graph Metal needs --native-model artifact directory")?;
    let model = args
        .model
        .as_deref()
        .ok_or("graph Metal needs --model source checkpoint")?;
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(std::path::Path::new(directory).join("metal_manifest.json"))
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if manifest["input_schema"] != input::SCHEMA || manifest["architecture"] != "units256" {
        return Err("graph Metal needs a units256 structured artifact".into());
    }

    let pool = NativeBatchPool::start(directory, model, args)?;
    let client = pool.client();
    let result = if args.mode == Mode::GraphParity {
        parity(args, &client)
    } else {
        comparison::mirror(args, &|frame, goals| {
            let plans = client.plan_scores(frame.pack_compact(), goals.to_vec())?;
            select(args, goals, &plans)
        })
    };
    drop(client);
    let dispatch = pool.finish()?;
    println!(
        "{}",
        json!({"evaluation":dispatch,"device":"Metal","seconds":start.elapsed().as_secs_f64()})
    );
    result
}
