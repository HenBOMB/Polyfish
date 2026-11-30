"""Reproducible, isolated whole-game replay-review experiments."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = {
    "polyfish": "libpolyfish-e3c8e59f0b00dc55.rlib",
    "serde_json": "libserde_json-038feb3f9d8d9d33.rlib",
    "candle_core": "libcandle_core-f91f9352846a0500.rlib",
    "candle_nn": "libcandle_nn-6bcf7aead05dc458.rlib",
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def prepare(args):
    out = args.output.resolve()
    seed_file = ROOT / "eval_seeds.json"
    seeds = json.loads(seed_file.read_text())["seeds"]
    population = [{"pool_index":2*i+seat-1,"seed_index":i,"model_player":seat,**entry}
                  for i, entry in enumerate(seeds) for seat in (1,2)]
    selected = random.Random(args.draw_seed).sample(population, args.count)
    if not selected:
        raise ValueError("Select at least one matchup")
    out.mkdir(parents=True, exist_ok=False)
    for i, entry in enumerate(selected):
        entry["game_id"] = f"g{i:02d}"
    checkpoint = out / "baseline.safetensors"
    shutil.copy2(args.checkpoint, checkpoint)
    checkpoint.chmod(0o444)
    write(out / "manifest.json", {
        "schema":1,"draw_seed":args.draw_seed,"population_size":len(population),
        "seed_file":str(seed_file),"seed_file_sha256":digest(seed_file),
        "checkpoint":str(checkpoint),"checkpoint_sha256":digest(checkpoint),
        "checkpoint_source":str(args.checkpoint.resolve()),
        "selected":selected,"opponent":"Greedy","map":"Tiny Drylands","gamemode":2,
        "max_turns":30,"max_plies":500,"search":"macro-mcts production gauge recipe",
        "note":"Development sample. Score adjudication and terminal results reported separately.",
    })
    print(out / "manifest.json", flush=True)


def build(args):
    out = args.output.resolve()
    deps = ROOT / "target/release/deps"
    source = ROOT / f"examples/{args.name}.rs"
    binary = out / args.name
    if binary.exists():
        raise ValueError("Build output already exists; use a fresh experiment directory")
    torch = ROOT / ".venv/lib/python3.13/site-packages/torch/lib"
    command = ["rustc","--edition=2024","-C","opt-level=2","-C","lto=thin",str(source)]
    for name, file in LIBRARIES.items():
        command += ["--extern",f"{name}={deps/file}"]
    command += ["-L",f"dependency={deps}"]
    for native in [torch,ROOT/"target/release/build/torch-sys-4aca2a5ca6cb8eb5/out",
                   Path("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift/macosx")]:
        command += ["-L",f"native={native}"]
    command += ["-C",f"link-arg=-Wl,-rpath,{torch}","-o",str(binary)]
    subprocess.run(command,cwd=ROOT,check=True)
    write(out/("build.json" if args.name=="replay_lab" else f"{args.name}_build.json"),{"command":command,"source_sha256":digest(source),"binary_sha256":digest(binary),
        "libraries":{n:{"path":str(deps/f),"sha256":digest(deps/f)} for n,f in LIBRARIES.items()},
        "rustc":subprocess.check_output(["rustc","-vV"],text=True).strip(),
        "native_library_paths":[str(torch),str(ROOT/"target/release/build/torch-sys-4aca2a5ca6cb8eb5/out")],
        "provenance":"Pinned cached release artifacts; source revision unverified; current checkout is not rebuilt."})


def run(args):
    out = args.output.resolve()
    manifest_path = out/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source_model = args.checkpoint.resolve() if args.checkpoint else Path(manifest["checkpoint"])
    model_hash = digest(source_model)
    if not args.checkpoint and model_hash!=manifest["checkpoint_sha256"]:
        raise ValueError("baseline checkpoint changed")
    if Path(args.arm).name != args.arm or args.arm in (".", ".."):
        raise ValueError("Arm must be a single directory name")
    arm = out/args.arm
    arm.mkdir(exist_ok=True)
    model = arm/"checkpoint.safetensors"
    settings = {"checkpoint":str(model),"checkpoint_source":str(source_model),"checkpoint_sha256":model_hash,
        "manifest_sha256":digest(manifest_path),
        "binary_sha256":digest(out/"replay_lab"),"capture":not args.no_capture,
        "env":{"POLYFISH_NET_ROOT_SOURCE":"main_net","POLYFISH_MICRO_MCTS_K":"4","POLYFISH_MICRO_MCTS_SIMS":"8"}}
    for value in args.env:
        key,val = value.split("=",1)
        if not key.startswith("POLYFISH_"):
            raise ValueError("Only explicit POLYFISH_ experiment settings are accepted")
        settings["env"][key]=val
    settings_path=arm/"settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text())!=settings:
        raise ValueError("Arm configuration is immutable; choose another arm name")
    if not model.exists():
        shutil.copy2(source_model, model)
        model.chmod(0o444)
    if digest(model)!=model_hash:
        raise ValueError("Arm checkpoint snapshot changed")
    write(settings_path,settings)
    selected=[g for g in manifest["selected"] if not args.games or g["game_id"] in args.games.split(",")]
    if args.games and len(selected)!=len(args.games.split(",")):
        raise ValueError("Unknown or repeated game ID")

    def play(entry):
        folder=arm/entry["game_id"]
        config={**entry,"output":str(folder),"checkpoint":str(model),"capture":not args.no_capture}
        if folder.exists():
            if (folder/"config.json").exists() and json.loads((folder/"config.json").read_text())!=config:
                raise ValueError(f"Saved game configuration changed: {folder}")
            required=["config.json","result.json","commands.json","initial_state.json","final_state.json"]
            if not args.no_capture:
                required += ["events.jsonl","turn_states.jsonl","search.jsonl"]
            if all((folder/name).exists() for name in required):
                result=json.loads((folder/"result.json").read_text())
                if any(result[k]!=entry[k] for k in ("game_id","seed","model_player","tribe1","tribe2")):
                    raise ValueError(f"Saved result does not match selection: {folder}")
                return result
            folder.rename(arm/f'{entry["game_id"]}.incomplete-{uuid.uuid4().hex[:8]}')
        folder.mkdir(exist_ok=False)
        write(folder/"config.json",config)
        env={k:v for k,v in os.environ.items() if not k.startswith("POLYFISH_")}
        env.update(settings["env"])
        if not args.no_capture:
            env["POLYFISH_PLY_TRACE"]=str(folder/"search.jsonl")
        with (folder/"process.log").open("w") as log:
            subprocess.run([str(out/"replay_lab"),str(folder/"config.json")],cwd=ROOT,env=env,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        return json.loads((folder/"result.json").read_text())

    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(play,g):g["game_id"] for g in selected}
        for task in concurrent.futures.as_completed(pending):
            result=task.result()
            print(f'{result["game_id"]}: {result["score_result"]} / {result["rules_result"] or result["end_reason"]}, '
                  f'turn {result["turn"]}, scores {result["final_scores"]}, {time.monotonic()-start:.1f}s elapsed',flush=True)
    if digest(model)!=model_hash or digest(manifest_path)!=settings["manifest_sha256"]:
        raise ValueError("Run inputs changed during execution; results require investigation")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare")
    p.add_argument("output",type=Path)
    p.add_argument("--count",type=int,default=25)
    p.add_argument("--draw-seed",type=int,default=20261109)
    p.add_argument("--checkpoint",type=Path,default=ROOT/"model.safetensors")
    p.set_defaults(func=prepare)
    p=sub.add_parser("build")
    p.add_argument("output",type=Path)
    p.add_argument("--name",default="replay_lab")
    p.set_defaults(func=build)
    p=sub.add_parser("run")
    p.add_argument("output",type=Path)
    p.add_argument("--arm",default="baseline")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--games",help="Comma-separated game IDs; omission runs all 25")
    p.add_argument("--no-capture",action="store_true")
    p.add_argument("--env",action="append",default=[])
    p.set_defaults(func=run)
    args=parser.parse_args()
    args.func(args)


if __name__=="__main__":
    main()
