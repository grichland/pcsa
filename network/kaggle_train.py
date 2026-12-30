"""Run a pcsa training job on Kaggle (a Linux notebook or script kernel with a GPU and the internet on).

Paste this file into one cell (or add it as a script kernel) and run it. It only uses the standard library until the
repository is installed. What it does, in order:

  1. checks the machine (Python version, GPU, processors, hours left in the session);
  2. gets pcsa (git clone; a private repository needs a token in the Kaggle secret GITHUB_TOKEN) or uses a copy
     attached under /kaggle/input;
  3. installs Champions Gym from a LINUX wheel (see CG_WHEEL below) and pcsa itself;
  4. brings back an earlier session's run when one is attached under /kaggle/input, so training goes on from its
     last iteration (train.py resumes a run of the same --name by itself);
  5. runs `network/train.py` with RECIPE for LIMITS["train_hours"] (10 h), on every processor and the GPU, and stops
     it on time whatever the log is doing (a Kaggle session ends at 12 h);
  6. copies the run (checkpoints, settings, log; not the games) to /kaggle/working/out, which Kaggle keeps as the
     session's output, every few minutes while training and once more at the end. Attach that output to the next
     session to continue.

Champions Gym is released as a Windows x64 wheel only. Kaggle is Linux, so step 3 takes a Linux
wheel when one is attached or given in CG_WHEEL, and otherwise builds one on the kernel from the tagged source (Rust
through rustup, a few minutes). That build has never been run by Champions Gym's maintainers: the first Kaggle
session is its first test, and its results are not bit-identical to Windows (the maths library differs).

Everything a run needs to be told is in the three blocks below: RECIPE (train.py's flags), FILES and LIMITS.
Environment variables of the same name override the simple ones (PCSA_REF, CG_WHEEL, RUN_NAME, TRAIN_HOURS,
COLLECTORS, THREADS)."""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# --- The recipe: train.py's flags. Every trainer.league.LeagueConfig setting is a flag (see network/train.py). ------
# The owner's recipe: from live-1221 iteration 40, the learner's games are a quarter each against its own earlier
# snapshots (with the start network), an exploiter trained in the run to beat it, the scripted players and a clone
# fitted to 80% of real opponents' moves. Inside the snapshot and scripted groups the harder opponents are drawn
# more often. Both seats draw from all teams; every team's win rate over the run goes to team_rates.json and the
# ten best to top_teams.json; a game between teams of unequal strength counts less in the loss.
# A collector is one process bound by its own Python, so every processor gets a collector with one gym thread
# (a Kaggle GPU kernel has 4). The learner and the collectors' networks are on the GPU (train.py's default device);
# the trainer uses one GPU, so the second T4 of a "T4 x2" kernel stays idle.
CPUS = os.cpu_count() or 4
SCRIPTED = ("random,max_damage,tower,best_matchup_max_damage,disciplined,endgame,lookahead,pilot_encore,pilot_weather,"
            "pilot_hazard,pilot_priority,pilot_stall,pilot_pivot,pilot_sweeper,pilot_substitute,pilot_status,"
            "pilot_screens,pilot_trickroom")  # fmt: skip
START_NET = "assets/models/live-1221-iter-00040.pt"  # relative to the repository root
RECIPE: dict[str, object] = {
    "name": os.environ.get("RUN_NAME", "kaggle-league"),
    "start": START_NET,
    "group-focus": "true",  # four groups at fixed shares, the harder opponents first inside a group
    "snapshot-share": 0.25,
    "fixed": f"start={START_NET}",  # in the snapshot group, so it has a member before the first snapshot
    "snapshot-every": 5,
    "keep": 5,
    "exploiter": START_NET,
    "exploiter-share": 0.25,
    "clone": os.environ.get("CLONE", "assets/models/clone-match80-1226.pt"),
    "clone-share": 0.25,
    "clone-sharpen": 4,
    "builtin": SCRIPTED,  # the scripted players get the remaining quarter
    "teams": "seen",  # the gym's pool and the ladder teams, both seats
    "fair-floor": 0.25,
    "team-min-games": 30,
    "games": int(os.environ.get("GAMES", 3000)),  # per iteration: about a third of the desktop's, for 4 processors
    "branch-per-game": 0.1,
    "finishers": "match",
    "iterations": 100000,  # never reached: LIMITS["train_hours"] ends the run
    "lr": 1e-4,
    "lr-end": 1e-6,  # reached at LIMITS["train_hours"] (lr-hours is set from it in train_command)
    "eval-opponents": "tower,lookahead,max_damage",
    "collectors": int(os.environ.get("COLLECTORS", CPUS)),
    "threads": int(os.environ.get("THREADS", 1)),
}

# --- Where things come from ------------------------------------------------------------------------------------------
FILES = {
    "pcsa_repo": "https://github.com/grichland/pcsa.git",
    "pcsa_ref": os.environ.get("PCSA_REF", "main"),
    # A Linux wheel of Champions Gym: a path or glob under /kaggle/input, or an https URL. The version must be the
    # one pyproject.toml pins, or the generated team and build files will not match it.
    "cg_wheel": os.environ.get("CG_WHEEL", "/kaggle/input/**/champions_gym-*-cp312-*linux*_x86_64.whl"),
    "cg_version": "1.3.0",  # replaced by pyproject.toml's pin once the repository is here (get_repo)
    "cg_repo": "https://github.com/grichland/poke-champions-gym.git",  # built from tag v<cg_version> when no wheel
    # An earlier session's output (this script's /kaggle/working/out), attached as an input, to continue its run.
    "previous_out": "/kaggle/input/**/out/runs",
}

# --- Limits ----------------------------------------------------------------------------------------------------------
LIMITS = {
    "train_hours": float(os.environ.get("TRAIN_HOURS", "10.0")),  # of training itself (GPU quota: 30 h a week)
    "session_hours": 11.75,  # a Kaggle session ends at 12 h: training stops earlier than train_hours if it must
    "wrap_up_minutes": 10.0,  # kept free before session_hours to copy the run out
    "save_every_minutes": 15.0,  # the run is also copied out this often, in case the session dies
    "keep_games": False,  # network/data/<name>/ (the games) is large; True copies it to the output too
}

WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd() / "kaggle-work"
REPO = WORK / "pcsa"
OUT = WORK / "out"
START = time.time()


def say(text: str) -> None:
    print(f"[{(time.time() - START) / 60:6.1f} min] {text}", flush=True)


def run(cmd: list[str], cwd: Path | None = None, check: bool = True, secret: str | None = None) -> int:
    shown = " ".join(cmd)
    say("$ " + (shown.replace(secret, "***") if secret else shown))
    code = subprocess.run(cmd, cwd=cwd).returncode
    if check and code != 0:
        raise SystemExit(f"stopped: `{cmd[0]} ...` ended with exit code {code}")
    return code


def secret(name: str) -> str | None:
    """A Kaggle secret (Add-ons > Secrets), else the environment variable of that name, else None."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


def check_machine() -> None:
    v = sys.version_info
    say(f"Python {v.major}.{v.minor}.{v.micro}, {os.cpu_count()} processors, platform {sys.platform}")
    if (v.major, v.minor) != (3, 12):
        raise SystemExit(
            "stopped: pcsa and the Champions Gym wheel need CPython 3.12; this kernel runs "
            f"{v.major}.{v.minor}. Pick a Kaggle environment with Python 3.12 (Settings > Environment)."
        )
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)  # fmt: skip
    say("GPU: " + (gpu.stdout.strip().replace("\n", "; ") if gpu.returncode == 0 else "none (Settings > Accelerator)"))


def get_repo() -> None:
    attached = [p for p in glob.glob("/kaggle/input/**/pcsa/network/train.py", recursive=True)]
    if REPO.is_dir():
        say(f"pcsa is already at {REPO}")
    elif attached:  # a copy uploaded as a dataset: inputs are read-only, so work on a copy
        source = Path(attached[0]).parents[1]
        say(f"copying the attached pcsa from {source}")
        shutil.copytree(source, REPO)
    else:
        token = secret("GITHUB_TOKEN")
        url = FILES["pcsa_repo"]
        if token:
            url = url.replace("https://", f"https://x-access-token:{token}@")
        run(["git", "clone", "--depth", "1", "--branch", FILES["pcsa_ref"], url, str(REPO)], secret=token)
    head = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s"], capture_output=True, text=True)
    say("pcsa at " + (head.stdout.strip() or "(no git history: an uploaded copy)"))
    pin = re.search(r"champions-gym==([0-9][^;\"' ]*)", (REPO / "pyproject.toml").read_text(encoding="utf-8"))
    if pin:
        FILES["cg_version"] = pin.group(1)
    say(f"Champions Gym {FILES['cg_version']} is the version pcsa pins")
    for name in ("start", "clone"):
        value = RECIPE.get(name)
        if value and not (REPO / str(value)).is_file():
            raise SystemExit(f"stopped: the recipe's --{name} file is not in the repository: {value}")


def find_wheel() -> str:
    """The Linux wheel of Champions Gym: the one given, else one built here from its source."""
    spec = FILES["cg_wheel"]
    if spec.startswith("http"):
        return spec
    found = sorted(glob.glob(spec, recursive=True)) + sorted(glob.glob(str(WORK / "cg-dist" / "*.whl")))
    return found[-1] if found else build_cg()


def build_cg() -> str:
    """Champions Gym built on this kernel from its tagged source (its maintainers' recipe of 20 Dec 2026: no Linux
    build is released or tested; the crates hold no Windows-only code, the build scripts do). The wheel fits this
    kernel's Python only. Its floating point goes through glibc, so results are not bit-identical to Windows."""
    source, dist = WORK / "poke-champions-gym", WORK / "cg-dist"
    cargo = Path.home() / ".cargo" / "bin" / "cargo"
    if not cargo.exists():
        run(["bash", "-c", "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"])
    if not source.is_dir():
        token = secret("GITHUB_TOKEN")
        url = FILES["cg_repo"].replace("https://", f"https://x-access-token:{token}@") if token else FILES["cg_repo"]
        run(["git", "clone", "--depth", "1", "--branch", "v" + FILES["cg_version"], url, str(source)], secret=token)
    env = {**os.environ, "PYO3_PYTHON": sys.executable, "PATH": f"{cargo.parent}:{os.environ.get('PATH', '')}"}
    say("building Champions Gym (a few minutes)")
    built = subprocess.run([str(cargo), "build", "--release", "-p", "cg-bindings"], cwd=source, env=env)
    if built.returncode != 0:
        raise SystemExit(
            "stopped: Champions Gym did not build on Linux. Its maintainers have never built it here; send them the "
            "compiler output above."
        )
    library = next(iter(sorted((source / "target" / "release").glob("lib_cg*.so"))), None)
    if library is None:
        raise SystemExit("stopped: the build left no target/release/lib_cg*.so")
    made = subprocess.run([sys.executable, "tools/build/wheel.py", str(dist)], cwd=source,
                          env={**env, "CG_EXT": str(library)}, capture_output=True, text=True)  # fmt: skip
    wheels = sorted(glob.glob(str(dist / "*.whl")))
    if made.returncode != 0 or not wheels:
        raise SystemExit(
            "stopped: Champions Gym built, but its wheel script (written for Windows) failed here:\n"
            + (made.stdout + made.stderr)[-2000:]
        )
    say(f"built {Path(wheels[-1]).name}")
    return wheels[-1]


def install() -> None:
    pip = [sys.executable, "-m", "pip", "install", "--quiet"]
    run([*pip, "--no-deps", find_wheel()])
    # pcsa itself, without its phone and OCR parts' heavy extras; torch is already in Kaggle's image
    run([*pip, "-e", str(REPO)])
    probe = (
        "import champions_gym as cg, torch, pcsa.network.scorer as s;"
        "print('champions_gym', cg.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=REPO)
    if out.returncode != 0:
        raise SystemExit("stopped: the install does not import:\n" + out.stderr[-2000:])
    say(out.stdout.strip())
    if f"champions_gym {FILES['cg_version']}" not in out.stdout:
        raise SystemExit(f"stopped: Champions Gym {FILES['cg_version']} is needed; see the line above")


def restore_previous() -> None:
    """An earlier session's runs/<name> back under network/runs, so train.py goes on from its last iteration."""
    name = str(RECIPE["name"])
    target = REPO / "network" / "runs" / name
    if target.is_dir():
        return
    for runs in sorted(glob.glob(FILES["previous_out"], recursive=True), reverse=True):
        if (Path(runs) / name).is_dir():
            shutil.copytree(Path(runs) / name, target)
            say(f"continuing run {name!r} from {runs}")
            return
    say(f"run {name!r} starts fresh (no earlier output attached)")


def train_command() -> list[str]:
    cmd = [sys.executable, "-u", "train.py"]
    for key, value in RECIPE.items():
        if key in ("start", "clone", "exploiter") and value:  # stored relative to the repository root
            value = str(REPO / str(value))
        elif key == "fixed" and value:
            value = ",".join(f"{n}={REPO / f}" for n, f in (part.split("=", 1) for part in str(value).split(",")))
        cmd += [f"--{key}", str(value)]
    return [*cmd, "--lr-hours", str(LIMITS["train_hours"])]


def train() -> int:
    """train.py for LIMITS["train_hours"], less if the session would end first; its log goes to the cell and to
    out/train.log. A timer stops it, so a long quiet iteration cannot run past the deadline."""
    left_s = LIMITS["session_hours"] * 3600 - LIMITS["wrap_up_minutes"] * 60 - (time.time() - START)
    budget_s = min(LIMITS["train_hours"] * 3600, left_s)
    if budget_s < 600:
        raise SystemExit("stopped: under ten minutes of the session are left for training")
    if budget_s < LIMITS["train_hours"] * 3600:
        say(f"the session leaves {budget_s / 3600:.1f} h, less than the {LIMITS['train_hours']:.1f} h asked for")
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = train_command()
    say("$ " + " ".join(cmd))
    say(f"training for {budget_s / 3600:.1f} h with {RECIPE['collectors']} collectors of {RECIPE['threads']} "
        f"thread(s) on {CPUS} processors")  # fmt: skip
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(OUT / "train.log", "a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        job = subprocess.Popen(cmd, cwd=REPO / "network", env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)  # fmt: skip
        done = threading.Event()
        watcher = threading.Thread(target=watch, args=(job, time.time() + budget_s, done), daemon=True)
        watcher.start()
        assert job.stdout is not None
        for line in job.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        code = job.wait()
        done.set()
        watcher.join(timeout=300)
    return 0 if STOPPED_ON_TIME else code


STOPPED_ON_TIME: list[float] = []  # the hours trained, once the timer has stopped the job


def watch(job: subprocess.Popen, deadline: float, done: threading.Event) -> None:
    """Beside the log reader: copies the run out every save_every_minutes and stops the job at the deadline (the
    run resumes from its last finished iteration; the collectors are the job's children)."""
    began, last_save = time.time(), time.time()
    while not done.wait(timeout=20):
        if time.time() >= deadline and job.poll() is None:
            STOPPED_ON_TIME.append((time.time() - began) / 3600)
            say(f"{STOPPED_ON_TIME[0]:.2f} h trained: stopping (the run resumes from its last iteration)")
            os.killpg(job.pid, signal.SIGINT)
            try:
                job.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(job.pid, signal.SIGKILL)
            return
        if time.time() - last_save >= LIMITS["save_every_minutes"] * 60:
            last_save = time.time()
            try:
                save(quiet=True)
            except OSError as error:  # a file changing under the copy: the next save takes it
                say(f"a save in passing failed ({error}); the next one follows")


def save(quiet: bool = False) -> None:
    """The run's folder (and the games, when asked) to /kaggle/working/out, plus a short summary."""
    name = str(RECIPE["name"])
    source = REPO / "network" / "runs" / name
    if source.is_dir():
        shutil.copytree(source, OUT / "runs" / name, dirs_exist_ok=True)
    games = REPO / "network" / "data" / name
    if LIMITS["keep_games"] and games.is_dir() and not quiet:
        shutil.copytree(games, OUT / "data" / name, dirs_exist_ok=True)
    made = sorted((OUT / "runs" / name).rglob("*.pt"), key=lambda p: p.stat().st_mtime) if source.is_dir() else []
    summary = {
        "run": name,
        "recipe": RECIPE,
        "pcsa_ref": FILES["pcsa_ref"],
        "champions_gym": FILES["cg_version"],
        "minutes": round((time.time() - START) / 60, 1),
        "hours_trained": round(STOPPED_ON_TIME[0], 2) if STOPPED_ON_TIME else None,  # None: it ended by itself
        "checkpoints": [str(p.relative_to(OUT)) for p in made[-10:]],
        "newest": str(made[-1].relative_to(OUT)) if made else None,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if not quiet:
        say(f"saved to {OUT}: {len(made)} checkpoint file(s); newest {summary['newest']}")


def main() -> None:
    check_machine()
    get_repo()
    install()
    restore_previous()
    code = 1
    try:
        code = train()
    finally:
        save()
    say("training finished" if code == 0 else f"training ended with exit code {code} (see out/train.log)")
    if code != 0:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
