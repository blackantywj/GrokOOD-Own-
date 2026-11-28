"""Discover methods in a GrokOOD checkout and launch their training scripts."""
import argparse
from configparser import ConfigParser, Error as ConfigError
import os
from pathlib import Path
import shlex
import subprocess
import sys


def workspace(start):
    for root in (start, *start.parents):
        if (root / "configs/common.ini").is_file():
            return root
    raise ValueError("No configs/common.ini found. Run inside the checkout or pass --root PATH.")


def settings(root, name):
    methods = {p.stem: p for p in (root / "configs/methods").glob("*.ini")}
    if name not in methods:
        raise ValueError(f"Unknown method {name!r}. Available: {', '.join(sorted(methods))}")
    cfg = ConfigParser(interpolation=None)
    cfg.optionxform = str  # Preserve environment variable names.
    for path in (root / "configs/common.ini", methods[name], root / "configs/local.ini"):
        if path.name == "local.ini" and not path.exists():
            continue
        with path.open(encoding="utf-8") as stream:
            cfg.read_file(stream, source=str(path))
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(prog="grokood")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="path to the project checkout")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="list methods in the checkout")
    train = commands.add_parser("train", help="launch a method with the shared run settings")
    train.add_argument("method")
    train.add_argument("--config", help="override model config (relative to the checkout or absolute)")
    train.add_argument("--dry-run", action="store_true", help="print the launch command without running it")
    args = parser.parse_args(argv)
    try:
        root = workspace(args.root.resolve())
        if args.action == "list":
            for manifest in sorted((root / "configs/methods").glob("*.ini")):
                print(manifest.stem)
            return 0
        cfg = settings(root, args.method)
        run = cfg["run"]
        if run.getint("processes") < 1:
            raise ValueError("processes must be positive")
        launcher = (root / cfg["method"]["launcher"]).resolve()
        model_config = (root / (args.config or cfg["method"]["config"])).resolve()
        for path in (launcher, model_config):
            if not path.is_file():
                raise ValueError(f"Missing file: {path}")
        overrides = dict(cfg["environment"]) if cfg.has_section("environment") else {}
        overrides.update(CONFIG=str(model_config), PYTHON=sys.executable,
                         WORK_DIR=str((root / run["output_root"] / args.method).resolve()),
                         NPROC_PER_NODE=str(run.getint("processes")), SEED=str(run.getint("seed")))
        cmd = ["bash", str(launcher)]
        if args.dry_run:
            print(shlex.join(["env", *(f"{k}={v}" for k, v in overrides.items()), *cmd]))
            return 0
        return subprocess.run(cmd, cwd=root, env={**os.environ, **overrides}).returncode
    except (ConfigError, KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
