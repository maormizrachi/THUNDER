#!/usr/bin/env python3

"""THUNDER: Test Harness for Unified Numerical Development, Evaluation, and Regression."""

from __future__ import annotations

import argparse
import atexit
from datetime import datetime
import json
import math
import os
import re
import signal
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple


# Global registry of SLURM job IDs submitted by this process.
_active_job_ids: Set[str] = set()
_nohup_mode: bool = False
_module_output_cache: Optional[str] = None
RUN_INFO_FILENAME = "run_info.txt"
CAMPAIGN_PLAN_FILENAME = "campaign.json"


def _cancel_all_jobs(signum: Optional[int] = None, frame: Any = None) -> None:
    """Cancel all SLURM jobs submitted by this THUNDER session."""
    if _nohup_mode or not _active_job_ids:
        if signum:
            raise SystemExit(130)
        return
    ids = list(_active_job_ids)
    _active_job_ids.clear()
    sys.stdout.write(f"\n\033[33mInterrupt received — cancelling {len(ids)} SLURM job(s)...\033[0m\n")
    sys.stdout.flush()
    subprocess.run(["scancel", *ids],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sys.stdout.write("\033[33mAll jobs cancelled.\033[0m\n")
    sys.stdout.flush()
    raise SystemExit(130)


def register_job_id(job_id: str) -> None:
    """Register a SLURM job ID for cleanup on interrupt."""
    if job_id:
        _active_job_ids.add(job_id)


def unregister_job_id(job_id: str) -> None:
    """Remove a completed job ID from the cleanup set."""
    _active_job_ids.discard(job_id)


def real_datetime() -> str:
    """Return the current local time with an explicit timezone."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def capture_module_output() -> str:
    """Capture the submission environment's ``ml`` output once."""
    global _module_output_cache
    if _module_output_cache is not None:
        return _module_output_cache
    command = (
        "if command -v ml >/dev/null 2>&1; then "
        "ml 2>&1; "
        "elif command -v module >/dev/null 2>&1; then "
        "module list 2>&1; "
        "else printf '%s\\n' 'ml/module command unavailable'; fi"
    )
    result = subprocess.run(
        ["bash", "-lc", command],
        capture_output=True,
        text=True,
    )
    output = (result.stdout + result.stderr).strip()
    _module_output_cache = output or "ml produced no output"
    return _module_output_cache


def run_info_path(artifact: Path) -> Path:
    return artifact / RUN_INFO_FILENAME


def append_run_info(artifact: Path, lines: Sequence[str]) -> None:
    """Append human-readable lifecycle information to the single info file."""
    path = run_info_path(artifact)
    with path.open("a", encoding="utf-8") as stream:
        for line in lines:
            stream.write(f"{line}\n")


def initialize_run_info(artifact: Path, test: Dict[str, Any],
                        project_root: Path, args: argparse.Namespace,
                        mode: str, run_mode: str) -> None:
    """Create the one per-test metadata file before work is submitted."""
    info = test["info"]
    test_id = str(test["id"])
    timeout_value = test_timeout_seconds(info, test_id, mode)
    task_count = metadata_value(
        info, "SLURM_NTASKS", mode,
        metadata_value(info, "MPI_NP", mode, None),
    )
    memory_per_cpu = metadata_value(
        info, "SLURM_MEM_PER_CPU", mode,
        metadata_value(info, "MEM_PER_CPU", mode, None),
    )
    partition = (
        test.get("_partition")
        or args.partition
        or metadata_value(info, "SLURM_PARTITION", mode, None)
        or ("local" if run_mode == "direct" else "default")
    )
    requested_nodes = (
        test.get("_run_nodes")
        or metadata_value(info, "SLURM_NODES", mode, None)
        or "automatic"
    )
    requested_cores = task_count or (args.nproc if run_mode == "direct" else 1)
    origin = test.get("context_name", "root")
    module_output = capture_module_output()
    lines = [
        "THUNDER test information",
        f"Test name: {test_id}",
        f"Origin: {'' if origin == 'root' else origin}",
        f"Project root: {project_root}",
        f"Test directory: {test['directory']}",
        f"Mode: {mode}",
        f"Run mode: {run_mode}",
        f"Start time: {real_datetime()}",
        "Status: submitted",
        f"Requested cores: {requested_cores}",
        f"Requested nodes: {requested_nodes}",
        f"Memory per CPU: {memory_per_cpu or 'default'}",
        f"Partition: {partition}",
        f"Run time limit: {format_slurm_time(timeout_value)}",
        "Build time limit: 00:20:00",
        f"Submission host: {os.uname().nodename}",
        "Modules (submission host; output of ml):",
        module_output,
        f"Build stdout log: {artifact / 'build.stdout.log'}",
        f"Build stderr log: {artifact / 'build.stderr.log'}",
        f"Run stdout log: {artifact / 'run.stdout.log'}",
        f"Run stderr log: {artifact / 'run.stderr.log'}",
        "",
    ]
    run_info_path(artifact).write_text("\n".join(lines) + "\n", encoding="utf-8")


def complete_run_info(artifact: Path, status: str, result: str,
                      exit_code: Optional[int] = None) -> None:
    """Record final lifecycle information for a test."""
    lines = [
        f"End time: {real_datetime()}",
        f"Status: {status}",
        f"Result: {result}",
    ]
    if exit_code is not None:
        lines.append(f"Run exit code: {exit_code}")
    append_run_info(artifact, ["", *lines])


def info_field(artifact: Path, field: str) -> str:
    """Read the last value of a scalar field from run_info.txt."""
    path = run_info_path(artifact)
    if not path.exists():
        return ""
    prefix = f"{field}:"
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return ""


def info_epoch(artifact: Path, field: str) -> int:
    value = info_field(artifact, field)
    if not value:
        return 0
    try:
        return int(datetime.fromisoformat(value).timestamp())
    except ValueError:
        return 0


def shell_module_capture(info_path: Path, label: str) -> str:
    """Return shell commands that append ``ml`` output to run_info.txt."""
    quoted_path = shlex.quote(str(info_path))
    quoted_label = shlex.quote(f"{label}:")
    return (
        f"printf '%s\\n' {quoted_label} >>{quoted_path}; "
        f"if command -v ml >/dev/null 2>&1; then "
        f"ml >>{quoted_path} 2>&1 || true; "
        f"elif command -v module >/dev/null 2>&1; then "
        f"module list >>{quoted_path} 2>&1 || true; "
        f"else printf '%s\\n' 'ml/module command unavailable' >>{quoted_path}; fi"
    )


def shell_thread_binding(threads: int) -> str:
    """Shell line giving each MPI rank its own cores for its threads.

    SLURM's --cpus-per-task reserves the cores, but mpirun places the ranks itself, and most implementations pin a
    rank to one core. The line asks `mpirun --version` in the job's own environment which MPI it is and exports that
    implementation's setting, so the tests' mpirun lines need no change. Open MPI 5 accepts cores per rank only on
    the command line (the environment form makes mpirun fail), so there the ranks are left unbound instead.
    """
    return (
        'case "$(mpirun --version 2>&1)" in '
        f'*"Open MPI) 4."*) export OMPI_MCA_rmaps_base_cpus_per_rank={threads} '
        'OMPI_MCA_hwloc_base_binding_policy=core ;; '
        '*"Open MPI"*) export PRTE_MCA_hwloc_default_binding_policy=none ;; '
        '*"Intel(R) MPI"*) export I_MPI_PIN_DOMAIN=omp ;; '
        f'*HYDRA*|*MPICH*) export HYDRA_BINDING=core:{threads} ;; '
        'esac'
    )


def shell_collect_outputs(run_directory: Path, artifact: Path, marker: Path) -> str:
    """Return shell code that copies outputs created during a run to its artifact."""
    if run_directory.resolve() == artifact.resolve():
        return f"rm -f {shlex.quote(str(marker))}"
    source_text = str(run_directory)
    source = shlex.quote(source_text)
    destination_root = shlex.quote(str(artifact))
    marker_path = shlex.quote(str(marker))
    return (
        "while IFS= read -r -d '' output; do "
        f"relative=\"${{output#{source_text}/}}\"; "
        f"destination={destination_root}/\"$relative\"; "
        "mkdir -p \"$(dirname \"$destination\")\"; "
        "cp -a \"$output\" \"$destination\"; "
        f"done < <(find {source} -type f -newer {marker_path} "
        "! -path '*/__pycache__/*' ! -name '*.pyc' -print0); "
        f"rm -f {marker_path}"
    )


def collect_generated_outputs(project_root: Path, test: Dict[str, Any],
                              artifact: Path) -> None:
    """Reconcile source-cwd outputs into the artifact before checking."""
    if as_bool(test["info"].get("DUAL_MODE", False)):
        return
    run_start_epoch = info_epoch(artifact, "Run start time")
    if run_start_epoch == 0:
        return
    source = test_input_directory(project_root, test)
    if not source.is_dir() or source == artifact:
        return
    for attempt in range(3):
        for output in source.rglob("*"):
            if not output.is_file() or "__pycache__" in output.parts or output.suffix == ".pyc":
                continue
            try:
                if output.stat().st_mtime < run_start_epoch:
                    continue
                relative = output.relative_to(source)
                destination = artifact / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(output, destination)
            except OSError:
                continue
        if attempt < 2:
            time.sleep(0.2)


class ThunderError(RuntimeError):
    """A user-facing THUNDER configuration or execution error."""


def load_json(path: Path) -> Dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except OSError as error:
        raise ThunderError(f"Unable to read configuration {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ThunderError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ThunderError(f"Configuration {path} must contain a JSON object")
    return value


def validate_config(config: Dict[str, Any], config_path: Path) -> None:
    if config.get("schema_version") != 1:
        raise ThunderError(f"{config_path}: schema_version must be 1")
    if not isinstance(config.get("project_root"), str):
        raise ThunderError(f"{config_path}: project_root must be a string")
    discovery = config.get("discovery")
    if not isinstance(discovery, dict) or not discovery.get("test_roots"):
        raise ThunderError(f"{config_path}: discovery.test_roots must be configured")
    categories = config.get("test_categories")
    if categories is not None:
        if not isinstance(categories, list) or not categories:
            raise ThunderError(f"{config_path}: test_categories must be a non-empty array")
        if any(not isinstance(category, str) or not category for category in categories):
            raise ThunderError(f"{config_path}: test_categories entries must be non-empty strings")
        if len(set(categories)) != len(categories):
            raise ThunderError(f"{config_path}: test_categories entries must be unique")
    build = config.get("build") or next(iter((config.get("builds") or {}).values()), None)
    if not isinstance(build, dict):
        raise ThunderError(f"{config_path}: build or builds must be configured")


def parse_scalar(raw_value: str) -> Any:
    value = raw_value.strip()
    if not value:
        return ""
    if value[0] in "[{":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    try:
        tokens = shlex.split(value, comments=False, posix=True)
    except ValueError as error:
        raise ThunderError(f"Invalid REGRESSION_INFO value {raw_value!r}: {error}") from error
    if len(tokens) == 1:
        return tokens[0]
    return " ".join(tokens)


def parse_regression_info(path: Path) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ThunderError(f"Unable to read {path}: {error}") from error

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ThunderError(f"{path}:{line_number}: expected KEY=value")
        key, raw_value = stripped.split("=", 1)
        key = key.strip()
        if not key or any(character.isspace() for character in key):
            raise ThunderError(f"{path}:{line_number}: invalid key {key!r}")
        values[key] = parse_scalar(raw_value)
    return values


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return shlex.split(str(value))


def replace_placeholders(value: str, placeholders: Dict[str, Any]) -> str:
    result = value
    for key in sorted(placeholders, key=len, reverse=True):
        result = result.replace("${" + key + "}", str(placeholders[key]))
        result = result.replace("{" + key + "}", str(placeholders[key]))
    return result


def command_with_placeholders(command: Sequence[Any], placeholders: Dict[str, Any]) -> List[str]:
    result: List[str] = []
    for item in command:
        token = str(item)
        if token.startswith("{") and token.endswith("}") and token[1:-1] in placeholders:
            replacement = placeholders[token[1:-1]]
            if isinstance(replacement, list):
                result.extend(str(part) for part in replacement)
            elif replacement is not None:
                result.append(str(replacement))
            continue
        result.append(replace_placeholders(token, placeholders))
    return result


def shell_command(value: Any, placeholders: Dict[str, Any]) -> str:
    return replace_placeholders(str(value), placeholders)


def format_slurm_time(value: Any) -> str:
    text = str(value)
    if ":" in text:
        return text
    seconds = max(1, int(math.ceil(float(text))))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def parse_slurm_time_limit(value: Any) -> int:
    """Parse a Slurm time limit into seconds.

    Slurm accepts ``minutes``, ``minutes:seconds``, ``hours:minutes:seconds``,
    and the corresponding ``days-...`` forms.
    """
    text = str(value).strip()
    if not text:
        raise ThunderError("SLURM_TIME_LIMIT must not be empty")

    days = 0
    clock = text
    has_days = "-" in text
    if has_days:
        day_text, clock = text.split("-", 1)
        if not day_text.isdigit():
            raise ThunderError(f"Invalid SLURM_TIME_LIMIT: {text!r}")
        days = int(day_text)

    fields = clock.split(":")
    if not all(field.isdigit() for field in fields):
        raise ThunderError(f"Invalid SLURM_TIME_LIMIT: {text!r}")
    numbers = [int(field) for field in fields]
    if has_days:
        if len(numbers) == 1:
            hours, minutes, seconds = numbers[0], 0, 0
        elif len(numbers) == 2:
            hours, minutes, seconds = numbers[0], numbers[1], 0
        elif len(numbers) == 3:
            hours, minutes, seconds = numbers
        else:
            raise ThunderError(f"Invalid SLURM_TIME_LIMIT: {text!r}")
    else:
        if len(numbers) == 1:
            hours, minutes, seconds = 0, numbers[0], 0
        elif len(numbers) == 2:
            hours, minutes, seconds = 0, numbers[0], numbers[1]
        elif len(numbers) == 3:
            hours, minutes, seconds = numbers
        else:
            raise ThunderError(f"Invalid SLURM_TIME_LIMIT: {text!r}")

    if minutes >= 60 or seconds >= 60:
        raise ThunderError(f"Invalid SLURM_TIME_LIMIT: {text!r}")
    total = days * 86400 + hours * 3600 + minutes * 60 + seconds
    if total <= 0:
        raise ThunderError("SLURM_TIME_LIMIT must be positive")
    return total


def test_timeout_seconds(info: Dict[str, Any], test_id: str, mode: str) -> int:
    """Return the running-time limit for a test in seconds."""
    explicit = metadata_value(info, "TIMEOUT", mode)
    if explicit is not None and str(explicit).strip() != "":
        return max(1, int(math.ceil(float(explicit))))
    scheduler_limit = metadata_value(info, "SLURM_TIME_LIMIT", mode)
    if scheduler_limit is not None and str(scheduler_limit).strip() != "":
        return parse_slurm_time_limit(scheduler_limit)
    tags = {tag.lower() for tag in str(info.get("TAGS", "")).split()}
    if test_id.rsplit("/", 1)[-1] == "moving_slab":
        return 90 * 60
    if "mpi" in tags:
        return 30 * 60
    return 15 * 60


def slurm_project_args(args: argparse.Namespace) -> List[str]:
    if not args.project:
        return []
    return [f"--project={args.project}"]


def slurm_node_args(args: argparse.Namespace) -> List[str]:
    exclude = getattr(args, "exclude", None)
    if not exclude:
        return []
    return [f"--exclude={exclude}"]


def is_mpi_test(info: Dict[str, Any]) -> bool:
    return "mpi" in {tag.lower() for tag in str(info.get("TAGS", "")).split()}


def exclusive_requested(info: Dict[str, Any], mode: str,
                        extra_slurm_args: Sequence[str]) -> bool:
    explicit = metadata_value(info, "EXCLUSIVE", mode)
    if explicit is not None:
        return as_bool(explicit)
    if any(item in {"--exclusive", "-x"} for item in extra_slurm_args):
        return True
    return is_mpi_test(info)


def command_text(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def option_dest(option: Dict[str, Any]) -> str:
    return str(option.get("dest") or str(option["flags"][0]).lstrip("-").replace("-", "_"))


def config_options(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    options = config.get("options", [])
    if isinstance(options, dict):
        normalized: List[Dict[str, Any]] = []
        for name, definition in options.items():
            item = dict(definition)
            item.setdefault("flags", ["--" + name.replace("_", "-")])
            item.setdefault("dest", name)
            normalized.append(item)
        return normalized
    if not isinstance(options, list):
        raise ThunderError("config.json 'options' must be an object or array")
    return [dict(item) for item in options]


def add_config_options(parser: argparse.ArgumentParser, config: Dict[str, Any]) -> None:
    for option in config_options(config):
        flags = option.get("flags")
        if not isinstance(flags, list) or not flags:
            raise ThunderError("Every configured option needs a non-empty 'flags' array")
        kwargs: Dict[str, Any] = {
            "dest": option_dest(option),
            "help": str(option.get("help", "")),
        }
        option_type = str(option.get("type", "string"))
        if option_type == "bool":
            kwargs["action"] = "store_true"
            kwargs["default"] = as_bool(option.get("default", False))
        else:
            kwargs["default"] = option.get("default")
            if option_type == "int":
                kwargs["type"] = int
            elif option_type == "float":
                kwargs["type"] = float
            elif option_type == "enum":
                kwargs["choices"] = option.get("choices", [])
            elif option_type == "list":
                kwargs["action"] = "append"
            elif option_type != "string":
                raise ThunderError(f"Unsupported option type {option_type!r}")
        cmake = option.get("cmake")
        if cmake:
            kwargs["help"] += f" [CMake: {json.dumps(cmake, sort_keys=True)}]"
        parser.add_argument(*[str(flag) for flag in flags], **kwargs)


def build_parser(config: Dict[str, Any], config_path: Path) -> argparse.ArgumentParser:
    defaults = config.get("defaults", {})
    parser = argparse.ArgumentParser(
        description=str(config.get("description", "THUNDER regression test runner"))
    )
    parser.add_argument("--thunder-config", default=str(config_path),
                        help="THUNDER project config.json path")
    parser.add_argument("--list-tests", action="store_true", help="List discovered tests and exit")
    parser.add_argument("--test", action="append", help="Run only this test; repeatable")
    parser.add_argument("--mode", choices=["serial", "mpi", "all", "serial_then_mpi", "mpi_then_serial"],
                        default=str(defaults.get("mode", "all")),
                        help="Filter tests by TAGS")
    categories = config.get("test_categories")
    if categories:
        parser.add_argument("--category", choices=categories,
                            help="Filter tests by CATEGORY")
    parser.add_argument("--nproc", type=int, default=os.cpu_count() or 1,
                        help="Build parallelism (local mode)")
    parser.add_argument("--compile-jobs", type=int, default=8,
                        help="Number of CPUs for SLURM build jobs (default: 8)")
    parser.add_argument("--artifact-dir", help="Override the regression artifact directory")
    parser.add_argument("--keep-artifacts", action="store_true",
                        help="Compatibility option; test metadata is always retained")
    parser.add_argument("--verbose", action="store_true", help="Print commands and subprocess output")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved work without executing")
    parser.add_argument("--recheck", action="store_true", help="Run checks against the latest artifact")
    parser.add_argument(
        "--rerun-failed", nargs="?", const="latest", metavar="CAMPAIGN",
        help=("Rerun non-passing tests from the latest campaign, or from an "
              "optional campaign timestamp/path"),
    )
    parser.add_argument("--clean-results", action="store_true",
                        help="Delete the configured regression artifact directory")
    parser.add_argument("--local", action="store_true", help="Run SLURM tests directly")
    parser.add_argument("--partition", help="Override the SLURM partition")
    parser.add_argument("--exclude", help="Exclude SLURM nodes (comma-separated names/ranges)")
    parser.add_argument("--use-threads", action="store_true",
                        help="Give each rank of a test sized by SLURM_MEM_PER_CPU the cores its node's memory leaves "
                             "idle, as threads: cores per node / ranks per node, at most a socket's share when ranks "
                             "share sockets (--cpus-per-task, OMP_NUM_THREADS)")
    parser.add_argument("--project", help="SLURM project/account for submitted jobs")
    parser.add_argument("--sequential", action="store_true", help="Run tests sequentially (alias for --no-concurrent)")
    parser.add_argument("--no-concurrent", action="store_true", help="Run tests sequentially")
    parser.add_argument("--concurrent", type=int, default=0, metavar="N",
                        help="Max concurrent tests (0=unlimited, default)")
    parser.add_argument("--nohup", action="store_true",
                        help="Do not cancel SLURM jobs on interrupt (non-interactive)")
    add_config_options(parser, config)
    return parser


def infer_mode_for_explicit_tests(args: argparse.Namespace,
                                  argv: Optional[Sequence[str]]) -> None:
    """Allow --test to select either serial or MPI unless --mode was explicit."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    mode_was_explicit = any(
        argument == "--mode" or argument.startswith("--mode=")
        for argument in arguments
    )
    if args.test and not mode_was_explicit:
        args.mode = "all"


def resolve_project_root(config: Dict[str, Any], config_path: Path) -> Path:
    config_directory = config_path.parent.resolve()
    project_root = Path(str(config.get("project_root", ".")))
    if not project_root.is_absolute():
        project_root = config_directory / project_root
    return project_root.resolve()


def load_contexts(config: Dict[str, Any], config_path: Path,
                  context_name: str = "root",
                  visited: Optional[set] = None) -> List[Dict[str, Any]]:
    if visited is None:
        visited = set()
    resolved_path = config_path.resolve()
    if resolved_path in visited:
        raise ThunderError(f"Recursive subproject configuration detected at {resolved_path}")
    visited.add(resolved_path)
    project_root = resolve_project_root(config, resolved_path)
    context = {
        "config": config,
        "config_path": resolved_path,
        "project_root": project_root,
        "name": context_name,
    }
    contexts = [context]
    for subproject in config.get("subprojects", []):
        if isinstance(subproject, str):
            subproject_name = Path(subproject).stem
            subproject_config_path = subproject
        else:
            subproject_name = str(subproject.get("name", Path(str(subproject["config"])).stem))
            subproject_config_path = str(subproject["config"])
        child_path = Path(subproject_config_path)
        if not child_path.is_absolute():
            child_path = project_root / child_path
        child_path = child_path.resolve()
        child_config = load_json(child_path)
        validate_config(child_config, child_path)
        child_project_root = resolve_project_root(child_config, child_path)
        # Apply parent-declared option_overrides to child's option defaults
        if isinstance(subproject, dict):
            overrides = subproject.get("option_overrides", {})
            if overrides:
                for option in child_config.get("options", []):
                    dest = option.get("dest", "")
                    if dest in overrides:
                        raw = str(overrides[dest])
                        option["default"] = replace_placeholders(
                            raw, {"project_root": str(project_root)}
                        )
        # Resolve {project_root} in child option defaults using child's project root
        for option in child_config.get("options", []):
            default = option.get("default")
            if isinstance(default, str) and "{project_root}" in default:
                option["default"] = replace_placeholders(
                    default, {"project_root": str(child_project_root)}
                )
        contexts.extend(load_contexts(child_config, child_path, subproject_name, visited.copy()))
    return contexts


def merged_config_options(contexts: List[Dict[str, Any]],
                          root_config: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(root_config)
    options: List[Dict[str, Any]] = []
    seen = set()
    for context in contexts:
        for option in config_options(context["config"]):
            identity = option_dest(option)
            if identity in seen:
                continue
            options.append(option)
            seen.add(identity)
    merged["options"] = options
    return merged


def discover_tests(config: Dict[str, Any], project_root: Path) -> List[Dict[str, Any]]:
    discovery = config.get("discovery", {})
    metadata_name = str(discovery.get("metadata", "REGRESSION_INFO"))
    roots = discovery.get("test_roots", [])
    if not isinstance(roots, list) or not roots:
        raise ThunderError("config.json discovery.test_roots must be a non-empty array")

    discovered: List[Dict[str, Any]] = []
    for root_definition in roots:
        if isinstance(root_definition, str):
            root_path = root_definition
            namespace = Path(root_definition).name
        else:
            root_path = str(root_definition["path"])
            namespace = str(root_definition.get("namespace", Path(root_path).name))
        root = (project_root / root_path).resolve()
        if not root.is_dir():
            continue
        for metadata in sorted(root.rglob(metadata_name)):
            test_directory = metadata.parent
            info = parse_regression_info(metadata)
            relative = test_directory.relative_to(root).as_posix()
            test_name = relative if relative != "." else test_directory.name
            info.setdefault("TEST_ID", test_name)
            info.setdefault("BUILD_TARGET", test_directory.name)
            entry = {
                "info": info,
                "directory": test_directory,
                "metadata": metadata,
                "namespace": namespace,
                "provider": namespace,
                "relative": relative,
            }
            if as_bool(info.get("DUAL_MODE", False)):
                entry["family_id"] = str(info["TEST_ID"])
                # Distinct identities survive concurrent phase selection and
                # keep builds/results separate while sharing source and inputs.
                for mode in ("mpi", "serial"):
                    variant = dict(info)
                    variant["TAGS"] = mode
                    if mode == "serial":
                        variant["TEST_ID"] = f"{info['TEST_ID']}_serial"
                        variant["BUILD_TARGET"] = f"{info['BUILD_TARGET']}_serial"
                        variant["MPI_NP"] = "1"
                        variant["SLURM_NTASKS"] = "1"
                    for key, value in info.items():
                        suffix = f"_{mode.upper()}"
                        if key.endswith(suffix):
                            variant[key[:-len(suffix)]] = value
                    discovered.append(dict(entry, info=variant))
            else:
                discovered.append(entry)

    names: Dict[str, int] = {}
    for item in discovered:
        names[str(item["info"]["TEST_ID"])] = names.get(str(item["info"]["TEST_ID"]), 0) + 1
    for item in discovered:
        base_name = str(item["info"]["TEST_ID"])
        if names[base_name] > 1:
            item["id"] = f"{item['namespace']}/{base_name}"
        else:
            item["id"] = base_name
        item["info"]["TEST_ID"] = item["id"]
        family_id = item.get("family_id")
        if family_id and names.get(family_id, 0) > 1:
            item["family_id"] = f"{item['namespace']}/{family_id}"
    return discovered


def discover_all_tests(contexts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tests: List[Dict[str, Any]] = []
    for context in contexts:
        context_tests = discover_tests(context["config"], context["project_root"])
        for test in context_tests:
            test["config"] = context["config"]
            test["config_path"] = context["config_path"]
            test["project_root"] = context["project_root"]
            test["context_name"] = context["name"]
            test["local_id"] = str(test["info"].get("TEST_ID", test["id"]))
            tests.append(test)

    names: Dict[str, int] = {}
    for test in tests:
        names[test["local_id"]] = names.get(test["local_id"], 0) + 1
    for test in tests:
        local_id = test["local_id"]
        test["id"] = (
            f"{test['context_name']}/{local_id}"
            if names[local_id] > 1 else local_id
        )
        test["info"]["TEST_ID"] = test["id"]
        family_id = test.get("family_id")
        if family_id and names.get(family_id, 0) > 1:
            test["family_id"] = f"{test['context_name']}/{family_id}"
    return tests


def validate_test_categories(tests: Iterable[Dict[str, Any]],
                             config: Dict[str, Any]) -> None:
    categories = config.get("test_categories")
    if not categories:
        return
    allowed = set(categories)
    expected = ", ".join(str(category) for category in categories)
    for test in tests:
        category = test["info"].get("CATEGORY")
        identity = f"{test['id']} ({test['metadata']})"
        if not isinstance(category, str) or not category:
            raise ThunderError(f"{identity}: missing CATEGORY; expected one of: {expected}")
        if category not in allowed:
            raise ThunderError(
                f"{identity}: invalid CATEGORY {category!r}; expected one of: {expected}"
            )


def test_matches_mode(test: Dict[str, Any], mode: str) -> bool:
    if mode == "all":
        return True
    tags = {str(tag).lower() for tag in as_list(test["info"].get("TAGS", ""))}
    return mode in tags


def test_matches_category(test: Dict[str, Any], category: Optional[str]) -> bool:
    return category is None or test["info"].get("CATEGORY") == category


def selected_tests(tests: List[Dict[str, Any]], args: argparse.Namespace,
                   config: Dict[str, Any], strict_mode: bool = True) -> List[Dict[str, Any]]:
    category = getattr(args, "category", None)
    selected = [
        test for test in tests
        if test_matches_mode(test, args.mode) and test_matches_category(test, category)
    ]
    if args.test:
        wanted = set(args.test)
        aliases = {str(test["info"].get("LEGACY_TEST_ID")) for test in tests
                   if test["info"].get("LEGACY_TEST_ID")}
        aliases.update(str(test["family_id"]) for test in selected if test.get("family_id"))
        selected = [
            test for test in selected
            if test["id"] in wanted or test["info"].get("LEGACY_TEST_ID") in wanted
            or test.get("family_id") in wanted
        ]
        unknown = wanted - {str(test["id"]) for test in selected}
        unknown -= aliases
        if unknown and strict_mode:
            raise ThunderError(
                "Unknown or mode/category-filtered test: " + ", ".join(sorted(unknown))
            )
    return expand_test_dependencies(tests, selected, args.mode)


def test_dependencies(test: Dict[str, Any]) -> List[str]:
    return [str(value) for value in as_list(test["info"].get("DEPENDS_ON", ""))]


def expand_test_dependencies(tests: List[Dict[str, Any]], selected: List[Dict[str, Any]],
                             mode: str) -> List[Dict[str, Any]]:
    """Include selected tests' transitive dependencies and validate the graph."""
    by_id = {str(test["id"]): test for test in tests}
    result = list(selected)
    included = {str(test["id"]) for test in result}
    visiting: set = set()
    visited: set = set()

    def visit(test_id: str) -> None:
        if test_id in visiting:
            raise ThunderError(f"Dependency cycle detected at test: {test_id}")
        if test_id in visited:
            return
        test = by_id.get(test_id)
        if test is None:
            raise ThunderError(f"Unknown test dependency: {test_id}")
        if not test_matches_mode(test, mode):
            raise ThunderError(f"Mode-filtered test dependency: {test_id}")
        visiting.add(test_id)
        for dependency_id in test_dependencies(test):
            visit(dependency_id)
            if dependency_id not in included:
                result.append(by_id[dependency_id])
                included.add(dependency_id)
        visiting.remove(test_id)
        visited.add(test_id)

    for selected_test in list(result):
        visit(str(selected_test["id"]))
    return result


def ordered_tests_by_dependencies(selected: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return tests in stable topological order."""
    by_id = {str(test["id"]): test for test in selected}
    ordered: List[Dict[str, Any]] = []
    visited: set = set()

    def visit(test: Dict[str, Any]) -> None:
        test_id = str(test["id"])
        if test_id in visited:
            return
        for dependency_id in test_dependencies(test):
            if dependency_id not in by_id:
                raise ThunderError(f"Dependency {dependency_id} is not selected for {test_id}")
            visit(by_id[dependency_id])
        visited.add(test_id)
        ordered.append(test)

    for selected_test in selected:
        visit(selected_test)
    return ordered


def dependency_outcome(test: Dict[str, Any], statuses: Dict[str, str]) -> Tuple[str, List[str]]:
    """Return ready, waiting, or blocked for a dependency-aware test."""
    dependencies = test_dependencies(test)
    failed = [
        dependency_id for dependency_id in dependencies
        if statuses.get(dependency_id) in TERMINAL_STATES
        and statuses.get(dependency_id) != STATUS_PASS
    ]
    if failed:
        return "blocked", failed
    if all(statuses.get(dependency_id) == STATUS_PASS for dependency_id in dependencies):
        return "ready", []
    return "waiting", []


def placeholders(project_root: Path, build_dir: Path, test: Dict[str, Any],
                 binary: Path, args: argparse.Namespace) -> Dict[str, Any]:
    info = test["info"]
    values: Dict[str, Any] = {
        "project_root": project_root,
        "build_dir": build_dir,
        "test_dir": test["directory"],
        "metadata": test["metadata"],
        "test_id": test["id"],
        "build_id": test["info"].get("BUILD_ID", test["relative"].split("/")[-1]),
        "build_target": info.get("BUILD_TARGET", test["directory"].name),
        "build_test_name": info.get("BUILD_TEST_NAME", info.get("BUILD_TARGET", test["directory"].name)),
        "binary": binary,
        "nproc": args.nproc,
        "test.build_args": info.get("BUILD_ARGS", ""),
        "test.run_args": info.get("RUN_ARGS", ""),
    }
    for key, value in info.items():
        values[f"test.{key}"] = value
    for key, value in vars(args).items():
        if value is not None and not isinstance(value, (list, dict)):
            values[key] = value
    return values


def cmake_arguments(config: Dict[str, Any], args: argparse.Namespace,
                    build: Dict[str, Any]) -> List[str]:
    result = [str(item) for item in build.get("configure_args", [])]
    for option in config_options(config):
        destination = option_dest(option)
        value = getattr(args, destination, option.get("default"))
        if value is None:
            continue
        mapping = option.get("cmake")
        if mapping:
            mappings = mapping.items() if isinstance(mapping, dict) else mapping
            if isinstance(mapping, dict):
                mappings = mapping.items()
            for key, mapped_value in mappings:
                if isinstance(mapped_value, bool):
                    mapped_value = "ON" if mapped_value else "OFF"
                text = str(mapped_value)
                if "{value}" in text:
                    text = text.replace("{value}", str(value))
                elif option.get("type") == "bool":
                    if not as_bool(value):
                        continue
                else:
                    text = str(value)
                argument = f"-D{key}={text}"
                if argument not in result:
                    result.append(argument)
        mode_mapping = option.get("mode_cmake", {})
        if isinstance(mode_mapping, dict) and args.mode in mode_mapping:
            argument = "-D" + str(mode_mapping[args.mode])
            if argument not in result:
                result.append(argument)
    return result


def build_argument_cmake(info: Dict[str, Any], build: Dict[str, Any]) -> List[str]:
    result: List[str] = []
    mappings = build.get("argument_cmake", {})
    for argument in as_list(info.get("BUILD_ARGS", "")):
        if argument.startswith("-D"):
            result.append(argument)
            continue
        name, separator, value = argument.partition("=")
        template = mappings.get(name)
        if template is None:
            raise ThunderError(
                f"Unsupported build argument {argument!r}; add it to build.argument_cmake"
            )
        replacement = str(template).replace("{value}", value if separator else "1")
        result.append(f"-D{replacement}")
    return result


def provider_config(config: Dict[str, Any], test: Dict[str, Any],
                    section: str, fallback: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    provider = str(test.get("provider", "default"))
    configured = config.get(section + "s", {})
    if isinstance(configured, dict) and provider in configured:
        return dict(configured[provider])
    if fallback is not None:
        return dict(fallback)
    return dict(config.get(section, {}))


def metadata_value(info: Dict[str, Any], field: str, mode: str,
                   default: Any = None) -> Any:
    mode_key = mode.upper()
    if f"{field}_{mode_key}" in info:
        return info[f"{field}_{mode_key}"]
    if mode == "all" and f"{field}_MPI" in info:
        return info[f"{field}_MPI"]
    return info.get(field, default)


def run_command_value(info: Dict[str, Any], run: Dict[str, Any], mode: str) -> Any:
    command = metadata_value(info, "RUN_COMMAND", mode)
    if command is not None:
        return command
    default_commands = run.get("default_commands", {})
    if isinstance(default_commands, dict) and mode in default_commands:
        return default_commands[mode]
    return run.get("default_command", "{binary}")


def print_command(label: str, command: Sequence[str], verbose: bool) -> None:
    if verbose:
        print(f"  [{label}] {command_text(command)}")
        sys.stdout.flush()


def print_status(test_id: str, status: str, end: str = "\n") -> None:
    sys.stdout.write(f"\r\033[K  {test_id}: {status}{end}")
    sys.stdout.flush()


def run_process(command: Sequence[str], cwd: Path, stdout_path: Path, stderr_path: Path,
                timeout: Optional[float], env: Dict[str, str], verbose: bool) -> int:
    stdout_stream = stdout_path.open("w", encoding="utf-8")
    stderr_stream = stderr_path.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            list(command), cwd=str(cwd), env=env,
            stdout=stdout_stream, stderr=stderr_stream
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return 124
    finally:
        stdout_stream.close()
        stderr_stream.close()


def configure_and_build(config: Dict[str, Any], args: argparse.Namespace,
                        project_root: Path, tests: List[Dict[str, Any]],
                        build: Dict[str, Any]) -> bool:
    mode = str(build.get("mode", "grouped"))
    build_directory = resolve_build_directory(
        project_root, str(build.get("build_dir", "build_regression"))
    )
    build_directory.mkdir(parents=True, exist_ok=True)
    base_placeholders = {"project_root": project_root, "build_dir": build_directory, "nproc": args.nproc}
    configure = command_with_placeholders(build.get("configure_command", []), base_placeholders)
    configure.extend(cmake_arguments(config, args, build))
    if not configure:
        raise ThunderError("build.configure_command must be configured")
    if args.dry_run:
        print_command("configure", configure, True)
    else:
        print_command("configure", configure, args.verbose)
        result = subprocess.run(configure, cwd=str(project_root),
                                stdout=subprocess.DEVNULL if not args.verbose else None,
                                stderr=subprocess.DEVNULL if not args.verbose else None)
        if result.returncode != 0:
            return False

    if mode == "grouped":
        build_command = command_with_placeholders(
            build.get("build_command", []), base_placeholders
        )
        if not build_command:
            raise ThunderError("Grouped builds need build.build_command")
        targets = [str(test["info"].get("BUILD_TARGET", test["directory"].name)) for test in tests]
        if targets:
            build_command.extend(["--target", *targets])
        if args.dry_run:
            print_command("build", build_command, True)
            return True
        print_command("build", build_command, args.verbose)
        return subprocess.run(build_command, cwd=str(project_root),
                              stdout=subprocess.DEVNULL if not args.verbose else None,
                              stderr=subprocess.DEVNULL if not args.verbose else None).returncode == 0
    return True


def per_test_build(config: Dict[str, Any], args: argparse.Namespace, project_root: Path,
                   test: Dict[str, Any], build: Dict[str, Any]) -> Tuple[bool, Path]:
    build_directory = resolve_build_directory(
        project_root, str(build.get("build_dir", "build"))
    )
    binary_template = str(build.get("binary", "{project_root}/build/{test_id}"))
    binary = Path(replace_placeholders(binary_template, placeholders(
        project_root, build_directory, test, Path(binary_template), args
    ))).expanduser()
    build_command = command_with_placeholders(
        build.get("command", []),
        placeholders(project_root, build_directory, test, binary, args)
    )
    build_args = as_list(test["info"].get("BUILD_ARGS", ""))
    build_command.extend(build_args)
    if not build_command:
        raise ThunderError("Per-test builds need build.command")
    print_command("build", build_command, args.verbose)
    if args.dry_run:
        return True, binary
    result = subprocess.run(build_command, cwd=str(project_root),
                            stdout=subprocess.DEVNULL if not args.verbose else None,
                            stderr=subprocess.DEVNULL if not args.verbose else None)
    return result.returncode == 0, binary


def resolve_build_directory(project_root: Path, build_dir: str) -> Path:
    """Resolve a build directory relative to the owning project."""
    resolved_value = replace_placeholders(
        build_dir, {"project_root": str(project_root)}
    )
    path = Path(resolved_value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def isolated_build_directory(project_root: Path, build: Dict[str, Any],
                             test: Dict[str, Any], args: argparse.Namespace) -> Path:
    """Return a per-profile, per-test directory for an isolated grouped build."""
    build_directory = resolve_build_directory(
        project_root, str(build.get("build_dir", "build_regression"))
    )
    profile = getattr(args, "config", None) or getattr(args, "profile", None) or "default"
    isolated_profile = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(profile)).strip("._-")
    isolated_id = re.sub(r"[^A-Za-z0-9_.-]+", "__", str(test["id"])).strip("._-")
    return build_directory / "thunder_jobs" / (isolated_profile or "default") / \
        (isolated_id or "test")


def build_directory_for_test(project_root: Path, build: Dict[str, Any],
                             test: Dict[str, Any], args: argparse.Namespace,
                             isolated_job: bool) -> Path:
    if isolated_job and str(build.get("mode", "grouped")) == "grouped":
        return isolated_build_directory(project_root, build, test, args)
    return resolve_build_directory(
        project_root, str(build.get("build_dir", "build_regression"))
    )


def build_plan(config: Dict[str, Any], args: argparse.Namespace, project_root: Path,
               test: Dict[str, Any], build: Dict[str, Any],
               isolated_job: bool = False) -> Tuple[List[str], List[str], Path]:
    build_directory = build_directory_for_test(
        project_root, build, test, args, isolated_job
    )
    nproc = getattr(args, "compile_jobs", args.nproc) if isolated_job else args.nproc
    binary_template = str(test["info"].get(
        "BINARY", build.get("binary", "{build_dir}/examples/{build_target}")))
    mapping = placeholders(
        project_root, build_directory, test, Path(binary_template), args
    )
    mapping["nproc"] = nproc
    binary = Path(replace_placeholders(binary_template, mapping)).expanduser()
    if str(build.get("mode", "grouped")) == "grouped":
        configure_mapping = dict(mapping)
        configure_mapping["nproc"] = nproc
        configure_command = command_with_placeholders(
            build.get("configure_command", []),
            configure_mapping,
        )
        configure_command.extend(cmake_arguments(config, args, build))
        configure_command.extend(build_argument_cmake(test["info"], build))
        build_mapping = dict(mapping)
        build_mapping["nproc"] = nproc
        build_command = command_with_placeholders(
            build.get("build_command", []),
            build_mapping,
        )
        target_template = build.get("target")
        target = (
            replace_placeholders(str(target_template), build_mapping)
            if target_template is not None
            else str(test["info"].get("BUILD_TARGET", test["directory"].name))
        )
        build_command.extend([
            "--target",
            target,
        ])
        return configure_command, build_command, binary

    build_command = command_with_placeholders(build.get("command", []), mapping)
    build_command.extend(as_list(test["info"].get("BUILD_ARGS", "")))
    return [], build_command, binary


def run_build_plan(configure_command: List[str], build_command: List[str],
                   project_root: Path, artifact: Path, args: argparse.Namespace) -> bool:
    build_stdout = artifact / "build.stdout.log"
    build_stderr = artifact / "build.stderr.log"
    append_run_info(artifact, [f"Build start time: {real_datetime()}"])
    build_return_code = 0
    try:
        with build_stdout.open("w", encoding="utf-8") as stdout_stream:
            with build_stderr.open("w", encoding="utf-8") as stderr_stream:
                for step, command in [("configure", configure_command), ("build", build_command)]:
                    if not command:
                        continue
                    print_command(step, command, args.verbose)
                    result = subprocess.run(
                        command, cwd=str(project_root),
                        stdout=stdout_stream, stderr=stderr_stream,
                    )
                    if result.returncode != 0:
                        build_return_code = result.returncode
                        break
    except OSError as error:
        build_return_code = 1
        append_run_info(artifact, [f"Build error: {error}"])
    append_run_info(
        artifact,
        [
            f"Build end time: {real_datetime()}",
            f"Build exit code: {build_return_code}",
        ],
    )
    return build_return_code == 0


def latest_artifact(artifact_root: Path, test_id: str) -> Optional[Path]:
    candidates = sorted(
        (path / test_id for path in artifact_root.iterdir() if path.is_dir()
         and (path / test_id).is_dir()),
        reverse=True,
    )
    return candidates[0] if candidates else None


def write_campaign_plan(run_root: Path,
                        phase_tests: Sequence[Tuple[str, Dict[str, Any]]]) -> None:
    """Record the complete intended campaign before submitting any work."""
    run_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "created_at": real_datetime(),
        "tests": [
            {"id": str(test["id"]), "mode": str(mode)}
            for mode, test in phase_tests
        ],
    }
    destination = run_root / CAMPAIGN_PLAN_FILENAME
    temporary = run_root / f".{CAMPAIGN_PLAN_FILENAME}.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def load_campaign_results(campaign: Path) -> Dict[Tuple[str, str], bool]:
    """Return pass states keyed by (mode, test id); planned missing tests fail."""
    results: Dict[Tuple[str, str], bool] = {}
    plan = campaign / CAMPAIGN_PLAN_FILENAME
    if plan.is_file():
        try:
            payload = json.loads(plan.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ThunderError(f"Cannot read campaign plan {plan}: {error}") from error
        if (not isinstance(payload, dict)
                or payload.get("schema_version") != 1
                or not isinstance(payload.get("tests"), list)):
            raise ThunderError(f"Invalid campaign plan: {plan}")
        for entry in payload["tests"]:
            if not isinstance(entry, dict) or not entry.get("id") or not entry.get("mode"):
                raise ThunderError(f"Invalid test entry in campaign plan: {plan}")
            results[(str(entry["mode"]), str(entry["id"]))] = False

    artifact_results: Dict[Tuple[str, str], bool] = {}
    for info_path in sorted(campaign.rglob(RUN_INFO_FILENAME)):
        relative = info_path.relative_to(campaign)
        if len(relative.parts) not in (2, 3):
            continue
        artifact = info_path.parent
        test_id = info_field(artifact, "Test name") or artifact.name
        mode = info_field(artifact, "Mode")
        if not mode and len(relative.parts) == 3 and relative.parts[0] in ("serial", "mpi"):
            mode = relative.parts[0]
        check_result = info_field(artifact, "Check result")
        passed = check_result == "PASS"
        if not check_result:
            passed = info_field(artifact, "Result") == "PASS"
        key = (mode, test_id)
        artifact_results[key] = artifact_results.get(key, True) and passed
    results.update(artifact_results)
    return results


def latest_campaign(artifact_root: Path) -> Optional[Path]:
    """Find the newest campaign containing a plan or test artifacts."""
    if not artifact_root.is_dir():
        return None
    for candidate in sorted(
        (path for path in artifact_root.iterdir() if path.is_dir()), reverse=True
    ):
        if (candidate / CAMPAIGN_PLAN_FILENAME).is_file():
            return candidate
        if any(candidate.rglob(RUN_INFO_FILENAME)):
            return candidate
    return None


def resolve_rerun_campaign(artifact_root: Path, project_root: Path,
                           requested: str) -> Path:
    """Resolve 'latest', a campaign name, or a campaign path."""
    if requested == "latest":
        campaign = latest_campaign(artifact_root)
        if campaign is None:
            raise ThunderError(f"No previous campaign found under {artifact_root}")
    else:
        supplied = Path(requested).expanduser()
        if supplied.is_absolute():
            campaign = supplied
        else:
            named_campaign = artifact_root / supplied
            campaign = named_campaign if named_campaign.is_dir() else project_root / supplied
        campaign = campaign.resolve()
        if not campaign.is_dir():
            raise ThunderError(f"Rerun campaign does not exist: {campaign}")
    if not load_campaign_results(campaign):
        raise ThunderError(f"Campaign contains no recorded tests: {campaign}")
    return campaign


def filter_rerun_failed_tests(
    all_tests: List[Dict[str, Any]],
    selected: List[Dict[str, Any]],
    mode: str,
    campaign_results: Dict[Tuple[str, str], bool],
) -> Tuple[List[Dict[str, Any]], Set[str], Set[str], Set[str]]:
    """Keep recorded non-passing tests, then restore their required dependencies."""
    observed: Set[str] = set()
    passed: Set[str] = set()
    failed: Set[str] = set()
    failed_tests: List[Dict[str, Any]] = []
    for test in selected:
        test_id = str(test["id"])
        identifiers = [test_id]
        legacy_id = test["info"].get("LEGACY_TEST_ID")
        if legacy_id:
            identifiers.append(str(legacy_id))
        result: Optional[bool] = None
        for identifier in identifiers:
            if (mode, identifier) in campaign_results:
                result = campaign_results[(mode, identifier)]
                break
            if ("", identifier) in campaign_results:
                result = campaign_results[("", identifier)]
                break
        if result is None:
            continue
        observed.add(test_id)
        if result:
            passed.add(test_id)
        else:
            failed.add(test_id)
            failed_tests.append(test)
    rerun = expand_test_dependencies(all_tests, failed_tests, mode)
    return rerun, observed, passed, failed


def new_run_root(artifact_root: Path) -> Path:
    """Choose a timestamped campaign directory without overwriting a prior run."""
    base = artifact_root / time.strftime("%Y%m%d_%H%M%S")
    candidate = base
    suffix = 1
    while candidate.exists():
        candidate = artifact_root / f"{base.name}_{suffix}"
        suffix += 1
    return candidate


def test_input_directory(project_root: Path, test: Dict[str, Any]) -> Path:
    configured = test["info"].get("RUN_DIR_REL")
    if configured:
        return (project_root / str(configured)).resolve()
    return Path(test["directory"]).resolve()


def test_run_directory(project_root: Path, test: Dict[str, Any], artifact: Path) -> Path:
    # Dual-mode runs may execute concurrently from the same source tree.
    # Inputs remain in test_input_directory; generated files belong here.
    if as_bool(test["info"].get("DUAL_MODE", False)):
        return artifact.resolve()
    return test_input_directory(project_root, test)




def run_check(config: Dict[str, Any], test: Dict[str, Any], artifact: Path,
              project_root: Path, args: argparse.Namespace) -> Tuple[bool, str]:
    check = test["info"].get("CHECK_FUNCTION")
    checks = config.get("checks", {})
    check_library = test["info"].get("CHECK_LIBRARY")
    if not check_library:
        libraries = checks.get("libraries", {})
        check_library = libraries.get(test.get("provider"))
    if not check_library:
        check_library = checks.get("library")
    if not check:
        return True, "no check configured"
    if not check_library:
        return False, "CHECK_FUNCTION configured but checks.library is missing"
    if not getattr(args, "recheck", False):
        collect_generated_outputs(project_root, test, artifact)
    library = (project_root / str(check_library)).resolve()
    # Tests execute from their source directory so relative inputs remain
    # available, but all generated outputs and checks belong to the artifact.
    run_directory = artifact
    run_stdout = artifact / "run.stdout.log"
    run_start_epoch = info_epoch(artifact, "Run start time")
    if run_start_epoch == 0:
        run_start_epoch = int(run_stdout.stat().st_mtime) if run_stdout.exists() else 0
    command = (
        f"source {shlex.quote(str(library))}; "
        f"if {check} {shlex.quote(str(run_directory))} {run_start_epoch} "
        f"{shlex.quote(str(run_stdout))} "
        f"{shlex.quote(str(artifact / 'run.stderr.log'))}; then rc=0; "
        f"else rc=$?; fi; "
        f"printf '__THUNDER_CHECK_MSG__%s\\n' \"${{REGRESSION_CHECK_MSG:-}}\"; exit $rc"
    )
    check_stdout = artifact / "check.stdout.log"
    check_stderr = artifact / "check.stderr.log"
    with check_stdout.open("w", encoding="utf-8") as stdout_stream:
        with check_stderr.open("w", encoding="utf-8") as stderr_stream:
            result = subprocess.run(
                ["bash", "-lc", command], cwd=str(project_root),
                stdout=stdout_stream, stderr=stderr_stream,
            )
    message = ""
    for line in check_stdout.read_text(encoding="utf-8").splitlines():
        if line.startswith("__THUNDER_CHECK_MSG__"):
            message = line[len("__THUNDER_CHECK_MSG__"):]
    return result.returncode == 0, message or f"check exit code {result.returncode}"


def sbatch_submit(command: List[str], cwd: Path, env: Dict[str, str]) -> Tuple[int, str]:
    """Submit an sbatch command and return (returncode, job_id)."""
    result = subprocess.run(command, cwd=str(cwd), env=env,
                            capture_output=True, text=True)
    if result.returncode != 0:
        return result.returncode, ""
    job_id = ""
    for word in result.stdout.strip().split():
        if word.isdigit():
            job_id = word
            break
    if job_id:
        register_job_id(job_id)
    return (0, job_id) if job_id else (1, "")


def parse_slurm_memory_mb(value: str) -> int:
    """Convert SLURM memory text to MiB."""
    text = value.strip().rstrip("+")
    if not text:
        return 0
    suffix = text[-1].upper()
    multiplier = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}.get(suffix)
    if multiplier is not None:
        text = text[:-1]
    else:
        multiplier = 1
    try:
        return int(float(text) * multiplier)
    except ValueError:
        return 0


def _scontrol_field(record: str, field: str) -> str:
    """Return one whitespace-delimited field from an scontrol record."""
    match = re.search(rf"(?:^|\s){re.escape(field)}=(\S+)", record)
    return match.group(1) if match else ""


def _scontrol_show(object_type: str, name: Optional[str] = None) -> List[str]:
    """Return one-line scontrol records for a SLURM object."""
    command = ["scontrol", "show", object_type]
    if name:
        command.append(name)
    command.append("--oneliner")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        target = f" {name}" if name else ""
        raise ThunderError(
            f"Unable to query SLURM {object_type}{target} with scontrol: "
            f"{result.stderr.strip()}"
        )
    return [line for line in result.stdout.splitlines() if line.strip()]


def _partition_node_expressions(partition: Optional[str]) -> List[str]:
    """Return the configured node expressions for selected SLURM partitions."""
    if partition:
        partition_records = []
        for partition_name in partition.split(","):
            partition_name = partition_name.strip()
            if partition_name:
                partition_records.extend(_scontrol_show("partition", partition_name))
    else:
        partition_records = [
            record
            for record in _scontrol_show("partition")
            if _scontrol_field(record, "Default").upper() == "YES"
        ]

    node_expressions = [
        _scontrol_field(record, "Nodes")
        for record in partition_records
        if _scontrol_field(record, "Nodes") not in {"", "(null)"}
    ]
    if not node_expressions:
        selected = partition or "the default partition"
        raise ThunderError(f"scontrol returned no nodes for {selected}")
    return node_expressions


class SlurmNode(NamedTuple):
    memory_mb: int
    cores: int  # physical cores; 0 when scontrol does not report them
    sockets: int  # 0 when scontrol does not report them

    def cores_per_task(self, tasks_per_node: int) -> int:
        """The cores each of tasks_per_node ranks can have: an equal share of the node, and when ranks must share
        sockets, no more than a socket's share, so that their threads do not outnumber the socket's cores."""
        share = self.cores // tasks_per_node
        if self.sockets > 0 and tasks_per_node > self.sockets:
            tasks_per_socket = -(-tasks_per_node // self.sockets)
            share = min(share, (self.cores // self.sockets) // tasks_per_socket)
        return share


class NodeFit(NamedTuple):
    tasks_per_node: int
    minimum_memory_mb: int
    maximum_memory_mb: int
    cores_per_task: int  # the cores each of tasks_per_node ranks can have on every eligible node


def _slurm_nodes(
    partition: Optional[str], excluded_nodes: Optional[str]
) -> List[SlurmNode]:
    """Return the configured memory and cores of the selected SLURM nodes."""
    node_records: List[str] = []
    for node_expression in _partition_node_expressions(partition):
        node_records.extend(_scontrol_show("node", node_expression))

    excluded_names = set()
    if excluded_nodes:
        excluded_names = {
            _scontrol_field(record, "NodeName")
            for record in _scontrol_show("node", excluded_nodes)
        }

    nodes: Dict[str, SlurmNode] = {}
    for record in node_records:
        node_name = _scontrol_field(record, "NodeName")
        memory_mb = parse_slurm_memory_mb(_scontrol_field(record, "RealMemory"))
        cpus = int(_scontrol_field(record, "CPUTot") or 0)
        threads_per_core = int(_scontrol_field(record, "ThreadsPerCore") or 1)
        if node_name and node_name not in excluded_names and memory_mb > 0:
            sockets = int(_scontrol_field(record, "Sockets") or 0)
            nodes[node_name] = SlurmNode(memory_mb, cpus // max(1, threads_per_core), sockets)
    return list(nodes.values())


def compute_tasks_per_node(
    memory_per_cpu: str,
    partition: Optional[str],
    excluded_nodes: Optional[str] = None,
) -> NodeFit:
    """Return safe tasks per eligible node, the configured memory range in MiB, and the cores per task."""
    required_mb = parse_slurm_memory_mb(memory_per_cpu)
    if required_mb <= 0:
        raise ThunderError(f"Invalid memory per CPU value: {memory_per_cpu}")
    nodes = _slurm_nodes(partition, excluded_nodes)
    if not nodes:
        raise ThunderError("scontrol returned no usable node memory for the selected partition")
    memories = [node.memory_mb for node in nodes]
    eligible = [node for node in nodes if node.memory_mb >= required_mb]
    if not eligible:
        return NodeFit(0, min(memories), max(memories), 0)
    tasks_per_node = min(node.memory_mb // required_mb for node in eligible)
    cores_per_task = max(1, min(node.cores_per_task(tasks_per_node) for node in eligible))
    return NodeFit(tasks_per_node, min(memories), max(memories), cores_per_task)


def format_node_memory_range(minimum_mb: int, maximum_mb: int) -> str:
    """Format one node-memory value or a heterogeneous range."""
    if minimum_mb == maximum_mb:
        return f"{minimum_mb} MiB"
    return f"{minimum_mb}-{maximum_mb} MiB"


def wait_for_job(job_id: str, test_id: str, status_label: str,
                 log_path: str = "") -> int:
    """Poll a SLURM job until it finishes. Returns a process-like exit code."""
    shown_running = False
    terminal_state = ""
    while True:
        time.sleep(3)
        state_result = subprocess.run(
            ["squeue", "-j", job_id, "-h", "-o", "%T"],
            capture_output=True, text=True
        )
        state = state_result.stdout.strip()
        if not state or state in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                                  "NODE_FAIL", "PREEMPTED", "OUT_OF_MEMORY"):
            terminal_state = state
            if not state:
                terminal_state = completed_slurm_state(job_id)
                if terminal_state in ACTIVE_SLURM_STATES:
                    continue
            break
        if state == "RUNNING" and not shown_running:
            suffix = f"  \033[2m→ {log_path}\033[0m" if log_path else ""
            print_status(test_id, f"{status_label}...{suffix}")
            shown_running = True
    accounted_state = completed_slurm_state(job_id) or terminal_state
    exit_code = completed_slurm_exit_code(job_id)
    unregister_job_id(job_id)
    if accounted_state == "TIMEOUT":
        return 124
    if accounted_state != "COMPLETED":
        return exit_code if exit_code != 0 else 1
    return exit_code


def run_test(config: Dict[str, Any], args: argparse.Namespace, project_root: Path,
             test: Dict[str, Any], artifact: Path,
             build: Dict[str, Any]) -> bool:
    info = test["info"]
    skip_build = as_bool(info.get("SKIP_BUILD", False))
    run = provider_config(config, test, "run", config.get("run", {}))
    run_mode = str(metadata_value(info, "RUN_MODE", args.mode, run.get("mode", "direct")))
    if as_bool(run.get("force_slurm", False)):
        run_mode = "slurm"
    if args.local:
        run_mode = "direct"
    initialize_run_info(
        artifact, test, project_root, args, str(args.mode), run_mode
    )
    if skip_build:
        configure_command, build_command = [], []
        binary = Path("")
    else:
        configure_command, build_command, binary = build_plan(
            config, args, project_root, test, build, run_mode == "slurm"
        )
    if args.dry_run:
        for build_step in [configure_command, build_command]:
            if build_step:
                print_command("build", build_step, True)
    if run_mode != "slurm" and not args.dry_run and not skip_build:
        print_status(str(test["id"]), "Building...")
        if not run_build_plan(
            configure_command, build_command, project_root, artifact, args
        ):
            complete_run_info(artifact, "failed", "build error")
            return False
        if not binary.exists():
            append_run_info(artifact, [f"Error: Binary not found: {binary}"])
            complete_run_info(artifact, "failed", "binary not found")
            return False

    run_command = run_command_value(info, run, args.mode)
    build_directory = build_directory_for_test(
        project_root, build, test, args,
        not skip_build and run_mode == "slurm",
    )
    mapping = placeholders(project_root, build_directory, test, binary, args)
    command = shell_command(run_command, mapping)
    run_arguments = metadata_value(info, "RUN_ARGS", args.mode)
    if run_arguments:
        command += " " + " ".join(shlex.quote(item) for item in as_list(run_arguments))
    append_run_info(
        artifact,
        [
            f"Binary: {binary if not skip_build else 'none (build skipped)'}",
            f"Configure command: {command_text(configure_command) if configure_command else 'none'}",
            f"Build command: {command_text(build_command) if build_command else 'none'}",
            f"Run command: {command}",
        ],
    )
    environment = os.environ.copy()
    binary_environment = run.get("binary_environment", "THUNDER_BIN")
    if isinstance(binary_environment, dict):
        binary_variable = str(binary_environment.get(test.get("provider"), "THUNDER_BIN"))
    else:
        binary_variable = str(binary_environment)
    if not skip_build:
        environment[binary_variable] = str(binary)
        environment["THUNDER_BIN"] = str(binary)
        environment["RICH_BIN"] = str(binary)
        environment["STORM_BIN"] = str(binary)
    environment["THUNDER_TEST_ID"] = str(test["id"])
    environment["THUNDER_TEST_DIR"] = str(test["directory"])
    environment["THUNDER_ARTIFACT_DIR"] = str(artifact)
    environment["THUNDER_RUN_ROOT"] = str(artifact.parent)
    task_count = metadata_value(
        info, "SLURM_NTASKS", args.mode,
        metadata_value(info, "MPI_NP", args.mode, run.get("tasks")),
    )
    if task_count:
        environment["SLURM_NTASKS"] = str(task_count)
        environment["MPI_NP"] = str(task_count)
    for key, value in config.get("environment", {}).items():
        environment[str(key)] = replace_placeholders(str(value), mapping)

    stdout_path = artifact / "run.stdout.log"
    stderr_path = artifact / "run.stderr.log"
    timeout_value = test_timeout_seconds(info, str(test["id"]), args.mode)
    run_directory = test_run_directory(project_root, test, artifact)
    if not run_directory.is_dir():
        append_run_info(artifact, [f"Error: Run directory not found: {run_directory}"])
        complete_run_info(artifact, "failed", "run directory not found")
        return False
    test["run_directory"] = run_directory
    if args.dry_run and run_mode != "slurm":
        print(f"  {test['id']}: run {command}")
        return True

    if run_mode == "slurm":
        sanitized_id = str(test["id"]).replace("/", "_")
        partition_args: List[str] = []
        if args.partition:
            partition_args.append(f"--partition={args.partition}")
        else:
            partition = metadata_value(info, "SLURM_PARTITION", args.mode)
            if partition:
                partition_args.append(f"--partition={partition}")
        partition_args.extend(slurm_node_args(args))

        build_stdout = artifact / "build.stdout.log"
        build_stderr = artifact / "build.stderr.log"
        build_steps = [
            f"if ! {command_text(build_step)} >>{shlex.quote(str(build_stdout))} "
            f"2>>{shlex.quote(str(build_stderr))}; then exit 1; fi"
            for build_step in [configure_command, build_command]
            if build_step
        ]
        run_info = run_info_path(artifact)
        export_lines = [f"export THUNDER_RUN_INFO={shlex.quote(str(run_info))}"]
        if not skip_build:
            export_lines.extend([
                f"export {binary_variable}={shlex.quote(str(binary))}",
                f"export THUNDER_BIN={shlex.quote(str(binary))}",
                f"export RICH_BIN={shlex.quote(str(binary))}",
                f"export STORM_BIN={shlex.quote(str(binary))}",
            ])
        for key, value in environment.items():
            if key in config.get("environment", {}) or key in {
                "SLURM_NTASKS", "MPI_NP", "THUNDER_ARTIFACT_DIR", "THUNDER_RUN_ROOT"
            }:
                export_lines.append(f"export {key}={shlex.quote(str(value))}")

        build_trap = (
            "trap 'rc=$?; "
            "printf \"Build end time: %s\\nBuild exit code: %s\\n\" "
            "\"$(date --iso-8601=seconds)\" \"$rc\" >>\"$THUNDER_RUN_INFO\"; "
            "exit \"$rc\"' EXIT"
        )
        build_wrapped = "; ".join([
            "set -euo pipefail",
            *export_lines,
            build_trap,
            "printf 'Build start time: %s\\nBuild nodes: %s\\nBuild partition: %s\\nBuild time limit: %s\\n' "
            "\"$(date --iso-8601=seconds)\" \"${SLURM_JOB_NODELIST:-unknown}\" "
            "\"${SLURM_JOB_PARTITION:-unknown}\" \"${SLURM_JOB_TIME_LIMIT:-unknown}\" "
            ">>\"$THUNDER_RUN_INFO\"",
            shell_module_capture(run_info, "Modules (build job; output of ml)"),
            f"cd {shlex.quote(str(project_root))}",
            *build_steps,
        ])
        compile_jobs = args.compile_jobs
        build_job_cmd = [
            "sbatch",
            f"--job-name=thunder_build_{sanitized_id}",
            f"--chdir={project_root}",
            f"--output={build_stdout}",
            f"--error={build_stderr}",
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={compile_jobs}",
            "--time=00:20:00",
            *slurm_project_args(args),
            *partition_args,
            "--wrap", build_wrapped,
        ]

        # --- Run job: minimal resources, depends on build ---
        extra_slurm_args = [
            replace_placeholders(
                item,
                {
                    "MPI_NP": metadata_value(info, "MPI_NP", args.mode,
                                             metadata_value(info, "SLURM_NTASKS", args.mode, "")),
                    "SLURM_NTASKS": metadata_value(
                        info, "SLURM_NTASKS", args.mode,
                        metadata_value(info, "MPI_NP", args.mode, ""),
                    ),
                },
            )
            for item in as_list(metadata_value(info, "SBATCH_ARGS", args.mode, ""))
        ]
        has_ntasks_argument = any(
            item in {"-n", "--ntasks"} or item.startswith("--ntasks=")
            for item in extra_slurm_args
        )
        task_count = metadata_value(
            info, "SLURM_NTASKS", args.mode,
            metadata_value(info, "MPI_NP", args.mode, run.get("tasks")),
        )
        run_job_cmd = [
            "sbatch",
            f"--job-name=thunder_run_{sanitized_id}",
            f"--chdir={run_directory}",
            f"--output={stdout_path}",
            f"--error={stderr_path}",
            f"--time={format_slurm_time(timeout_value)}",
            *slurm_project_args(args),
            *partition_args,
        ]
        if task_count and not has_ntasks_argument:
            run_job_cmd.append(f"--ntasks={task_count}")
        elif not has_ntasks_argument:
            run_job_cmd.append("--ntasks=1")
        node_count = metadata_value(info, "SLURM_NODES", args.mode)
        if node_count:
            run_job_cmd.append(f"--nodes={node_count}")
        memory_per_cpu = metadata_value(info, "SLURM_MEM_PER_CPU", args.mode)
        if memory_per_cpu:
            run_job_cmd.append(f"--mem-per-cpu={memory_per_cpu}")
        if exclusive_requested(info, args.mode, extra_slurm_args) and "--exclusive" not in run_job_cmd:
            run_job_cmd.append("--exclusive")
        run_job_cmd.extend(extra_slurm_args)

        binary_check = [] if skip_build else [f"test -x {shlex.quote(str(binary))}"]
        output_marker = artifact / ".thunder_run_start"
        run_steps = [
            "set -euo pipefail",
            *export_lines,
            "trap 'rc=$?; "
            "printf \"Run end time: %s\\nRun exit code: %s\\n\" "
            "\"$(date --iso-8601=seconds)\" \"$rc\" >>\"$THUNDER_RUN_INFO\"; "
            "exit \"$rc\"' EXIT",
            "printf 'Run start time: %s\\nRun nodes: %s\\nRun partition: %s\\nRun time limit: %s\\n' "
            "\"$(date --iso-8601=seconds)\" \"${SLURM_JOB_NODELIST:-unknown}\" "
            "\"${SLURM_JOB_PARTITION:-unknown}\" \"${SLURM_JOB_TIME_LIMIT:-unknown}\" "
            ">>\"$THUNDER_RUN_INFO\"",
            shell_module_capture(run_info, "Modules (run job; output of ml)"),
            f"cd {shlex.quote(str(project_root))}",
            *binary_check,
            f"touch {shlex.quote(str(output_marker))}",
            f"cd {shlex.quote(str(run_directory))}",
            "set +e",
            f"{command} >{shlex.quote(str(stdout_path))} 2>{shlex.quote(str(stderr_path))}",
            "rc=$?",
            shell_collect_outputs(run_directory, artifact, output_marker),
            "set -e",
            "exit \"$rc\"",
        ]
        run_wrapped = "; ".join(run_steps)
        run_job_cmd.extend(["--wrap", run_wrapped])

        if not skip_build:
            print_command("build-job", build_job_cmd, args.verbose)
        print_command("run-job", run_job_cmd, args.verbose)
        if args.dry_run:
            if skip_build:
                print(f"  {test['id']}: sbatch run (build skipped)")
            else:
                print(f"  {test['id']}: sbatch build → sbatch run (dependency)")
            return True

        build_job_id = ""
        if not skip_build:
            print_status(str(test["id"]), "Waiting (build)...")
            rc, build_job_id = sbatch_submit(build_job_cmd, project_root, environment)
            if rc != 0 or not build_job_id:
                append_run_info(artifact, ["Error: Build job submission failed"])
                complete_run_info(artifact, "failed", "build submission failed")
                return False
            append_run_info(artifact, [f"Build SLURM job: {build_job_id}"])
            build_rc = wait_for_job(build_job_id, str(test["id"]), "Building",
                                    str(build_stderr))
            if build_rc != 0:
                complete_run_info(artifact, "failed", "build error", build_rc)
                return False
            run_job_cmd.insert(1, f"--dependency=afterok:{build_job_id}")
        print_status(str(test["id"]), "Waiting (run)...")
        rc, run_job_id = sbatch_submit(run_job_cmd, project_root, environment)
        if rc != 0 or not run_job_id:
            append_run_info(artifact, ["Error: Run job submission failed"])
            complete_run_info(artifact, "failed", "run submission failed")
            return False
        append_run_info(artifact, [f"Run SLURM job: {run_job_id}"])

        # Wait for run
        return_code = wait_for_job(run_job_id, str(test["id"]), "Running",
                                   str(stdout_path))
    else:
        append_run_info(
            artifact,
            [
                f"Run start time: {real_datetime()}",
                f"Run nodes: {os.uname().nodename}",
                "Run partition: local",
                f"Run time limit: {format_slurm_time(timeout_value)}",
                f"Modules (run; output of ml):\n{capture_module_output()}",
            ],
        )
        print_status(str(test["id"]), "Running...")
        print_command("run", ["bash", "-lc", command], args.verbose)
        output_marker = artifact / ".thunder_run_start"
        output_marker.touch()
        return_code = run_process(
            ["bash", "-lc", command], run_directory, stdout_path, stderr_path,
            timeout_value, environment, args.verbose
        )
        subprocess.run(
            ["bash", "-lc", shell_collect_outputs(run_directory, artifact, output_marker)],
            check=False,
        )
    if return_code != 0:
        complete_run_info(artifact, "failed", "runtime error", return_code)
        return False
    passed, message = run_check(config, test, artifact, project_root, args)
    append_run_info(
        artifact,
        [f"Check result: {'PASS' if passed else 'FAIL'}", f"Check message: {message}"],
    )
    complete_run_info(artifact, "finished", "PASS" if passed else "check failed", 0)
    return passed


def list_tests(tests: Iterable[Dict[str, Any]]) -> None:
    for test in tests:
        info = test["info"]
        tags = info.get("TAGS", "")
        category = info.get("CATEGORY", "")
        print(
            f"{test['id']}\t{tags}\t{test['directory']}\t{test['metadata']}\t{category}"
        )


def failure_reason(artifact: Path) -> Tuple[str, str]:
    """Return (reason, log_path) explaining why a test failed."""
    error = info_field(artifact, "Error")
    if "Binary not found" in error:
        return "build error (binary not found)", str(artifact / "build.stderr.log")
    if "Build job submission" in error or "Build array submission" in error:
        return "build submission error", str(artifact / RUN_INFO_FILENAME)
    if "Run job submission" in error:
        return "run submission error", str(artifact / RUN_INFO_FILENAME)
    if "Run directory not found" in error:
        return "run directory error", str(artifact / RUN_INFO_FILENAME)
    build_exit = info_field(artifact, "Build exit code")
    if build_exit and build_exit != "0":
        stderr_log = artifact / "build.stderr.log"
        return "build error", str(stderr_log)
    run_exit = info_field(artifact, "Run exit code")
    if run_exit and run_exit != "0":
        stderr_log = artifact / "run.stderr.log"
        stdout_log = artifact / "run.stdout.log"
        return "runtime error", str(stderr_log if stderr_log.exists() else stdout_log)
    check_result = info_field(artifact, "Check result")
    if check_result and check_result != "PASS":
        check_log = artifact / "check.stdout.log"
        return "check failed", str(check_log)
    return "unknown", str(artifact)


def format_result(test_id: str, passed: bool, artifact: Optional[Path] = None,
                  dry_run: bool = False) -> str:
    if dry_run:
        return f"  {test_id}: DRY-RUN"
    if passed:
        lines = f"  \033[32m✓\033[0m {test_id}: PASS"
        if artifact:
            stdout_log = artifact / "run.stdout.log"
            stderr_log = artifact / "run.stderr.log"
            if stdout_log.exists():
                lines += f"\n    \033[2mstdout: {stdout_log}\033[0m"
            if stderr_log.exists():
                lines += f"\n    \033[2mstderr: {stderr_log}\033[0m"
        return lines
    reason, log_path = failure_reason(artifact) if artifact else ("unknown", "")
    return f"  \033[31m✗\033[0m {test_id}: FAIL ({reason})\n    \033[2m→ {log_path}\033[0m"


def execute_selected_tests(config: Dict[str, Any], args: argparse.Namespace,
                           project_root: Path, selected: List[Dict[str, Any]],
                           run_root: Path) -> List[Tuple[str, bool]]:
    """Sequential execution (used with --no-concurrent)."""
    run_root.mkdir(parents=True, exist_ok=True)
    results: List[Tuple[str, bool]] = []
    passed_by_id: Dict[str, bool] = {}
    selected = ordered_tests_by_dependencies(selected)
    total = len(selected)
    for index, test in enumerate(selected, start=1):
        artifact = run_root / str(test["id"])
        artifact.mkdir(parents=True, exist_ok=True)
        test_config = test["config"]
        test_root = test["project_root"]
        failed_dependencies = [
            dependency_id for dependency_id in test_dependencies(test)
            if not passed_by_id.get(dependency_id, False)
        ]
        if failed_dependencies:
            initialize_run_info(artifact, test, test_root, args, str(args.mode), "blocked")
            append_run_info(artifact, [
                "Blocked by failed dependencies: " + ", ".join(failed_dependencies)
            ])
            complete_run_info(artifact, "blocked", "dependency failed")
            passed = False
            results.append((str(test["id"]), passed))
            passed_by_id[str(test["id"])] = passed
            print(f"\r\033[K  \033[31m✗\033[0m {test['id']}: BLOCKED (dependency failed)")
            continue
        build = provider_config(test_config, test, "build", test_config.get("build", {}))
        if not args.dry_run:
            print_status(str(test["id"]), f"[{index}/{total}] Submitting...")
        passed = run_test(
            test_config, args, test_root, test, artifact, build
        )
        results.append((str(test["id"]), passed))
        passed_by_id[str(test["id"])] = passed
        print(f"\r\033[K{format_result(str(test['id']), passed, artifact, args.dry_run)}")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Concurrent execution with live dashboard
# ═══════════════════════════════════════════════════════════════════════════════

STATUS_PENDING = "pending"
STATUS_QUEUED = "queued"
STATUS_BUILDING = "building"
STATUS_WAIT_RUN = "wait_run"
STATUS_RUNNING = "running"
STATUS_CHECKING = "checking"
STATUS_PASS = "pass"
STATUS_FAIL = "fail"
STATUS_SUBMIT_ERR = "submit_error"
STATUS_TIMEOUT = "timeout"
STATUS_BLOCKED = "blocked"

TERMINAL_STATES = {STATUS_PASS, STATUS_FAIL, STATUS_SUBMIT_ERR, STATUS_TIMEOUT, STATUS_BLOCKED}


def set_job_status(job: Dict[str, Any], status: str) -> None:
    """Set job status and reset the dashboard timer for the new status."""
    if job.get("status") == status:
        return
    job["status"] = status
    job["status_start_time"] = time.time()
    if status == STATUS_RUNNING and "run_start_time" not in job:
        job["run_start_time"] = job["status_start_time"]
    if status in TERMINAL_STATES and "end_time" not in job:
        job["end_time"] = job["status_start_time"]
        unregister_job_id(job.get("build_job_id", ""))
        unregister_job_id(job.get("run_job_id", ""))


def prepare_slurm_commands(config: Dict[str, Any], args: argparse.Namespace,
                           project_root: Path, test: Dict[str, Any],
                           artifact: Path, build: Dict[str, Any]
                           ) -> Optional[Tuple[List[str], List[str], Path, Path, Path]]:
    """Prepare build and run sbatch commands for a test. Returns None on error."""
    info = test["info"]
    skip_build = as_bool(info.get("SKIP_BUILD", False))
    run = provider_config(config, test, "run", config.get("run", {}))
    if skip_build:
        configure_command, build_command = [], []
        binary = Path("")
    else:
        configure_command, build_command, binary = build_plan(
            config, args, project_root, test, build, True
        )
    run_command = run_command_value(info, run, args.mode)
    build_directory = build_directory_for_test(
        project_root, build, test, args, not skip_build
    )
    mapping = placeholders(project_root, build_directory, test, binary, args)
    command = shell_command(run_command, mapping)
    run_arguments = metadata_value(info, "RUN_ARGS", args.mode)
    if run_arguments:
        command += " " + " ".join(shlex.quote(item) for item in as_list(run_arguments))

    binary_environment = run.get("binary_environment", "THUNDER_BIN")
    if isinstance(binary_environment, dict):
        binary_variable = str(binary_environment.get(test.get("provider"), "THUNDER_BIN"))
    else:
        binary_variable = str(binary_environment)

    environment = os.environ.copy()
    if not skip_build:
        environment[binary_variable] = str(binary)
        environment["THUNDER_BIN"] = str(binary)
        environment["RICH_BIN"] = str(binary)
        environment["STORM_BIN"] = str(binary)
    environment["THUNDER_TEST_ID"] = str(test["id"])
    environment["THUNDER_TEST_DIR"] = str(test["directory"])
    environment["THUNDER_ARTIFACT_DIR"] = str(artifact)
    environment["THUNDER_RUN_ROOT"] = str(artifact.parent)
    task_count = metadata_value(
        info, "SLURM_NTASKS", args.mode,
        metadata_value(info, "MPI_NP", args.mode, run.get("tasks")),
    )
    if task_count:
        environment["SLURM_NTASKS"] = str(task_count)
        environment["MPI_NP"] = str(task_count)
    for key, value in config.get("environment", {}).items():
        environment[str(key)] = replace_placeholders(str(value), mapping)

    stdout_path = artifact / "run.stdout.log"
    stderr_path = artifact / "run.stderr.log"
    timeout_value = test_timeout_seconds(info, str(test["id"]), args.mode)
    run_directory = test_run_directory(project_root, test, artifact)
    if not run_directory.is_dir():
        append_run_info(artifact, [f"Error: Run directory not found: {run_directory}"])
        return None
    test["run_directory"] = run_directory

    sanitized_id = str(test["id"]).replace("/", "_")
    partition_args: List[str] = []
    selected_partition = (
        args.partition or metadata_value(info, "SLURM_PARTITION", args.mode)
    )
    if selected_partition:
        partition_args.append(f"--partition={selected_partition}")
    partition_args.extend(slurm_node_args(args))

    build_stdout = artifact / "build.stdout.log"
    build_stderr = artifact / "build.stderr.log"
    build_steps = [
        f"if ! {command_text(build_step)} >>{shlex.quote(str(build_stdout))} "
        f"2>>{shlex.quote(str(build_stderr))}; then exit 1; fi"
        for build_step in [configure_command, build_command]
        if build_step
    ]
    run_info = run_info_path(artifact)
    export_lines = [f"export THUNDER_RUN_INFO={shlex.quote(str(run_info))}"]
    if not skip_build:
        export_lines.extend([
            f"export {binary_variable}={shlex.quote(str(binary))}",
            f"export THUNDER_BIN={shlex.quote(str(binary))}",
            f"export RICH_BIN={shlex.quote(str(binary))}",
            f"export STORM_BIN={shlex.quote(str(binary))}",
        ])
    for key, value in environment.items():
        if key in config.get("environment", {}) or key in {
            "SLURM_NTASKS", "MPI_NP", "THUNDER_ARTIFACT_DIR", "THUNDER_RUN_ROOT"
        }:
            export_lines.append(f"export {key}={shlex.quote(str(value))}")

    build_trap = (
        "trap 'rc=$?; "
        "printf \"Build end time: %s\\nBuild exit code: %s\\n\" "
        "\"$(date --iso-8601=seconds)\" \"$rc\" >>\"$THUNDER_RUN_INFO\"; "
        "exit \"$rc\"' EXIT"
    )
    build_wrapped = "; ".join([
        "set -euo pipefail",
        *export_lines,
        build_trap,
        "printf 'Build start time: %s\\nBuild nodes: %s\\nBuild partition: %s\\nBuild time limit: %s\\n' "
        "\"$(date --iso-8601=seconds)\" \"${SLURM_JOB_NODELIST:-unknown}\" "
        "\"${SLURM_JOB_PARTITION:-unknown}\" \"${SLURM_JOB_TIME_LIMIT:-unknown}\" "
        ">>\"$THUNDER_RUN_INFO\"",
        shell_module_capture(run_info, "Modules (build job; output of ml)"),
        f"cd {shlex.quote(str(project_root))}",
        *build_steps,
    ])
    compile_jobs = args.compile_jobs
    build_job_cmd = [] if skip_build else [
        "sbatch",
        f"--job-name=thunder_build_{sanitized_id}",
        f"--chdir={project_root}",
        f"--output={build_stdout}",
        f"--error={build_stderr}",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={compile_jobs}",
        "--time=00:20:00",
        *slurm_project_args(args),
        *partition_args,
        "--wrap", build_wrapped,
    ]

    extra_slurm_args = [
        replace_placeholders(
            item,
            {
                "MPI_NP": metadata_value(info, "MPI_NP", args.mode,
                                         metadata_value(info, "SLURM_NTASKS", args.mode, "")),
                "SLURM_NTASKS": metadata_value(
                    info, "SLURM_NTASKS", args.mode,
                    metadata_value(info, "MPI_NP", args.mode, ""),
                ),
            },
        )
        for item in as_list(metadata_value(info, "SBATCH_ARGS", args.mode, ""))
    ]
    has_ntasks_argument = any(
        item in {"-n", "--ntasks"} or item.startswith("--ntasks=")
        for item in extra_slurm_args
    )
    task_count = metadata_value(
        info, "SLURM_NTASKS", args.mode,
        metadata_value(info, "MPI_NP", args.mode, run.get("tasks")),
    )
    memory_per_cpu = metadata_value(
        info, "SLURM_MEM_PER_CPU", args.mode,
        metadata_value(info, "MEM_PER_CPU", args.mode),
    )
    node_count = metadata_value(info, "SLURM_NODES", args.mode)
    memory_tasks_per_node = 0
    threads_per_task = int(metadata_value(info, "THREADS_PER_RANK", args.mode, 1))
    explicit_threads = threads_per_task > 1
    if memory_per_cpu and task_count:
        fit = compute_tasks_per_node(
            str(memory_per_cpu),
            str(selected_partition) if selected_partition else None,
            getattr(args, "exclude", None),
        )
        memory_tasks_per_node = fit.tasks_per_node
        if getattr(args, "use_threads", False) and not explicit_threads:
            threads_per_task = fit.cores_per_task
        if memory_tasks_per_node <= 0:
            available_memory = format_node_memory_range(
                fit.minimum_memory_mb, fit.maximum_memory_mb
            )
            raise ThunderError(
                f"{test['id']}: {memory_per_cpu} per CPU exceeds available SLURM node memory "
                f"(partition {selected_partition or 'default'}; selected nodes report "
                f"{available_memory} per node)"
            )
    run_job_cmd = [
        "sbatch",
        f"--job-name=thunder_run_{sanitized_id}",
        f"--chdir={run_directory}",
        f"--output={stdout_path}",
        f"--error={stderr_path}",
        f"--time={format_slurm_time(timeout_value)}",
        *slurm_project_args(args),
        *partition_args,
    ]
    if task_count and not has_ntasks_argument:
        run_job_cmd.append(f"--ntasks={task_count}")
    elif not has_ntasks_argument:
        run_job_cmd.append("--ntasks=1")
    has_tasks_per_node_argument = any(
        item in {"-t", "--ntasks-per-node"} or item.startswith("--ntasks-per-node=")
        for item in extra_slurm_args
    )
    if memory_tasks_per_node and not has_tasks_per_node_argument:
        run_job_cmd.append(f"--ntasks-per-node={memory_tasks_per_node}")
        if task_count:
            required_nodes = (int(task_count) + memory_tasks_per_node - 1) // memory_tasks_per_node
            if node_count:
                node_count = max(int(node_count), required_nodes)
            else:
                node_count = required_nodes
        if exclusive_requested(info, args.mode, extra_slurm_args) and "--exclusive" not in run_job_cmd:
            run_job_cmd.append("--exclusive")
    if node_count:
        run_job_cmd.append(f"--nodes={node_count}")
    has_cpus_per_task_argument = any(
        item in {"-c", "--cpus-per-task"} or item.startswith("--cpus-per-task=")
        for item in extra_slurm_args
    )
    if threads_per_task > 1 and not has_cpus_per_task_argument:
        # The rank's cores share its memory: SLURM counts memory per CPU
        run_job_cmd.append(f"--cpus-per-task={threads_per_task}")
        if memory_per_cpu:
            run_job_cmd.append(f"--mem-per-cpu={parse_slurm_memory_mb(str(memory_per_cpu)) // threads_per_task}M")
        export_lines.append(f"export OMP_NUM_THREADS={threads_per_task}")
        export_lines.append(shell_thread_binding(threads_per_task))
    elif memory_per_cpu:
        run_job_cmd.append(f"--mem-per-cpu={memory_per_cpu}")
    if exclusive_requested(info, args.mode, extra_slurm_args) and "--exclusive" not in run_job_cmd:
        run_job_cmd.append("--exclusive")
    run_job_cmd.extend(extra_slurm_args)

    binary_check = [] if skip_build else [f"test -x {shlex.quote(str(binary))}"]
    output_marker = artifact / ".thunder_run_start"
    run_steps = [
        "set -euo pipefail",
        *export_lines,
        "trap 'rc=$?; "
        "printf \"Run end time: %s\\nRun exit code: %s\\n\" "
        "\"$(date --iso-8601=seconds)\" \"$rc\" >>\"$THUNDER_RUN_INFO\"; "
        "exit \"$rc\"' EXIT",
        "printf 'Run start time: %s\\nRun nodes: %s\\nRun partition: %s\\nRun time limit: %s\\n' "
        "\"$(date --iso-8601=seconds)\" \"${SLURM_JOB_NODELIST:-unknown}\" "
        "\"${SLURM_JOB_PARTITION:-unknown}\" \"${SLURM_JOB_TIME_LIMIT:-unknown}\" "
        ">>\"$THUNDER_RUN_INFO\"",
        shell_module_capture(run_info, "Modules (run job; output of ml)"),
        f"cd {shlex.quote(str(project_root))}",
        *binary_check,
        f"touch {shlex.quote(str(output_marker))}",
        f"cd {shlex.quote(str(run_directory))}",
        "set +e",
        f"{command} >{shlex.quote(str(stdout_path))} 2>{shlex.quote(str(stderr_path))}",
        "rc=$?",
        shell_collect_outputs(run_directory, artifact, output_marker),
        "set -e",
        "exit \"$rc\"",
    ]
    run_wrapped = "; ".join(run_steps)
    run_job_cmd.extend(["--wrap", run_wrapped])

    test["_environment"] = environment
    test["_build_stderr"] = str(build_stderr)
    test["_stdout_path"] = str(stdout_path)
    test["_run_info"] = str(run_info)
    test["_run_cores"] = int(task_count) if task_count else 1
    test["_run_nodes"] = int(node_count) if node_count else 0
    test["_partition"] = selected_partition or "default"
    test["_timeout_seconds"] = timeout_value
    return build_job_cmd, run_job_cmd, binary, build_stderr, stdout_path


def submit_test_jobs(config: Dict[str, Any], args: argparse.Namespace,
                     project_root: Path, test: Dict[str, Any],
                     artifact: Path, build: Dict[str, Any]
                     ) -> Tuple[str, str, str]:
    """Submit build + run jobs for a test. Returns (build_job_id, run_job_id, error)."""
    result = prepare_slurm_commands(config, args, project_root, test, artifact, build)
    if result is None:
        return "", "", "preparation failed"
    build_job_cmd, run_job_cmd, binary, build_stderr, stdout_path = result
    env = test.get("_environment", os.environ.copy())

    rc, build_job_id = sbatch_submit(build_job_cmd, project_root, env)
    if rc != 0 or not build_job_id:
        append_run_info(artifact, ["Error: Build job submission failed"])
        complete_run_info(artifact, "failed", "build submission failed")
        return "", "", "build submission failed"

    run_job_cmd.insert(1, f"--dependency=afterok:{build_job_id}")
    append_run_info(artifact, [f"Build SLURM job: {build_job_id}"])
    rc, run_job_id = sbatch_submit(run_job_cmd, project_root, env)
    if rc != 0 or not run_job_id:
        append_run_info(artifact, ["Error: Run job submission failed"])
        complete_run_info(artifact, "failed", "run submission failed")
        return build_job_id, "", "run submission failed"

    append_run_info(artifact, [f"Run SLURM job: {run_job_id}"])
    return build_job_id, run_job_id, ""


def cancel_run_job(run_job_id: str) -> None:
    """Cancel the run job when its build has failed."""
    if not run_job_id:
        return
    subprocess.run(["scancel", run_job_id],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def completed_slurm_state(job_id: str) -> str:
    if not job_id:
        return ""
    result = subprocess.run(
        ["sacct", "-j", job_id, "--format=State", "-n", "-P", "--allocations"],
        capture_output=True, text=True
    )
    states = [line.strip().split("|")[0].split("+")[0].split()[0]
              for line in result.stdout.splitlines() if line.strip()]
    return states[0] if states else ""


def completed_slurm_exit_code(job_id: str) -> int:
    """Return the allocation's exit code after a SLURM job leaves squeue."""
    if not job_id:
        return 1
    result = subprocess.run(
        ["sacct", "-j", job_id, "--format=ExitCode", "-n", "-P", "--allocations"],
        capture_output=True, text=True,
    )
    for line in result.stdout.splitlines():
        value = line.strip().split("|")[0]
        if value:
            try:
                return int(value.split(":", 1)[0])
            except ValueError:
                return 1
    return 1


ACTIVE_SLURM_STATES = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING"}
TERMINAL_SLURM_STATES = {
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
    "PREEMPTED", "OUT_OF_MEMORY",
}


def poll_job_states(jobs: List[Dict[str, Any]]) -> None:
    """Poll all SLURM jobs in a single squeue call and update statuses."""
    all_ids = []
    for job in jobs:
        if job["status"] in TERMINAL_STATES:
            continue
        if job.get("build_job_id"):
            all_ids.append(job["build_job_id"])
        if job.get("run_job_id"):
            all_ids.append(job["run_job_id"])
    if not all_ids:
        return
    result = subprocess.run(
        ["squeue", "-r", "-j", ",".join(all_ids), "-h", "-o", "%i %T"],
        capture_output=True, text=True
    )
    states: Dict[str, str] = {}
    for line in result.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            states[parts[0]] = parts[1]

    for job in jobs:
        if job["status"] in TERMINAL_STATES:
            continue
        build_id = job.get("build_job_id", "")
        run_id = job.get("run_job_id", "")
        build_state = states.get(build_id, "")
        run_state = states.get(run_id, "")

        # squeue and sacct are updated asynchronously, especially for array
        # elements.  A task may disappear from squeue while sacct still says
        # RUNNING/COMPLETING.  Never interpret that transient state as a build
        # failure; only terminal sacct states may drive failure handling.
        if build_id and build_state in ("PENDING", "CONFIGURING", "COMPLETING"):
            accounted_build_state = completed_slurm_state(build_id)
            if accounted_build_state in TERMINAL_SLURM_STATES:
                build_state = ""
            elif accounted_build_state in ACTIVE_SLURM_STATES:
                build_state = accounted_build_state
        if run_id and run_state in ("PENDING", "CONFIGURING", "COMPLETING"):
            accounted_run_state = completed_slurm_state(run_id)
            if accounted_run_state in TERMINAL_SLURM_STATES:
                run_state = ""
            elif accounted_run_state in ACTIVE_SLURM_STATES:
                run_state = accounted_run_state

        if not build_id and run_id:
            if run_state == "PENDING":
                set_job_status(job, STATUS_WAIT_RUN)
            elif run_state == "RUNNING":
                set_job_status(job, STATUS_RUNNING)
            elif run_state == "TIMEOUT":
                job["failure_stage"] = "runtime"
                complete_run_info(job["artifact"], "timeout", "timeout", 124)
                set_job_status(job, STATUS_TIMEOUT)
            elif run_state in ("FAILED", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY"):
                job["failure_stage"] = "runtime"
                complete_run_info(job["artifact"], "failed", "runtime error",
                                  completed_slurm_exit_code(run_id))
                set_job_status(job, STATUS_FAIL)
            elif not run_state:
                completed_state = completed_slurm_state(run_id)
                if completed_state == "COMPLETED":
                    set_job_status(job, STATUS_CHECKING)
                elif completed_state == "TIMEOUT":
                    job["failure_stage"] = "runtime"
                    complete_run_info(job["artifact"], "timeout", "timeout", 124)
                    set_job_status(job, STATUS_TIMEOUT)
                elif completed_state in ("FAILED", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY"):
                    job["failure_stage"] = "runtime"
                    complete_run_info(job["artifact"], "failed", "runtime error",
                                      completed_slurm_exit_code(run_id))
                    set_job_status(job, STATUS_FAIL)
            continue

        if build_id and build_state == "PENDING":
            set_job_status(job, STATUS_QUEUED)
        elif build_id and build_state == "RUNNING":
            set_job_status(job, STATUS_BUILDING)
        elif build_id and build_state in ("FAILED", "CANCELLED", "TIMEOUT",
                                          "NODE_FAIL", "OUT_OF_MEMORY"):
            cancel_run_job(run_id)
            job["failure_stage"] = "build"
            append_run_info(job["artifact"], [
                f"Build SLURM state: {build_state}",
                "Build exit code: 1",
            ])
            complete_run_info(job["artifact"], "failed", "build error", 1)
            set_job_status(job, STATUS_FAIL)
            continue
        elif build_id and not build_state:
            completed_build_state = completed_slurm_state(build_id)
            if completed_build_state in ACTIVE_SLURM_STATES:
                # sacct may lag behind the build wrapper's exit record. Keep
                # the job active and wait for a terminal accounting state.
                set_job_status(job, STATUS_BUILDING)
                continue
            if completed_build_state in TERMINAL_SLURM_STATES and completed_build_state != "COMPLETED":
                cancel_run_job(run_id)
                job["failure_stage"] = "build"
                build_rc = completed_slurm_exit_code(build_id)
                append_run_info(job["artifact"], [
                    f"Build SLURM state: {completed_build_state}",
                    f"Build exit code: {build_rc}",
                ])
                complete_run_info(job["artifact"], "failed", "build error", build_rc)
                set_job_status(job, STATUS_FAIL)
                continue
            if completed_build_state == "COMPLETED":
                if run_id and run_state == "PENDING":
                    set_job_status(job, STATUS_WAIT_RUN)
                elif run_id and run_state == "RUNNING":
                    set_job_status(job, STATUS_RUNNING)
                elif run_id and run_state == "TIMEOUT":
                    job["failure_stage"] = "runtime"
                    complete_run_info(job["artifact"], "timeout", "timeout", 124)
                    set_job_status(job, STATUS_TIMEOUT)
                elif run_id and run_state in ("FAILED", "CANCELLED",
                                              "NODE_FAIL", "OUT_OF_MEMORY"):
                    job["failure_stage"] = "runtime"
                    complete_run_info(job["artifact"], "failed", "runtime error",
                                      completed_slurm_exit_code(run_id))
                    set_job_status(job, STATUS_FAIL)
                elif run_id and not run_state and job["status"] in (
                        STATUS_QUEUED, STATUS_BUILDING, STATUS_WAIT_RUN,
                        STATUS_RUNNING):
                    completed_state = completed_slurm_state(run_id)
                    if completed_state == "TIMEOUT":
                        job["failure_stage"] = "runtime"
                        complete_run_info(job["artifact"], "timeout", "timeout", 124)
                        set_job_status(job, STATUS_TIMEOUT)
                    elif completed_state == "COMPLETED":
                        set_job_status(job, STATUS_CHECKING)
                    elif completed_state in ("FAILED", "CANCELLED",
                                             "NODE_FAIL", "OUT_OF_MEMORY"):
                        job["failure_stage"] = "runtime"
                        complete_run_info(job["artifact"], "failed", "runtime error",
                                          completed_slurm_exit_code(run_id))
                        set_job_status(job, STATUS_FAIL)


def format_elapsed(seconds: float) -> str:
    """Format elapsed time as Xm Ys."""
    if seconds < 0:
        return "--"
    minutes = int(seconds) // 60
    secs = int(seconds) % 60
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _ansi_extra(s: str) -> int:
    """Return the number of invisible ANSI escape bytes in a string."""
    import re as _re
    return len(s) - len(_re.sub(r'\033\[[0-9;]*m', '', s))


def status_display(status: str) -> str:
    """Return colored status string for dashboard."""
    if status == STATUS_PENDING:
        return "\033[2mPending\033[0m"
    if status == STATUS_QUEUED:
        return "\033[33mQueued\033[0m"
    if status == STATUS_BUILDING:
        return "\033[36mBuilding\033[0m"
    if status == STATUS_WAIT_RUN:
        return "\033[33mWaiting (run)\033[0m"
    if status == STATUS_RUNNING:
        return "\033[38;5;208mRunning\033[0m"
    if status == STATUS_CHECKING:
        return "\033[35mChecking\033[0m"
    if status == STATUS_PASS:
        return "\033[32m✓ PASS\033[0m"
    if status == STATUS_FAIL:
        return "\033[31m✗ FAIL\033[0m"
    if status == STATUS_SUBMIT_ERR:
        return "\033[31m✗ SUBMIT ERROR\033[0m"
    if status == STATUS_TIMEOUT:
        return "\033[31mTimeout\033[0m"
    if status == STATUS_BLOCKED:
        return "\033[31mBlocked\033[0m"
    return status


def job_log_path(job: Dict[str, Any]) -> str:
    """Return the relevant log path for a failed job."""
    artifact = job["artifact"]
    failure_stage = job.get("failure_stage")
    if failure_stage == "build":
        return str(artifact / "build.stderr.log")
    if failure_stage == "runtime":
        return str(artifact / "run.stderr.log")
    if failure_stage == "check":
        return str(artifact / "check.stdout.log")
    if info_field(artifact, "Build exit code") not in ("", "0"):
        return str(artifact / "build.stderr.log")
    if info_field(artifact, "Run exit code") not in ("", "0"):
        return str(artifact / "run.stderr.log")
    return str(artifact)


def draw_dashboard(jobs: List[Dict[str, Any]], first_draw: bool = False) -> int:
    """Draw/redraw the live dashboard. Returns number of lines drawn."""
    col_test = max(30, max((len(str(j["test"]["id"])) for j in jobs), default=30))
    col_origin = 8
    col_status = 18
    col_time = 9
    col_cores = 5
    col_nodes = 5
    has_mpi = any(job.get("nodes", 0) > 0 for job in jobs)
    has_subproject = any(job["test"].get("context_name", "root") != "root" for job in jobs)
    total_lines = len(jobs) + 3

    if not first_draw:
        sys.stdout.write(f"\033[{total_lines}A")

    header = f"  {'Test':<{col_test}}"
    sep = f"  {'─' * col_test}"
    if has_subproject:
        header += f" {'Origin':<{col_origin}}"
        sep += f" {'─' * col_origin}"
    header += f" {'Status':<{col_status}} {'Time':<{col_time}} {'Cores':<{col_cores}}"
    sep += f" {'─' * col_status} {'─' * col_time} {'─' * col_cores}"
    if has_mpi:
        header += f" {'Nodes':<{col_nodes}}"
        sep += f" {'─' * col_nodes}"
    header += " Log"
    sep += f" {'─' * 20}"
    sys.stdout.write(f"\033[K{header}\n")
    sys.stdout.write(f"\033[K{sep}\n")

    for job in jobs:
        test_id = str(job["test"]["id"])
        end_time = job.get("end_time")
        if end_time:
            base = job.get("run_start_time", job["start_time"])
            elapsed = format_elapsed(end_time - base)
        else:
            status_start_time = job.get("status_start_time", job["start_time"])
            elapsed = format_elapsed(time.time() - status_start_time)
        status_str = status_display(job["status"])
        cores = job.get("cores", 1)
        nodes = job.get("nodes", 0)
        cores_str = str(cores) if cores > 1 else ""
        nodes_str = str(nodes) if nodes > 0 else ""
        origin = job["test"].get("context_name", "root")
        origin_str = origin if origin != "root" else ""
        log_col = ""
        if job["status"] in (STATUS_FAIL, STATUS_SUBMIT_ERR, STATUS_TIMEOUT, STATUS_BLOCKED):
            log_col = f"\033[2m{job_log_path(job)}\033[0m"
        line = f"\033[K  {test_id:<{col_test}}"
        if has_subproject:
            line += f" {origin_str:<{col_origin}}"
        line += f" {status_str:<{col_status + _ansi_extra(status_str)}} {elapsed:<{col_time}} {cores_str:<{col_cores}}"
        if has_mpi:
            line += f" {nodes_str:<{col_nodes}}"
        line += f" {log_col}\n"
        sys.stdout.write(line)

    pass_count = sum(1 for j in jobs if j["status"] == STATUS_PASS)
    fail_count = sum(1 for j in jobs if j["status"] in (
        STATUS_FAIL, STATUS_SUBMIT_ERR, STATUS_TIMEOUT, STATUS_BLOCKED
    ))
    active_count = len(jobs) - pass_count - fail_count
    footer = f"  \033[32m{pass_count} passed\033[0m, \033[31m{fail_count} failed\033[0m, {active_count} active"
    sys.stdout.write(f"\033[K{footer}\n")
    sys.stdout.flush()
    return total_lines


def run_checks_for_jobs(jobs: List[Dict[str, Any]], config: Dict[str, Any],
                        args: argparse.Namespace) -> None:
    """Run checks for all completed jobs and set final status."""
    for job in jobs:
        if job["status"] != STATUS_CHECKING:
            continue
        test = job["test"]
        artifact = job["artifact"]
        test_config = test["config"]
        project_root = test["project_root"]

        run_job_id = job.get("run_job_id", "")
        run_state = completed_slurm_state(run_job_id)
        run_exit_code = completed_slurm_exit_code(run_job_id)
        if run_state != "COMPLETED" or run_exit_code != 0:
            job["failure_stage"] = "runtime"
            append_run_info(artifact, [
                f"Run SLURM state: {run_state or 'unknown'}",
                f"Run exit code: {run_exit_code}",
            ])
            complete_run_info(artifact, "failed", "runtime error", run_exit_code)
            set_job_status(job, STATUS_FAIL)
            continue

        passed, message = run_check(test_config, test, artifact, project_root, args)
        append_run_info(
            artifact,
            [
                f"Check result: {'PASS' if passed else 'FAIL'}",
                f"Check message: {message}",
            ],
        )
        if not passed:
            job["failure_stage"] = "check"
        complete_run_info(
            artifact,
            "finished" if passed else "failed",
            "PASS" if passed else "check failed",
            0,
        )
        set_job_status(job, STATUS_PASS if passed else STATUS_FAIL)


def execute_concurrent_tests(config: Dict[str, Any], args: argparse.Namespace,
                             project_root: Path, selected: List[Dict[str, Any]],
                             run_root: Path, max_concurrent: int = 0
                             ) -> List[Tuple[str, bool]]:
    """Submit all tests concurrently using a SLURM job array for builds."""
    run_root.mkdir(parents=True, exist_ok=True)
    jobs: List[Dict[str, Any]] = []

    # Prepare all jobs and build commands
    build_scripts: List[str] = []
    for index, test in enumerate(selected):
        artifact = run_root / str(test["id"])
        artifact.mkdir(parents=True, exist_ok=True)
        test_config = test["config"]
        test_root = test["project_root"]
        build = provider_config(test_config, test, "build", test_config.get("build", {}))
        # Apply per-test mode/profile in mixed serial/MPI concurrent runs.
        phase = test.get("_phase")
        phase_profile = test.get("_phase_profile")
        saved_mode = args.mode
        saved_profiles: Dict[str, str] = {}
        if phase:
            args.mode = str(phase)
        if phase_profile:
            for profile_dest in ("profile", "config"):
                if hasattr(args, profile_dest):
                    saved_profiles[profile_dest] = getattr(args, profile_dest)
                    setattr(args, profile_dest, phase_profile)
        initialize_run_info(
            artifact, test, test_root, args, str(args.mode), "slurm"
        )
        try:
            result = prepare_slurm_commands(test_config, args, test_root, test, artifact, build)
        finally:
            args.mode = saved_mode
            for profile_dest, saved_val in saved_profiles.items():
                setattr(args, profile_dest, saved_val)
        job_entry: Dict[str, Any] = {
            "test": test,
            "artifact": artifact,
            "index": index,
            "build_job_id": "",
            "run_job_id": "",
            "status": STATUS_PENDING,
            "start_time": time.time(),
            "run_job_cmd": None,
            "cores": 1,
            "nodes": 0,
            "build_task_index": None,
        }
        if result is None:
            complete_run_info(artifact, "failed", "SLURM preparation failed")
            set_job_status(job_entry, STATUS_SUBMIT_ERR)
        else:
            build_job_cmd, run_job_cmd, binary, build_stderr, stdout_path = result
            job_entry["run_job_cmd"] = run_job_cmd
            job_entry["cores"] = test.get("_run_cores", 1)
            job_entry["nodes"] = test.get("_run_nodes", 0)
            append_run_info(
                artifact,
                [
                    f"Binary: {binary}",
                    f"Configure command: {command_text(build_job_cmd) if build_job_cmd else 'none'}",
                    f"Run command: {command_text(run_job_cmd) if run_job_cmd else 'none'}",
                    f"Requested cores: {job_entry['cores']}",
                    f"Requested nodes: {job_entry['nodes'] or 'automatic'}",
                    f"Partition: {test.get('_partition', 'default')}",
                    f"Run time limit: {format_slurm_time(test.get('_timeout_seconds', 0))}",
                ],
            )
            if build_job_cmd:
                job_entry["build_task_index"] = len(build_scripts)
                wrap_idx = build_job_cmd.index("--wrap")
                build_scripts.append(build_job_cmd[wrap_idx + 1])
        jobs.append(job_entry)

    # Write dispatch script for the array job
    dispatch_script = run_root / "thunder_build_dispatch.sh"
    script_lines = ["#!/bin/bash", "set -euo pipefail", "case $SLURM_ARRAY_TASK_ID in"]
    for index, script in enumerate(build_scripts):
        escaped = script.replace("'", "'\\''")
        script_lines.append(f"  {index}) eval '{escaped}' ;;")
    script_lines.append("  *) echo 'Invalid array index'; exit 1 ;;")
    script_lines.append("esac")
    dispatch_script.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    dispatch_script.chmod(0o755)

    # Determine partition
    partition_args: List[str] = slurm_node_args(args)
    if args.partition:
        partition_args.append(f"--partition={args.partition}")

    # Submit build array job
    num_tasks = len(build_scripts)
    env = os.environ.copy()
    array_job_id = ""
    if num_tasks > 0:
        array_spec = f"0-{num_tasks - 1}"
        if max_concurrent > 0:
            array_spec += f"%{max_concurrent}"
        compile_jobs = args.compile_jobs
        build_array_cmd = [
            "sbatch",
            f"--array={array_spec}",
            f"--job-name=thunder_build",
            f"--chdir={project_root}",
            "--output=/dev/null",
            "--error=/dev/null",
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={compile_jobs}",
            "--time=00:20:00",
            *slurm_project_args(args),
            *partition_args,
            str(dispatch_script),
        ]
        rc, array_job_id = sbatch_submit(build_array_cmd, project_root, env)
        if rc != 0 or not array_job_id:
            for job in jobs:
                if job["status"] != STATUS_SUBMIT_ERR:
                    append_run_info(job["artifact"], ["Error: Build array submission failed"])
                    complete_run_info(job["artifact"], "failed", "build submission failed")
                    set_job_status(job, STATUS_SUBMIT_ERR)
            draw_dashboard(jobs, first_draw=True)
            return [(str(j["test"]["id"]), False) for j in jobs]
    dispatch_script.unlink(missing_ok=True)

    # Set build job IDs and submit run jobs with dependency on array tasks
    start_time = time.time()
    for job in jobs:
        if job["status"] == STATUS_SUBMIT_ERR or job["build_task_index"] is None:
            continue
        idx = job["build_task_index"]
        task_job_id = f"{array_job_id}_{idx}"
        job["build_job_id"] = task_job_id
        job["start_time"] = start_time
        append_run_info(job["artifact"], [f"Build SLURM job: {task_job_id}"])
        set_job_status(job, STATUS_QUEUED)

        run_job_cmd = job["run_job_cmd"]
        if run_job_cmd:
            run_job_cmd.insert(1, f"--dependency=afterok:{task_job_id}")
            test_env = job["test"].get("_environment", env)
            rc2, run_job_id = sbatch_submit(run_job_cmd, project_root, test_env)
            if rc2 != 0 or not run_job_id:
                append_run_info(job["artifact"], ["Error: Run job submission failed"])
                complete_run_info(job["artifact"], "failed", "run submission failed")
                set_job_status(job, STATUS_SUBMIT_ERR)
            else:
                job["run_job_id"] = run_job_id
                append_run_info(job["artifact"], [f"Run SLURM job: {run_job_id}"])

    jobs_by_id = {str(job["test"]["id"]): job for job in jobs}

    def schedule_ready_build_free_tests() -> None:
        for job in jobs:
            if job["status"] != STATUS_PENDING or job["build_task_index"] is not None:
                continue
            dependency_statuses = {
                test_id: dependency_job["status"]
                for test_id, dependency_job in jobs_by_id.items()
            }
            outcome, failed_dependencies = dependency_outcome(
                job["test"], dependency_statuses
            )
            if outcome == "blocked":
                append_run_info(job["artifact"], [
                    "Blocked by failed dependencies: " + ", ".join(failed_dependencies)
                ])
                complete_run_info(job["artifact"], "blocked", "dependency failed")
                set_job_status(job, STATUS_BLOCKED)
                continue
            if outcome == "waiting":
                continue
            run_job_cmd = job["run_job_cmd"]
            if not run_job_cmd:
                complete_run_info(job["artifact"], "failed", "run command missing")
                set_job_status(job, STATUS_SUBMIT_ERR)
                continue
            test_env = job["test"].get("_environment", env)
            rc2, run_job_id = sbatch_submit(run_job_cmd, project_root, test_env)
            if rc2 != 0 or not run_job_id:
                append_run_info(job["artifact"], ["Error: Run job submission failed"])
                complete_run_info(job["artifact"], "failed", "run submission failed")
                set_job_status(job, STATUS_SUBMIT_ERR)
            else:
                job["run_job_id"] = run_job_id
                append_run_info(job["artifact"], [f"Run SLURM job: {run_job_id}"])
                set_job_status(job, STATUS_WAIT_RUN)

    # Dashboard poll loop
    schedule_ready_build_free_tests()
    draw_dashboard(jobs, first_draw=True)
    while True:
        time.sleep(3)
        poll_job_states(jobs)
        run_checks_for_jobs(jobs, config, args)
        schedule_ready_build_free_tests()
        draw_dashboard(jobs)
        if all(j["status"] in TERMINAL_STATES for j in jobs):
            break

    results: List[Tuple[str, bool]] = []
    for job in jobs:
        passed = job["status"] == STATUS_PASS
        results.append((str(job["test"]["id"]), passed))
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--thunder-config", required=True)
    bootstrap_args, _ = bootstrap.parse_known_args(argv)
    config_path = Path(bootstrap_args.thunder_config).expanduser().resolve()
    config = load_json(config_path)
    validate_config(config, config_path)
    contexts = load_contexts(config, config_path)
    parser_config = merged_config_options(contexts, config)
    parser = build_parser(parser_config, config_path)
    args = parser.parse_args(argv)

    if args.rerun_failed and args.recheck:
        raise ThunderError("--rerun-failed cannot be combined with --recheck")
    if args.rerun_failed and args.clean_results:
        raise ThunderError("--rerun-failed cannot be combined with --clean-results")
    if args.rerun_failed and args.list_tests:
        raise ThunderError("--rerun-failed cannot be combined with --list-tests")

    global _nohup_mode
    _nohup_mode = args.nohup
    if not _nohup_mode:
        signal.signal(signal.SIGINT, _cancel_all_jobs)
        signal.signal(signal.SIGTERM, _cancel_all_jobs)

    for option in config_options(parser_config):
        mode_when_true = option.get("mode_when_true")
        if mode_when_true and as_bool(getattr(args, option_dest(option), False)):
            if args.mode == str(config.get("defaults", {}).get("mode", "all")):
                args.mode = str(mode_when_true)
    infer_mode_for_explicit_tests(args, argv)
    mode_profiles = config.get("mode_profiles", {})
    arg_placeholders = {k: str(v) for k, v in vars(args).items()
                        if v is not None and not isinstance(v, (list, dict))}

    def resolve_profile(mode: str) -> str:
        template = mode_profiles.get(mode, "Release")
        return replace_placeholders(str(template), arg_placeholders)

    profile_mode = "mpi" if args.mode in ("serial_then_mpi", "mpi_then_serial") else args.mode
    for profile_dest in ("profile", "config"):
        if not hasattr(args, profile_dest) or getattr(args, profile_dest) is None:
            setattr(args, profile_dest, resolve_profile(profile_mode))
    project_root = resolve_project_root(config, config_path)
    artifact_root = Path(args.artifact_dir or config.get("artifact_root", "regression_results"))
    if not artifact_root.is_absolute():
        artifact_root = project_root / artifact_root
    if args.clean_results:
        if artifact_root.exists():
            import shutil
            shutil.rmtree(artifact_root)
            print(f"Removed {artifact_root}")
        else:
            print(f"No results directory to clean ({artifact_root})")
        return 0
    tests = discover_all_tests(contexts)
    validate_test_categories(tests, config)

    if args.list_tests:
        category = getattr(args, "category", None)
        list_tests(test for test in tests if test_matches_category(test, category))
        return 0
    if args.recheck:
        if args.mode in ("serial_then_mpi", "mpi_then_serial"):
            raise ThunderError("--recheck cannot be combined with --mode serial_then_mpi / mpi_then_serial")
        selected = selected_tests(tests, args, config)
        if not selected:
            raise ThunderError("No tests selected")
        success = True
        for test in selected:
            artifact = latest_artifact(artifact_root, str(test["id"]))
            if artifact is None:
                print(f"  \033[31m✗\033[0m {test['id']}: no artifact found", file=sys.stderr)
                success = False
                continue
            passed, message = run_check(
                test["config"], test, artifact, test["project_root"], args
            )
            if passed:
                print(f"  \033[32m✓\033[0m {test['id']}: PASS")
            else:
                print(f"  \033[31m✗\033[0m {test['id']}: FAIL ({message})")
            success = success and passed
        return 0 if success else 1

    rerun_campaign: Optional[Path] = None
    rerun_results: Dict[Tuple[str, str], bool] = {}
    if args.rerun_failed:
        rerun_campaign = resolve_rerun_campaign(
            artifact_root, project_root, str(args.rerun_failed)
        )
        rerun_results = load_campaign_results(rerun_campaign)
        print(f"\n  THUNDER: Selecting non-passing tests from {rerun_campaign}\n")

    rerun_observed: Set[Tuple[str, str]] = set()
    rerun_passed: Set[Tuple[str, str]] = set()
    rerun_failed: Set[Tuple[str, str]] = set()
    rerun_dependencies: Set[Tuple[str, str]] = set()

    def apply_rerun_filter(selected: List[Dict[str, Any]],
                           phase: str) -> List[Dict[str, Any]]:
        if rerun_campaign is None:
            return selected
        filtered, observed, passed, failed = filter_rerun_failed_tests(
            tests, selected, phase, rerun_results
        )
        rerun_observed.update((phase, test_id) for test_id in observed)
        rerun_passed.update((phase, test_id) for test_id in passed)
        rerun_failed.update((phase, test_id) for test_id in failed)
        rerun_dependencies.update(
            (phase, str(test["id"])) for test in filtered
            if str(test["id"]) not in failed
        )
        return filtered

    run_root = new_run_root(artifact_root)
    phase_results: List[Tuple[str, bool]] = []
    if args.mode == "serial_then_mpi":
        phases = ["serial", "mpi"]
    elif args.mode == "mpi_then_serial":
        phases = ["mpi", "serial"]
    elif args.mode == "all":
        phases = ["mpi", "serial"]
    else:
        phases = [args.mode]
    use_sequential = args.no_concurrent or args.sequential or args.local or args.dry_run
    phase_selections: List[Tuple[str, List[Dict[str, Any]]]] = []
    for phase in phases:
        args.mode = phase
        for profile_dest in ("profile", "config"):
            if hasattr(args, profile_dest):
                setattr(args, profile_dest, resolve_profile(phase))
        selected = selected_tests(
            tests, args, config, strict_mode=len(phases) == 1
        )
        phase_selections.append((phase, apply_rerun_filter(selected, phase)))

    if rerun_campaign is not None:
        dependency_count = len(rerun_dependencies)
        dependency_text = (
            f"; added {dependency_count} required "
            f"dependenc{'y' if dependency_count == 1 else 'ies'}"
            if dependency_count else ""
        )
        print(
            f"  THUNDER: Selected {len(rerun_failed)} non-passing tests; "
            f"skipped {len(rerun_passed)} passing tests{dependency_text}.\n"
        )

    if not use_sequential and len(phases) > 1:
        # Concurrent multi-phase: collect all tests and run in a single dashboard
        all_selected: List[Dict[str, Any]] = []
        seen_ids: set = set()
        for phase, phase_tests in phase_selections:
            for test in phase_tests:
                tid = str(test["id"])
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                test["_phase"] = phase
                test["_phase_profile"] = resolve_profile(phase)
                all_selected.append(test)
        if all_selected:
            if not args.dry_run:
                write_campaign_plan(
                    run_root,
                    [(str(test["_phase"]), test) for test in all_selected],
                )
            total_serial = sum(1 for t in all_selected if t["_phase"] == "serial")
            total_mpi = sum(1 for t in all_selected if t["_phase"] == "mpi")
            print(f"\n  THUNDER: Running {len(all_selected)} tests "
                  f"({total_serial} serial, {total_mpi} MPI)\n")
            results = execute_concurrent_tests(
                config, args, project_root, all_selected, run_root,
                max_concurrent=args.concurrent
            )
            test_phase_map = {str(t["id"]): t["_phase"] for t in all_selected}
            phase_results.extend(
                (f"{test_phase_map.get(name, 'unknown')}/{name}", passed)
                for name, passed in results
            )
    else:
        campaign_plan = [
            (phase, test)
            for phase, selected in phase_selections
            for test in selected
        ]
        if campaign_plan and not args.dry_run:
            write_campaign_plan(run_root, campaign_plan)
        for phase, selected in phase_selections:
            args.mode = phase
            for profile_dest in ("profile", "config"):
                if hasattr(args, profile_dest):
                    setattr(args, profile_dest, resolve_profile(phase))
            if not selected:
                continue
            if len(phases) > 1:
                print(f"\n{'─' * 40}")
                print(f"  Phase: {phase} ({len(selected)} tests)")
                print(f"{'─' * 40}")
            elif not args.dry_run:
                print(f"\n  THUNDER: Running {len(selected)} tests (mode={phase})\n")
            phase_root = run_root / phase if len(phases) > 1 else run_root
            if use_sequential:
                phase_results.extend(
                    (f"{phase}/{name}" if len(phases) > 1 else name, passed)
                    for name, passed in execute_selected_tests(
                        config, args, project_root, selected, phase_root
                    )
                )
            else:
                phase_results.extend(
                    (f"{phase}/{name}" if len(phases) > 1 else name, passed)
                    for name, passed in execute_concurrent_tests(
                        config, args, project_root, selected, phase_root,
                        max_concurrent=args.concurrent
                    )
                )
    if not phase_results and rerun_campaign is not None:
        if not rerun_observed:
            raise ThunderError(
                f"Campaign {rerun_campaign} has no tests matching the current filters"
            )
        if not rerun_failed:
            print(f"  THUNDER: All {len(rerun_observed)} matching tests already passed; "
                  "nothing to rerun.")
            return 0
    if not phase_results:
        raise ThunderError("No tests selected")
    run_root.mkdir(parents=True, exist_ok=True)
    success = all(passed for _, passed in phase_results)
    total_pass = sum(1 for _, passed in phase_results if passed)
    total_fail = len(phase_results) - total_pass
    print(f"\n{'═' * 40}")
    if success:
        print(f"  \033[32mAll {len(phase_results)} tests passed.\033[0m")
    else:
        print(f"  \033[31m{total_fail} failed\033[0m, {total_pass} passed"
              f" ({len(phase_results)} total)")
        print()
        for name, passed in phase_results:
            if not passed:
                print(f"    \033[31m✗\033[0m {name}")
    print(f"{'═' * 40}\n")
    return 0 if success else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ThunderError as error:
        print(f"THUNDER error: {error}", file=sys.stderr)
        raise SystemExit(2)
