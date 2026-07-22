#!/usr/bin/env python3

"""THUNDER: Test Harness for Unified Numerical Development, Evaluation, and Regression."""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import signal
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# Global registry of SLURM job IDs submitted by this process.
_active_job_ids: Set[str] = set()
_nohup_mode: bool = False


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
    parser.add_argument("--nproc", type=int, default=os.cpu_count() or 1,
                        help="Build parallelism (local mode)")
    parser.add_argument("--compile-jobs", type=int, default=8,
                        help="Number of CPUs for SLURM build jobs (default: 8)")
    parser.add_argument("--artifact-dir", help="Override the regression artifact directory")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep artifacts on success")
    parser.add_argument("--verbose", action="store_true", help="Print commands and subprocess output")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved work without executing")
    parser.add_argument("--recheck", action="store_true", help="Run checks against the latest artifact")
    parser.add_argument("--clean-results", action="store_true",
                        help="Delete the configured regression artifact directory")
    parser.add_argument("--local", action="store_true", help="Run SLURM tests directly")
    parser.add_argument("--partition", help="Override the SLURM partition")
    parser.add_argument("--sequential", action="store_true", help="Run tests sequentially (alias for --no-concurrent)")
    parser.add_argument("--no-concurrent", action="store_true", help="Run tests sequentially")
    parser.add_argument("--concurrent", type=int, default=0, metavar="N",
                        help="Max concurrent tests (0=unlimited, default)")
    parser.add_argument("--nohup", action="store_true",
                        help="Do not cancel SLURM jobs on interrupt (non-interactive)")
    add_config_options(parser, config)
    return parser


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
            discovered.append({
                "info": info,
                "directory": test_directory,
                "metadata": metadata,
                "namespace": namespace,
                "provider": namespace,
                "relative": relative,
            })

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
    return tests


def test_matches_mode(test: Dict[str, Any], mode: str) -> bool:
    if mode == "all":
        return True
    tags = {str(tag).lower() for tag in as_list(test["info"].get("TAGS", ""))}
    return mode in tags


def selected_tests(tests: List[Dict[str, Any]], args: argparse.Namespace,
                   config: Dict[str, Any], strict_mode: bool = True) -> List[Dict[str, Any]]:
    selected = [test for test in tests if test_matches_mode(test, args.mode)]
    if args.test:
        wanted = set(args.test)
        aliases = {str(test["info"].get("LEGACY_TEST_ID")) for test in tests
                   if test["info"].get("LEGACY_TEST_ID")}
        selected = [
            test for test in selected
            if test["id"] in wanted or test["info"].get("LEGACY_TEST_ID") in wanted
        ]
        unknown = wanted - {str(test["id"]) for test in selected}
        unknown -= aliases
        if unknown and strict_mode:
            raise ThunderError("Unknown or mode-filtered test: " + ", ".join(sorted(unknown)))
    return selected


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
    build_directory = (project_root / str(build.get("build_dir", "build_regression"))).resolve()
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
    build_directory = (project_root / str(build.get("build_dir", "build"))).resolve()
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


def build_plan(config: Dict[str, Any], args: argparse.Namespace, project_root: Path,
               test: Dict[str, Any], build: Dict[str, Any],
               isolated_job: bool = False) -> Tuple[List[str], List[str], Path]:
    build_directory = (project_root / str(build.get("build_dir", "build_regression"))).resolve()
    if isolated_job and str(build.get("mode", "grouped")) == "grouped":
        isolated_id = str(test["id"]).replace("/", "__")
        build_directory = build_directory / "thunder_jobs" / isolated_id
    nproc = getattr(args, "compile_jobs", args.nproc) if isolated_job else args.nproc
    binary_template = str(build.get("binary", "{build_dir}/examples/{build_target}"))
    mapping = placeholders(
        project_root, build_directory, test, Path(binary_template), args
    )
    mapping["nproc"] = nproc
    binary = Path(replace_placeholders(binary_template, mapping)).expanduser()
    if str(build.get("mode", "grouped")) == "grouped":
        configure_command = command_with_placeholders(
            build.get("configure_command", []),
            {"project_root": project_root, "build_dir": build_directory, "nproc": nproc},
        )
        configure_command.extend(cmake_arguments(config, args, build))
        build_command = command_with_placeholders(
            build.get("build_command", []),
            {"project_root": project_root, "build_dir": build_directory, "nproc": nproc},
        )
        build_command.extend([
            "--target",
            str(test["info"].get("BUILD_TARGET", test["directory"].name)),
        ])
        return configure_command, build_command, binary

    build_command = command_with_placeholders(build.get("command", []), mapping)
    build_command.extend(as_list(test["info"].get("BUILD_ARGS", "")))
    return [], build_command, binary


def run_build_plan(configure_command: List[str], build_command: List[str],
                   project_root: Path, artifact: Path, args: argparse.Namespace) -> bool:
    build_stdout = artifact / "build.stdout.log"
    build_stderr = artifact / "build.stderr.log"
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
                    (artifact / "build_status.txt").write_text("1\n", encoding="utf-8")
                    return False
    (artifact / "build_status.txt").write_text("0\n", encoding="utf-8")
    return True


def latest_artifact(artifact_root: Path, test_id: str) -> Optional[Path]:
    candidates = sorted(
        (path / test_id for path in artifact_root.iterdir() if path.is_dir()
         and (path / test_id).is_dir()),
        reverse=True,
    )
    return candidates[0] if candidates else None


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
    library = (project_root / str(check_library)).resolve()
    run_directory = test.get("run_directory")
    if run_directory is None and test["info"].get("RUN_DIR_REL"):
        run_directory = (project_root / str(test["info"]["RUN_DIR_REL"])).resolve()
    if run_directory is None:
        run_directory = test["directory"]
    command = (
        f"source {shlex.quote(str(library))}; "
        f"if {check} {shlex.quote(str(run_directory))} 0 "
        f"{shlex.quote(str(artifact / 'run.stdout.log'))} "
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


def compute_tasks_per_node(memory_per_cpu: str, partition_args: List[str]) -> int:
    """Determine safe tasks per node from the smallest available node."""
    required_mb = parse_slurm_memory_mb(memory_per_cpu)
    if required_mb <= 0:
        raise ThunderError(f"Invalid memory per CPU value: {memory_per_cpu}")
    result = subprocess.run(
        ["sinfo", *partition_args, "-h", "-o", "%m"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise ThunderError(f"Unable to query SLURM node memory with sinfo: {result.stderr.strip()}")
    node_memories = [
        parse_slurm_memory_mb(line)
        for line in result.stdout.splitlines()
        if parse_slurm_memory_mb(line) > 0
    ]
    if not node_memories:
        raise ThunderError("sinfo returned no usable node memory for the selected partition")
    return min(node_memories) // required_mb


def wait_for_job(job_id: str, test_id: str, status_label: str,
                 log_path: str = "") -> int:
    """Poll a SLURM job until it finishes. Returns exit code."""
    shown_running = False
    while True:
        time.sleep(3)
        state_result = subprocess.run(
            ["squeue", "-j", job_id, "-h", "-o", "%T"],
            capture_output=True, text=True
        )
        state = state_result.stdout.strip()
        if not state or state in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                                  "NODE_FAIL", "PREEMPTED", "OUT_OF_MEMORY"):
            break
        if state == "RUNNING" and not shown_running:
            suffix = f"  \033[2m→ {log_path}\033[0m" if log_path else ""
            print_status(test_id, f"{status_label}...{suffix}")
            shown_running = True
    unregister_job_id(job_id)
    exit_result = subprocess.run(
        ["sacct", "-j", job_id, "--format=ExitCode", "-n", "-P", "--noconvert"],
        capture_output=True, text=True
    )
    exit_line = exit_result.stdout.strip().splitlines()[0] if exit_result.stdout.strip() else "0:0"
    return int(exit_line.split(":")[0])


def run_test(config: Dict[str, Any], args: argparse.Namespace, project_root: Path,
             test: Dict[str, Any], artifact: Path, grouped_binary_root: Path,
             build: Dict[str, Any]) -> bool:
    info = test["info"]
    run = provider_config(config, test, "run", config.get("run", {}))
    run_mode = str(metadata_value(info, "RUN_MODE", args.mode, run.get("mode", "direct")))
    if as_bool(run.get("force_slurm", False)):
        run_mode = "slurm"
    if args.local:
        run_mode = "direct"
    configure_command, build_command, binary = build_plan(
        config, args, project_root, test, build, run_mode == "slurm"
    )
    if args.dry_run:
        for build_step in [configure_command, build_command]:
            if build_step:
                print_command("build", build_step, True)
    if run_mode != "slurm" and not args.dry_run:
        print_status(str(test["id"]), "Building...")
        if not run_build_plan(
            configure_command, build_command, project_root, artifact, args
        ):
            return False
        if not binary.exists():
            (artifact / "run_detail.txt").write_text(f"Binary not found: {binary}\n", encoding="utf-8")
            return False

    run_command = metadata_value(info, "RUN_COMMAND", args.mode)
    if run_command is None:
        run_command = run.get("default_command", "{binary}")
    mapping = placeholders(project_root, grouped_binary_root, test, binary, args)
    command = shell_command(run_command, mapping)
    run_arguments = metadata_value(info, "RUN_ARGS", args.mode)
    if run_arguments:
        command += " " + " ".join(shlex.quote(item) for item in as_list(run_arguments))
    environment = os.environ.copy()
    binary_environment = run.get("binary_environment", "THUNDER_BIN")
    if isinstance(binary_environment, dict):
        binary_variable = str(binary_environment.get(test.get("provider"), "THUNDER_BIN"))
    else:
        binary_variable = str(binary_environment)
    environment[binary_variable] = str(binary)
    environment["THUNDER_BIN"] = str(binary)
    environment["RICH_BIN"] = str(binary)
    environment["STORM_BIN"] = str(binary)
    environment["THUNDER_TEST_ID"] = str(test["id"])
    environment["THUNDER_TEST_DIR"] = str(test["directory"])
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
    start_epoch = int(time.time())
    (artifact / "run_start_epoch.txt").write_text(f"{start_epoch}\n", encoding="utf-8")
    timeout_value = float(metadata_value(info, "TIMEOUT", args.mode, run.get("timeout", 3600)))
    run_directory = test["directory"]
    if info.get("RUN_DIR_REL"):
        run_directory = (project_root / str(info["RUN_DIR_REL"])).resolve()
    if not run_directory.is_dir():
        (artifact / "run_detail.txt").write_text(
            f"Run directory not found: {run_directory}\n", encoding="utf-8"
        )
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

        build_stdout = artifact / "build.stdout.log"
        build_stderr = artifact / "build.stderr.log"
        build_steps = [
            f"if ! {command_text(build_step)} >>{shlex.quote(str(build_stdout))} "
            f"2>>{shlex.quote(str(build_stderr))}; then "
            f"echo 1 >{shlex.quote(str(artifact / 'build_status.txt'))}; exit 1; fi"
            for build_step in [configure_command, build_command]
            if build_step
        ]
        export_lines = [
            f"export {binary_variable}={shlex.quote(str(binary))}",
            f"export THUNDER_BIN={shlex.quote(str(binary))}",
            f"export RICH_BIN={shlex.quote(str(binary))}",
            f"export STORM_BIN={shlex.quote(str(binary))}",
        ]
        for key, value in environment.items():
            if key in config.get("environment", {}) or key in {"SLURM_NTASKS", "MPI_NP"}:
                export_lines.append(f"export {key}={shlex.quote(str(value))}")

        # --- Build job: exclusive, full node for parallel compilation ---
        build_wrapped = "; ".join([
            "set -euo pipefail",
            f"cd {shlex.quote(str(project_root))}",
            *export_lines,
            *build_steps,
            f"echo 0 >{shlex.quote(str(artifact / 'build_status.txt'))}",
        ])
        compile_jobs = args.compile_jobs
        build_job_cmd = [
            "sbatch",
            f"--job-name=thunder_build_{sanitized_id}",
            f"--chdir={project_root}",
            f"--output={build_stdout}",
            f"--error={build_stderr}",
            f"--ntasks={compile_jobs}",
            "--time=01:00:00",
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
        if as_bool(metadata_value(info, "EXCLUSIVE", args.mode, False)):
            run_job_cmd.append("--exclusive")
        run_job_cmd.extend(extra_slurm_args)

        run_steps = [
            "set -euo pipefail",
            f"cd {shlex.quote(str(project_root))}",
            *export_lines,
            f"test -x {shlex.quote(str(binary))}",
            f"cd {shlex.quote(str(run_directory))}",
            "set +e",
            f"{command} >{shlex.quote(str(stdout_path))} 2>{shlex.quote(str(stderr_path))}",
            "rc=$?",
            f"echo \"$rc\" >{shlex.quote(str(artifact / 'run_exit_code.txt'))}",
            f"echo \"$(date +%s)\" >{shlex.quote(str(artifact / 'run_end_epoch.txt'))}",
            "set -e",
            "exit \"$rc\"",
        ]
        run_wrapped = "; ".join(run_steps)
        run_job_cmd.extend(["--wrap", run_wrapped])

        print_command("build-job", build_job_cmd, args.verbose)
        print_command("run-job", run_job_cmd, args.verbose)
        if args.dry_run:
            print(f"  {test['id']}: sbatch build (exclusive) → sbatch run (dependency)")
            return True

        # Submit build job
        print_status(str(test["id"]), "Waiting (build)...")
        rc, build_job_id = sbatch_submit(build_job_cmd, project_root, environment)
        if rc != 0 or not build_job_id:
            (artifact / "build_status.txt").write_text("1\n", encoding="utf-8")
            return False

        # Wait for build
        build_rc = wait_for_job(build_job_id, str(test["id"]), "Building",
                                str(build_stderr))
        if build_rc != 0:
            (artifact / "build_status.txt").write_text("1\n", encoding="utf-8")
            return False

        # Submit run job with dependency on build
        run_job_cmd.insert(1, f"--dependency=afterok:{build_job_id}")
        print_status(str(test["id"]), "Waiting (run)...")
        rc, run_job_id = sbatch_submit(run_job_cmd, project_root, environment)
        if rc != 0 or not run_job_id:
            return False

        # Wait for run
        return_code = wait_for_job(run_job_id, str(test["id"]), "Running",
                                   str(stdout_path))
    else:
        print_status(str(test["id"]), "Running...")
        print_command("run", ["bash", "-lc", command], args.verbose)
        return_code = run_process(
            ["bash", "-lc", command], run_directory, stdout_path, stderr_path,
            timeout_value, environment, args.verbose
        )
    (artifact / "run_exit_code.txt").write_text(f"{return_code}\n", encoding="utf-8")
    (artifact / "run_end_epoch.txt").write_text(f"{int(time.time())}\n", encoding="utf-8")
    if return_code != 0:
        return False
    passed, message = run_check(config, test, artifact, project_root, args)
    (artifact / "check_result.txt").write_text(
        f"{'PASS' if passed else 'FAIL'}\t{message}\n", encoding="utf-8"
    )
    return passed


def list_tests(tests: Iterable[Dict[str, Any]]) -> None:
    for test in tests:
        info = test["info"]
        tags = info.get("TAGS", "")
        print(f"{test['id']}\t{tags}\t{test['directory']}\t{test['metadata']}")


def failure_reason(artifact: Path) -> Tuple[str, str]:
    """Return (reason, log_path) explaining why a test failed."""
    detail = artifact / "run_detail.txt"
    if detail.exists():
        text = detail.read_text(encoding="utf-8").strip()
        if "Binary not found" in text:
            return "build error (binary not found)", str(detail)
    build_status = artifact / "build_status.txt"
    if build_status.exists() and build_status.read_text(encoding="utf-8").strip() != "0":
        stderr_log = artifact / "build.stderr.log"
        return "build error", str(stderr_log if stderr_log.exists() else build_status)
    run_exit = artifact / "run_exit_code.txt"
    if run_exit.exists() and run_exit.read_text(encoding="utf-8").strip() != "0":
        stderr_log = artifact / "run.stderr.log"
        stdout_log = artifact / "run.stdout.log"
        return "runtime error", str(stderr_log if stderr_log.exists() else stdout_log)
    check_result = artifact / "check_result.txt"
    if check_result.exists() and not check_result.read_text(encoding="utf-8").startswith("PASS"):
        check_log = artifact / "check.stdout.log"
        return "check failed", str(check_log if check_log.exists() else check_result)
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
    total = len(selected)
    for index, test in enumerate(selected, start=1):
        artifact = run_root / str(test["id"])
        artifact.mkdir(parents=True, exist_ok=True)
        test_config = test["config"]
        test_root = test["project_root"]
        build = provider_config(test_config, test, "build", test_config.get("build", {}))
        if not args.dry_run:
            print_status(str(test["id"]), f"[{index}/{total}] Submitting...")
        passed = run_test(
            test_config, args, test_root, test, artifact, test_root, build
        )
        results.append((str(test["id"]), passed))
        print(f"\r\033[K{format_result(str(test['id']), passed, artifact, args.dry_run)}")
    (run_root / "summary.txt").write_text(
        "\n".join(f"{name}\t{'PASS' if passed else 'FAIL'}" for name, passed in results) + "\n",
        encoding="utf-8",
    )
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

TERMINAL_STATES = {STATUS_PASS, STATUS_FAIL, STATUS_SUBMIT_ERR}


def set_job_status(job: Dict[str, Any], status: str) -> None:
    """Set job status. Records end_time when entering a terminal state."""
    job["status"] = status
    if status in TERMINAL_STATES and "end_time" not in job:
        job["end_time"] = time.time()
        unregister_job_id(job.get("build_job_id", ""))
        unregister_job_id(job.get("run_job_id", ""))


def prepare_slurm_commands(config: Dict[str, Any], args: argparse.Namespace,
                           project_root: Path, test: Dict[str, Any],
                           artifact: Path, build: Dict[str, Any]
                           ) -> Optional[Tuple[List[str], List[str], Path, Path, Path]]:
    """Prepare build and run sbatch commands for a test. Returns None on error."""
    info = test["info"]
    run = provider_config(config, test, "run", config.get("run", {}))
    configure_command, build_command, binary = build_plan(
        config, args, project_root, test, build, True
    )
    run_command = metadata_value(info, "RUN_COMMAND", args.mode)
    if run_command is None:
        run_command = run.get("default_command", "{binary}")
    build_directory = (project_root / str(build.get("build_dir", "build_regression"))).resolve()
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
    environment[binary_variable] = str(binary)
    environment["THUNDER_BIN"] = str(binary)
    environment["RICH_BIN"] = str(binary)
    environment["STORM_BIN"] = str(binary)
    environment["THUNDER_TEST_ID"] = str(test["id"])
    environment["THUNDER_TEST_DIR"] = str(test["directory"])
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
    timeout_value = float(metadata_value(info, "TIMEOUT", args.mode, run.get("timeout", 3600)))
    run_directory = test["directory"]
    if info.get("RUN_DIR_REL"):
        run_directory = (project_root / str(info["RUN_DIR_REL"])).resolve()
    if not run_directory.is_dir():
        (artifact / "run_detail.txt").write_text(
            f"Run directory not found: {run_directory}\n", encoding="utf-8"
        )
        return None

    sanitized_id = str(test["id"]).replace("/", "_")
    partition_args: List[str] = []
    if args.partition:
        partition_args.append(f"--partition={args.partition}")
    else:
        partition = metadata_value(info, "SLURM_PARTITION", args.mode)
        if partition:
            partition_args.append(f"--partition={partition}")

    build_stdout = artifact / "build.stdout.log"
    build_stderr = artifact / "build.stderr.log"
    build_steps = [
        f"if ! {command_text(build_step)} >>{shlex.quote(str(build_stdout))} "
        f"2>>{shlex.quote(str(build_stderr))}; then "
        f"echo 1 >{shlex.quote(str(artifact / 'build_status.txt'))}; exit 1; fi"
        for build_step in [configure_command, build_command]
        if build_step
    ]
    export_lines = [
        f"export {binary_variable}={shlex.quote(str(binary))}",
        f"export THUNDER_BIN={shlex.quote(str(binary))}",
        f"export RICH_BIN={shlex.quote(str(binary))}",
        f"export STORM_BIN={shlex.quote(str(binary))}",
    ]
    for key, value in environment.items():
        if key in config.get("environment", {}) or key in {"SLURM_NTASKS", "MPI_NP"}:
            export_lines.append(f"export {key}={shlex.quote(str(value))}")

    build_wrapped = "; ".join([
        "set -euo pipefail",
        f"cd {shlex.quote(str(project_root))}",
        *export_lines,
        *build_steps,
        f"echo 0 >{shlex.quote(str(artifact / 'build_status.txt'))}",
    ])
    compile_jobs = args.compile_jobs
    build_job_cmd = [
        "sbatch",
        f"--job-name=thunder_build_{sanitized_id}",
        f"--chdir={project_root}",
        f"--output={build_stdout}",
        f"--error={build_stderr}",
        f"--ntasks={compile_jobs}",
        "--time=01:00:00",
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
    if memory_per_cpu and task_count:
        memory_tasks_per_node = compute_tasks_per_node(str(memory_per_cpu), partition_args)
        if memory_tasks_per_node <= 0:
            raise ThunderError(
                f"{test['id']}: {memory_per_cpu} per CPU exceeds available SLURM node memory"
            )
    run_job_cmd = [
        "sbatch",
        f"--job-name=thunder_run_{sanitized_id}",
        f"--chdir={run_directory}",
        f"--output={stdout_path}",
        f"--error={stderr_path}",
        f"--time={format_slurm_time(timeout_value)}",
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
        if "--exclusive" not in extra_slurm_args:
            run_job_cmd.append("--exclusive")
    if node_count:
        run_job_cmd.append(f"--nodes={node_count}")
    if memory_per_cpu:
        run_job_cmd.append(f"--mem-per-cpu={memory_per_cpu}")
    if as_bool(metadata_value(info, "EXCLUSIVE", args.mode, False)):
        run_job_cmd.append("--exclusive")
    run_job_cmd.extend(extra_slurm_args)

    run_steps = [
        "set -euo pipefail",
        f"cd {shlex.quote(str(project_root))}",
        *export_lines,
        f"test -x {shlex.quote(str(binary))}",
        f"cd {shlex.quote(str(run_directory))}",
        "set +e",
        f"{command} >{shlex.quote(str(stdout_path))} 2>{shlex.quote(str(stderr_path))}",
        "rc=$?",
        f"echo \"$rc\" >{shlex.quote(str(artifact / 'run_exit_code.txt'))}",
        f"echo \"$(date +%s)\" >{shlex.quote(str(artifact / 'run_end_epoch.txt'))}",
        "set -e",
        "exit \"$rc\"",
    ]
    run_wrapped = "; ".join(run_steps)
    run_job_cmd.extend(["--wrap", run_wrapped])

    test["_environment"] = environment
    test["_build_stderr"] = str(build_stderr)
    test["_stdout_path"] = str(stdout_path)
    test["_run_cores"] = int(task_count) if task_count else 1
    test["_run_nodes"] = int(node_count) if node_count else 0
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
        (artifact / "build_status.txt").write_text("1\n", encoding="utf-8")
        return "", "", "build submission failed"

    run_job_cmd.insert(1, f"--dependency=afterok:{build_job_id}")
    rc, run_job_id = sbatch_submit(run_job_cmd, project_root, env)
    if rc != 0 or not run_job_id:
        return build_job_id, "", "run submission failed"

    (artifact / "run_start_epoch.txt").write_text(f"{int(time.time())}\n", encoding="utf-8")
    return build_job_id, run_job_id, ""


def cancel_run_job(run_job_id: str) -> None:
    """Cancel the run job when its build has failed."""
    if not run_job_id:
        return
    subprocess.run(["scancel", run_job_id],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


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

        if build_id and build_state == "PENDING":
            job["status"] = STATUS_QUEUED
        elif build_id and build_state == "RUNNING":
            job["status"] = STATUS_BUILDING
        elif build_id and build_state in ("FAILED", "CANCELLED", "TIMEOUT",
                                          "NODE_FAIL", "OUT_OF_MEMORY"):
            cancel_run_job(run_id)
            set_job_status(job, STATUS_FAIL)
            continue
        elif build_id and not build_state:
            build_status_file = job["artifact"] / "build_status.txt"
            if build_status_file.exists():
                if build_status_file.read_text(encoding="utf-8").strip() != "0":
                    cancel_run_job(run_id)
                    set_job_status(job, STATUS_FAIL)
                    continue
            if run_id and run_state == "PENDING":
                job["status"] = STATUS_WAIT_RUN
            elif run_id and run_state == "RUNNING":
                job["status"] = STATUS_RUNNING
            elif run_id and run_state in ("FAILED", "CANCELLED", "TIMEOUT",
                                          "NODE_FAIL", "OUT_OF_MEMORY"):
                set_job_status(job, STATUS_FAIL)
            elif run_id and not run_state and job["status"] in (
                    STATUS_BUILDING, STATUS_WAIT_RUN, STATUS_RUNNING):
                job["status"] = STATUS_CHECKING


def format_elapsed(seconds: float) -> str:
    """Format elapsed time as Xm Ys."""
    if seconds < 0:
        return "--"
    minutes = int(seconds) // 60
    secs = int(seconds) % 60
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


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
        return "\033[34mRunning\033[0m"
    if status == STATUS_CHECKING:
        return "\033[35mChecking\033[0m"
    if status == STATUS_PASS:
        return "\033[32m✓ PASS\033[0m"
    if status == STATUS_FAIL:
        return "\033[31m✗ FAIL\033[0m"
    if status == STATUS_SUBMIT_ERR:
        return "\033[31m✗ SUBMIT ERROR\033[0m"
    return status


def job_log_path(job: Dict[str, Any]) -> str:
    """Return the relevant log path for a failed job."""
    artifact = job["artifact"]
    build_status = artifact / "build_status.txt"
    if build_status.exists() and build_status.read_text(encoding="utf-8").strip() != "0":
        return str(artifact / "build.stderr.log")
    run_exit = artifact / "run_exit_code.txt"
    if run_exit.exists() and run_exit.read_text(encoding="utf-8").strip() != "0":
        return str(artifact / "run.stderr.log")
    detail = artifact / "run_detail.txt"
    if detail.exists():
        return str(detail)
    return str(artifact)


def draw_dashboard(jobs: List[Dict[str, Any]], first_draw: bool = False) -> int:
    """Draw/redraw the live dashboard. Returns number of lines drawn."""
    col_test = 30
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
        if len(test_id) > col_test:
            test_id = test_id[:col_test - 2] + ".."
        end_time = job.get("end_time")
        if end_time:
            elapsed = format_elapsed(end_time - job["start_time"])
        else:
            elapsed = format_elapsed(time.time() - job["start_time"])
        status_str = status_display(job["status"])
        cores = job.get("cores", 1)
        nodes = job.get("nodes", 0)
        cores_str = str(cores) if cores > 1 else ""
        nodes_str = str(nodes) if nodes > 0 else ""
        origin = job["test"].get("context_name", "root")
        origin_str = origin if origin != "root" else ""
        log_col = ""
        if job["status"] in (STATUS_FAIL, STATUS_SUBMIT_ERR):
            log_col = f"\033[2m{job_log_path(job)}\033[0m"
        line = f"\033[K  {test_id:<{col_test}}"
        if has_subproject:
            line += f" {origin_str:<{col_origin}}"
        line += f" {status_str:<{col_status + 9}} {elapsed:<{col_time}} {cores_str:<{col_cores}}"
        if has_mpi:
            line += f" {nodes_str:<{col_nodes}}"
        line += f" {log_col}\n"
        sys.stdout.write(line)

    pass_count = sum(1 for j in jobs if j["status"] == STATUS_PASS)
    fail_count = sum(1 for j in jobs if j["status"] in (STATUS_FAIL, STATUS_SUBMIT_ERR))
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

        run_exit_file = artifact / "run_exit_code.txt"
        if run_exit_file.exists():
            rc = run_exit_file.read_text(encoding="utf-8").strip()
            if rc != "0":
                set_job_status(job, STATUS_FAIL)
                continue

        passed, message = run_check(test_config, test, artifact, project_root, args)
        (artifact / "check_result.txt").write_text(
            f"{'PASS' if passed else 'FAIL'}\t{message}\n", encoding="utf-8"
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
        }
        if result is None:
            set_job_status(job_entry, STATUS_SUBMIT_ERR)
        else:
            build_job_cmd, run_job_cmd, binary, build_stderr, stdout_path = result
            job_entry["run_job_cmd"] = run_job_cmd
            job_entry["cores"] = test.get("_run_cores", 1)
            job_entry["nodes"] = test.get("_run_nodes", 0)
            # Extract the --wrap content from the build command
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
    partition_args: List[str] = []
    if args.partition:
        partition_args.append(f"--partition={args.partition}")

    # Submit build array job
    num_tasks = len(build_scripts)
    if num_tasks == 0:
        draw_dashboard(jobs, first_draw=True)
        return [(str(j["test"]["id"]), False) for j in jobs]

    array_spec = f"0-{num_tasks - 1}"
    if max_concurrent > 0:
        array_spec += f"%{max_concurrent}"

    compile_jobs = args.compile_jobs
    build_array_cmd = [
        "sbatch",
        f"--array={array_spec}",
        f"--job-name=thunder_build",
        f"--chdir={project_root}",
        f"--output={run_root}/%a_build.out",
        f"--error={run_root}/%a_build.err",
        f"--ntasks={compile_jobs}",
        "--time=01:00:00",
        *partition_args,
        str(dispatch_script),
    ]

    env = os.environ.copy()
    rc, array_job_id = sbatch_submit(build_array_cmd, project_root, env)
    if rc != 0 or not array_job_id:
        for job in jobs:
            if job["status"] != STATUS_SUBMIT_ERR:
                set_job_status(job, STATUS_SUBMIT_ERR)
        draw_dashboard(jobs, first_draw=True)
        return [(str(j["test"]["id"]), False) for j in jobs]

    # Set build job IDs and submit run jobs with dependency on array tasks
    start_time = time.time()
    for job in jobs:
        if job["status"] == STATUS_SUBMIT_ERR:
            continue
        idx = job["index"]
        task_job_id = f"{array_job_id}_{idx}"
        job["build_job_id"] = task_job_id
        job["status"] = STATUS_QUEUED
        job["start_time"] = start_time

        run_job_cmd = job["run_job_cmd"]
        if run_job_cmd:
            run_job_cmd.insert(1, f"--dependency=afterok:{task_job_id}")
            test_env = job["test"].get("_environment", env)
            rc2, run_job_id = sbatch_submit(run_job_cmd, project_root, test_env)
            if rc2 != 0 or not run_job_id:
                set_job_status(job, STATUS_SUBMIT_ERR)
            else:
                job["run_job_id"] = run_job_id

    # Dashboard poll loop
    draw_dashboard(jobs, first_draw=True)
    while True:
        time.sleep(3)
        poll_job_states(jobs)
        run_checks_for_jobs(jobs, config, args)
        draw_dashboard(jobs)
        if all(j["status"] in TERMINAL_STATES for j in jobs):
            break

    # Write summary
    results: List[Tuple[str, bool]] = []
    for job in jobs:
        passed = job["status"] == STATUS_PASS
        results.append((str(job["test"]["id"]), passed))
    (run_root / "summary.txt").write_text(
        "\n".join(f"{name}\t{'PASS' if p else 'FAIL'}" for name, p in results) + "\n",
        encoding="utf-8",
    )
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
    if args.clean_results:
        artifact_root = Path(args.artifact_dir or config.get("artifact_root", "regression_results"))
        if not artifact_root.is_absolute():
            artifact_root = project_root / artifact_root
        if artifact_root.exists():
            import shutil
            shutil.rmtree(artifact_root)
            print(f"Removed {artifact_root}")
        else:
            print(f"No results directory to clean ({artifact_root})")
        return 0
    tests = discover_all_tests(contexts)

    if args.list_tests:
        list_tests(tests)
        return 0
    if args.recheck:
        if args.mode in ("serial_then_mpi", "mpi_then_serial"):
            raise ThunderError("--recheck cannot be combined with --mode serial_then_mpi / mpi_then_serial")
        selected = selected_tests(tests, args, config)
        if not selected:
            raise ThunderError("No tests selected")
        artifact_root = Path(args.artifact_dir or config.get("artifact_root", "regression_results"))
        if not artifact_root.is_absolute():
            artifact_root = project_root / artifact_root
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

    artifact_root = Path(args.artifact_dir or config.get("artifact_root", "regression_results"))
    if not artifact_root.is_absolute():
        artifact_root = project_root / artifact_root
    run_root = artifact_root / time.strftime("%Y%m%d_%H%M%S")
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

    if not use_sequential and len(phases) > 1:
        # Concurrent multi-phase: collect all tests and run in a single dashboard
        all_selected: List[Dict[str, Any]] = []
        seen_ids: set = set()
        for phase in phases:
            args.mode = phase
            for profile_dest in ("profile", "config"):
                if hasattr(args, profile_dest):
                    setattr(args, profile_dest, resolve_profile(phase))
            phase_tests = selected_tests(tests, args, config, strict_mode=False)
            for test in phase_tests:
                tid = str(test["id"])
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                test["_phase"] = phase
                test["_phase_profile"] = resolve_profile(phase)
                all_selected.append(test)
        if all_selected:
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
        for phase in phases:
            args.mode = phase
            for profile_dest in ("profile", "config"):
                if hasattr(args, profile_dest):
                    setattr(args, profile_dest, resolve_profile(phase))
            selected = selected_tests(
                tests, args, config, strict_mode=len(phases) == 1
            )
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
    if not phase_results:
        raise ThunderError("No tests selected")
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "summary.txt").write_text(
        "\n".join(
            f"{name}\t{'PASS' if passed else 'FAIL'}"
            for name, passed in phase_results
        ) + "\n",
        encoding="utf-8",
    )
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
    if success and not args.keep_artifacts and not args.dry_run:
        import shutil
        shutil.rmtree(run_root)
    return 0 if success else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ThunderError as error:
        print(f"THUNDER error: {error}", file=sys.stderr)
        raise SystemExit(2)
