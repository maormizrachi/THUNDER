# THUNDER

THUNDER is the **Test Harness for Unified Numerical Development, Evaluation,
and Regression**. It is a small, dependency-free regression runner intended
to be embedded into numerical simulation projects as a submodule.

## Quick start

Create a project configuration and a test directory:

```text
my-project/
├── config.json
└── examples/
    └── smoke/
        ├── REGRESSION_INFO
        └── smoke.py
```

`config.json`:

```json
{
  "schema_version": 1,
  "project_root": ".",
  "discovery": {
    "test_roots": ["examples"],
    "metadata": "REGRESSION_INFO"
  },
  "build": {
    "mode": "grouped",
    "build_dir": "build_regression",
    "configure_command": ["cmake", "-S", "{project_root}", "-B", "{build_dir}"],
    "build_command": ["cmake", "--build", "{build_dir}", "-j", "{nproc}"],
    "binary": "{build_dir}/examples/{build_target}"
  },
  "run": {
    "default_command": "{binary}",
    "binary_environment": "THUNDER_BIN"
  },
  "options": [
    {
      "flags": ["--with-mpi"],
      "dest": "with_mpi",
      "type": "bool",
      "help": "Build MPI-enabled tests",
      "cmake": {"PROJECT_WITH_MPI": "ON"}
    }
  ]
}
```

`examples/smoke/REGRESSION_INFO`:

```bash
TAGS="serial"
CHECK_FUNCTION="check_smoke"
TIMEOUT=30
```

The metadata file is parsed as safe `KEY=value` data; it is never sourced as
shell code. Every directory below a configured `test_roots` entry containing
the configured metadata filename is automatically considered a test.

Run:

```bash
./THUNDER/run_all.sh --config config.json --list-tests
./THUNDER/run_all.sh --config config.json --test smoke
./THUNDER/run_all.sh --config config.json --dry-run
```

## Project integration

Projects normally keep only a small wrapper:

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/regression_tests/THUNDER/thunder.py" \
  --config "$ROOT/regression_tests/config.json" "$@"
```

The project `config.json` describes project-specific source/build layouts,
test roots, checks, CMake options, executable lookup, and environment setup.
The common runner owns discovery, filtering, build execution, direct/SLURM
execution, artifacts, summaries, and recheck.

## `REGRESSION_INFO`

The following fields are understood by the common runner:

| Field | Meaning |
| --- | --- |
| `TAGS` | Space-separated `serial`, `mpi`, or project-defined tags |
| `TEST_ID` | Optional explicit ID; otherwise directory-relative name |
| `BUILD_TARGET` | Grouped-build target name |
| `BUILD_TEST_NAME` | Per-test build source/name |
| `BUILD_ARGS` | Additional per-test build arguments |
| `RUN_COMMAND` | Shell command executed from the test directory |
| `RUN_ARGS` | Additional safely split run arguments |
| `RUN_MODE` | `direct` or `slurm` |
| `TIMEOUT` | Runtime timeout in seconds |
| `MPI_NP` / `SLURM_NTASKS` | Requested MPI ranks |
| `SLURM_PARTITION` | Per-test partition |
| `SLURM_NODES` | Per-test node count |
| `SLURM_MEM_PER_CPU` | Per-test memory request |
| `CHECK_FUNCTION` | Function in the configured check library |

List and-valued fields may use JSON arrays, for example
`RUN_ARGS=["--small", "10"]`.

## Configuration options and CMake

Options declared in `config.json` are added to `--help` automatically. An
option can map directly to CMake:

```json
{
  "flags": ["--build-type"],
  "dest": "build_type",
  "type": "enum",
  "choices": ["Release", "Debug"],
  "default": "Release",
  "cmake": {"CMAKE_BUILD_TYPE": "{value}"}
}
```

Use `--dry-run` to print the resolved configure, build, and run commands.

