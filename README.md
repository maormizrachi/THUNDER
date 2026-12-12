# THUNDER

THUNDER is the **Test Harness for Unified Numerical Development, Evaluation,
and Regression**. It is a small, dependency-free regression runner intended
to be embedded into numerical simulation projects as a submodule.

## How THUNDER is organized

THUNDER has two interfaces:

1. **Programmer side** — project configuration and test metadata describe what
   exists, how it is built, how it runs, and how it is checked.
2. **User side** — `run_all.sh` exposes a consistent command-line interface
   for discovering, selecting, building, running, and rechecking tests.

The runner is repository-neutral. Project-specific differences belong in
`config.json`; benchmark-specific differences belong in each test's
`REGRESSION_INFO`.

## Programmer side

### 1. Add THUNDER to a project

THUNDER is normally added as a submodule:

```bash
git submodule add git@github.com:maormizrachi/THUNDER.git regression_tests/THUNDER
```

Keep a small project wrapper at `regression_tests/run_all.sh`. The wrapper
selects the project configuration and forwards all user arguments:

```bash
#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${ROOT}/regression_tests/THUNDER/run_all.sh" \
  --thunder-config "${ROOT}/regression_tests/config.json" "$@"
```

### 2. Configure the project

`config.json` tells THUNDER how this project differs from another project.
It defines:

- `project_root`: the project directory relative to `config.json`;
- `discovery.test_roots`: directories to scan for tests;
- `discovery.metadata`: normally `REGRESSION_INFO`;
- `build` or provider-specific `builds`: grouped CMake builds or per-test
  commands;
- `run` or provider-specific `runs`: direct/SLURM defaults and binary
  environment variables;
- `checks`: project check-library locations;
- `subprojects`: optional project-relative `config.json` files to load
  recursively;
- `test_categories`: optional allowed `CATEGORY` values; when configured,
  every discovered test must declare exactly one allowed category;
- `options`: project-specific command-line options and their CMake mappings;
- `environment`: variables exported to test commands.

For example:

```json
{
  "schema_version": 1,
  "project_root": "..",
  "test_categories": ["physics", "code_correctness"],
  "discovery": {
    "metadata": "REGRESSION_INFO",
    "test_roots": [
      {"path": "regression_tests/cases", "namespace": "rich"},
      {"path": "source/monte/examples", "namespace": "storm"}
    ]
  },
  "options": [
    {
      "flags": ["--build-type"],
      "dest": "build_type",
      "type": "enum",
      "choices": ["Release", "Debug"],
      "default": "Release",
      "help": "CMake build type",
      "cmake": {"CMAKE_BUILD_TYPE": "{value}"}
    }
  ]
}
```

Configured options automatically appear in `--help`. A CMake mapping can be
fixed, such as `"PROJECT_WITH_MPI": "ON"`, or value-based, such as
`"CMAKE_BUILD_TYPE": "{value}"`.

### Subproject integration

A parent project can include another project's THUNDER configuration instead
of copying its test roots, build commands, run settings, or check libraries:

```json
{
  "subprojects": [
    {
      "name": "storm",
      "config": "source/monte/regression_tests/config.json"
    }
  ]
}
```

THUNDER loads subprojects recursively. Each subproject keeps its own project
root, `REGRESSION_INFO` roots, build configuration, run mode, environment,
and checks. The parent runner shares the selected mode, command-line options,
artifact root, and final summary. Test IDs are namespaced only when two
subprojects expose the same local ID.

### 3. Add a test

No central test registry is needed. A directory is automatically a test when
it contains the configured metadata file:

```text
examples/
└── smoke/
    ├── REGRESSION_INFO
    └── main.cpp
```

`REGRESSION_INFO` is safe `KEY=value` data. THUNDER parses it; it never
sources the file as shell code:

```bash
TAGS="serial"
CATEGORY="physics"
BUILD_TARGET="smoke"
RUN_COMMAND="${THUNDER_BIN}"
TIMEOUT=60
CHECK_FUNCTION="check_smoke"
```

The test ID defaults to the directory-relative name. If two configured roots
contain the same ID, THUNDER adds the root namespace, for example
`rich/marshak_wave_1` and `storm/marshak_wave_1`.

Useful metadata fields include:

| Field | Purpose |
| --- | --- |
| `TAGS` | `serial`, `mpi`, or project-defined tags |
| `DUAL_MODE` | `1` discovers MPI `<id>` and serial `<id>_serial` entries from one directory; serial defaults to target `<build_target>_serial` and one task |
| `CATEGORY` | One value from configured `test_categories`; required when that list is present |
| `TEST_ID` | Optional explicit ID |
| `BUILD_TARGET` | Target for a grouped build |
| `BINARY` | Path to the executable when it is built by a shared target |
| `BUILD_TEST_NAME` | Source/name for a per-test build |
| `BUILD_ARGS` | Additional build arguments |
| `RUN_COMMAND` | Command executed from the test source/input directory |
| `RUN_ARGS` | Additional arguments; JSON arrays are supported |
| `RUN_MODE` | `direct` or `slurm` |
| `RUN_DIR_REL` | Optional project-relative execution directory |
| `TIMEOUT` | Runtime limit in seconds |
| `MPI_NP` / `SLURM_NTASKS` | Requested MPI ranks |
| `SLURM_PARTITION` | SLURM partition |
| `SLURM_NODES` | Requested nodes |
| `SLURM_MEM_PER_CPU` | Requested memory per CPU |
| `THREADS_PER_RANK` | Threads of each rank: `--cpus-per-task`, `OMP_NUM_THREADS`, and the binding setting of the job's MPI, as with `--use-threads` (SLURM runs; takes precedence over `--use-threads`) |
| `CHECK_FUNCTION` | Function from the configured check library |
| `DEPENDS_ON` | Space-separated prerequisite test IDs |
| `SKIP_BUILD` | Set to `YES` for run/check-only aggregate tests |

Mode-specific fields such as `RUN_COMMAND_SERIAL`, `RUN_COMMAND_MPI`,
`RUN_MODE_SERIAL`, and `SLURM_NTASKS_MPI` can describe one test's serial and
MPI variants without duplicating its directory or source.

THUNDER executes from the test directory so relative scripts and reference data
remain available. Tests can write directly to `THUNDER_ARTIFACT_DIR`; THUNDER
also collects files created or modified in the test directory during the run.
Checks always receive the artifact directory. `THUNDER_RUN_ROOT` names its
timestamped parent directory.

### 4. Provide checks

Checks remain project-owned. A configured `CHECK_FUNCTION` is called with:

```text
check_function run_directory start_epoch stdout_log stderr_log
```

It returns zero for success and sets `REGRESSION_CHECK_MSG` to a human-readable
result. Reference data, numerical tolerances, and plotting scripts stay next
to the project or benchmark; THUNDER only invokes the check.

## User side

Run the project wrapper from the project root:

```bash
./regression_tests/run_all.sh --list-tests
./regression_tests/run_all.sh --mode serial
./regression_tests/run_all.sh --with-mpi
./regression_tests/run_all.sh --test smoke
./regression_tests/run_all.sh --rerun-failed
./regression_tests/run_all.sh --rerun-failed 20260809_104554
```

The same commands work directly with the package:

```bash
./regression_tests/THUNDER/run_all.sh \
  --thunder-config regression_tests/config.json --list-tests
```

### Common options

| Option | Effect |
| --- | --- |
| `--list-tests` | Discover and print tests without building or running |
| `--test ID` | Select one test; repeatable. Without `--mode`, serial and MPI tests are both eligible |
| `--mode serial\|mpi\|all\|serial_then_mpi` | Filter tests; `serial_then_mpi` completes the serial phase before submitting MPI tests |
| `--category NAME` | Filter by `CATEGORY`; available when `test_categories` is configured |
| `--nproc N` | Build with `N` parallel jobs |
| `--dry-run` | Print configure, build, and run commands without executing |
| `--local` | Run SLURM-configured tests directly |
| `--partition NAME` | Override the SLURM partition |
| `--use-threads` | For tests sized by `SLURM_MEM_PER_CPU`, give each rank the cores its node's memory leaves idle (cores per node / ranks per node, and no more than a socket's share when ranks share sockets) as threads: `--cpus-per-task`, `OMP_NUM_THREADS`, and the binding setting of the job's MPI (detected from `mpirun --version`: Open MPI 4/5, Intel MPI, MPICH) so that `mpirun` gives each rank its cores |
| `--verbose` | Print additional command information |
| `--keep-artifacts` | Keep successful run artifacts |
| `--artifact-dir PATH` | Override the artifact root |
| `--recheck` | Run checks against the latest saved artifact |
| `--rerun-failed [CAMPAIGN]` | Rerun non-passing or incomplete tests from the latest campaign, or from a timestamp/path |
| `--clean-results` | Remove the configured artifact directory |

Project options, such as `--with-mpi`, `--no-ibv`, `--build-type`, or a
project compiler profile, are declared in `config.json` and appear in the
generated help output.

`--rerun-failed` intersects the previous campaign with the current `--mode`,
`--category`, and `--test` filters. Tests with `Check result: PASS` are skipped;
build failures, runtime failures, check failures, and planned tests with no
completed artifact are rerun. A passed prerequisite is still included when a
failed test declares it in `DEPENDS_ON`. New campaigns record their full plan
before execution so an interrupted batch remains resumable. Older campaigns
without a plan can rerun the non-passing artifacts they contain.

### What happens during a run

1. THUNDER reads `config.json`.
2. It recursively discovers every configured directory containing
   `REGRESSION_INFO`.
3. It validates configured categories, then filters the discovered tests by
   `--mode`, `--category`, and `--test`.
4. For SLURM tests, it submits build and run jobs and executes from the test
   directory.
5. It collects generated outputs into the result artifact.
6. After the job completes, THUNDER invokes the configured check function and
   writes the result.
7. It writes logs, exit codes, check results, and a summary below
   `regression_results/<timestamp>/`.

This keeps compilation and test execution off login/gate nodes. `--local` is
an explicit development override that performs the build and run locally.
`--list-tests` and `--dry-run` do not submit jobs.

Use `--dry-run` first when adding or changing a test. It exposes the exact
resolved CMake, build, run, and SLURM commands without changing build or test
state.

Dual-mode benchmarks run in their separate artifact directories, so concurrent serial and MPI runs cannot overwrite outputs. Keep reference inputs in the shared source directory and resolve them explicitly (for example with a compiled source path). Use `RUN_ARGS` with the configured mode-specific default launchers, or supply `RUN_COMMAND_SERIAL` and `RUN_COMMAND_MPI`. Metadata ending in `_SERIAL` or `_MPI` overrides the corresponding field during discovery, including `BUILD_TARGET`, `BINARY`, and `CHECK_FUNCTION`. CMake or the project build system must provide both targets. `--test <id> --mode all` runs both discovered entries; `--mode serial` and `--mode mpi` select the respective entries.
