#!/usr/bin/env python3

import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

import thunder


class DiscoveryTests(unittest.TestCase):
    def test_dual_mode_shares_sources_but_separates_targets_and_outputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = root / "examples" / "densmore2012"
            example.mkdir(parents=True)
            (example / "REGRESSION_INFO").write_text(
                'TAGS="mpi"\nDUAL_MODE=1\nMPI_NP=4\n'
                'CHECK_FUNCTION="check_mpi"\n'
                'CHECK_FUNCTION_SERIAL="check_serial"\n'
                'RUN_ARGS=["--example"]\n'
            )
            tests = thunder.discover_tests(
                {"discovery": {"test_roots": ["examples"]}}, root
            )
            self.assertEqual([t["id"] for t in tests],
                             ["densmore2012", "densmore2012_serial"])
            mpi, serial = tests
            self.assertEqual(mpi["directory"], serial["directory"])
            self.assertEqual(serial["info"]["BUILD_TARGET"], "densmore2012_serial")
            self.assertEqual(serial["info"]["MPI_NP"], "1")
            self.assertEqual(serial["info"]["SLURM_NTASKS"], "1")
            self.assertEqual(serial["info"]["CHECK_FUNCTION"], "check_serial")
            self.assertEqual(mpi["info"]["CHECK_FUNCTION"], "check_mpi")
            self.assertTrue(thunder.test_matches_mode(serial, "serial"))
            self.assertFalse(thunder.test_matches_mode(serial, "mpi"))
            self.assertTrue(thunder.test_matches_mode(mpi, "mpi"))
            args = SimpleNamespace(mode="all", test=["densmore2012"], category=None)
            self.assertEqual(thunder.selected_tests(tests, args, {}), tests)
            args.mode = "serial"
            self.assertEqual(thunder.selected_tests(tests, args, {}), [serial])
            run = {"default_command": "{binary}",
                   "default_commands": {"mpi": "mpirun -np 4 {binary}"}}
            self.assertEqual(thunder.run_command_value(serial["info"], run, "serial"),
                             "{binary}")
            paths = [thunder.test_run_directory(root, t, root / "results" / t["id"])
                     for t in tests]
            self.assertNotEqual(*paths)
            self.assertEqual(paths[1], root / "results" / "densmore2012_serial")
            paths[1].mkdir(parents=True)
            output = paths[1] / "profile.txt"
            output.write_text("saved result\n")
            marker = paths[1] / ".start"
            marker.touch()
            subprocess.run(["bash", "-c", thunder.shell_collect_outputs(
                paths[1], paths[1], marker)], check=True)
            self.assertEqual(output.read_text(), "saved result\n")
            self.assertFalse(marker.exists())
            # Rechecking must never import another run's source-cwd output.
            with mock.patch.object(thunder, "info_epoch") as epoch:
                thunder.collect_generated_outputs(root, serial, paths[1])
                epoch.assert_not_called()

    def test_subproject_configs_are_loaded_recursively(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            child = root / "child"
            child.mkdir()
            (child / "config.json").write_text(
                json.dumps({
                    "schema_version": 1,
                    "project_root": ".",
                    "discovery": {"test_roots": ["examples"]},
                    "build": {
                        "mode": "grouped",
                        "configure_command": ["true"],
                    },
                }),
                encoding="utf-8",
            )
            contexts = thunder.load_contexts(
                {
                    "schema_version": 1,
                    "project_root": ".",
                    "discovery": {"test_roots": ["examples"]},
                    "build": {
                        "mode": "grouped",
                        "configure_command": ["true"],
                    },
                    "subprojects": [{"name": "child", "config": "child/config.json"}],
                },
                root / "config.json",
            )
            self.assertEqual([context["name"] for context in contexts], ["root", "child"])

    def test_regression_info_is_automatically_discovered(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            test_directory = root / "examples" / "nested" / "smoke"
            test_directory.mkdir(parents=True)
            (test_directory / "REGRESSION_INFO").write_text(
                'TAGS="serial"\nCHECK_FUNCTION="check_smoke"\n',
                encoding="utf-8",
            )
            tests = thunder.discover_tests(
                {
                    "discovery": {
                        "metadata": "REGRESSION_INFO",
                        "test_roots": ["examples"],
                    }
                },
                root,
            )
            self.assertEqual(len(tests), 1)
            self.assertEqual(tests[0]["id"], "nested/smoke")
            self.assertEqual(tests[0]["info"]["TAGS"], "serial")

    def test_duplicate_ids_are_namespaced(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for directory in (root / "rich" / "same", root / "storm" / "same"):
                directory.mkdir(parents=True)
                (directory / "REGRESSION_INFO").write_text(
                    "TAGS=serial\n",
                    encoding="utf-8",
                )
            tests = thunder.discover_tests(
                {
                    "discovery": {
                        "metadata": "REGRESSION_INFO",
                        "test_roots": [
                            {"path": "rich", "namespace": "rich"},
                            {"path": "storm", "namespace": "storm"},
                        ],
                    }
                },
                root,
            )
            self.assertEqual(sorted(test["id"] for test in tests), ["rich/same", "storm/same"])


class ParsingTests(unittest.TestCase):
    def test_json_arrays_are_supported_in_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "REGRESSION_INFO"
            path.write_text('RUN_ARGS=["--small", "10"]\n', encoding="utf-8")
            values = thunder.parse_regression_info(path)
            self.assertEqual(values["RUN_ARGS"], ["--small", "10"])


class SlurmMemoryTests(unittest.TestCase):
    def test_compute_tasks_per_node_uses_eligible_scontrol_nodes(self):
        partition_result = SimpleNamespace(
            returncode=0,
            stdout="PartitionName=socket Default=NO Nodes=d26g[1-2]\n",
            stderr="",
        )
        node_result = SimpleNamespace(
            returncode=0,
            stdout=(
                "NodeName=d26g1 RealMemory=1 State=IDLE Partitions=socket\n"
                "NodeName=d26g2 RealMemory=63645 State=IDLE Partitions=socket\n"
            ),
            stderr="",
        )
        with mock.patch.object(
            thunder.subprocess, "run", side_effect=[partition_result, node_result]
        ) as run_mock:
            result = thunder.compute_tasks_per_node("20G", "socket")

        self.assertEqual(result, (3, 1, 63645, 1))
        self.assertEqual(
            run_mock.call_args_list,
            [
                mock.call(
                    ["scontrol", "show", "partition", "socket", "--oneliner"],
                    capture_output=True,
                    text=True,
                ),
                mock.call(
                    ["scontrol", "show", "node", "d26g[1-2]", "--oneliner"],
                    capture_output=True,
                    text=True,
                ),
            ],
        )

    def test_compute_tasks_per_node_uses_default_partition(self):
        partition_result = SimpleNamespace(
            returncode=0,
            stdout=(
                "PartitionName=core Default=YES Nodes=d26g[1-2]\n"
                "PartitionName=socket Default=NO Nodes=d26g[1-2]\n"
            ),
            stderr="",
        )
        node_result = SimpleNamespace(
            returncode=0,
            stdout="NodeName=d26g1 RealMemory=63645 State=IDLE Partitions=core,socket\n",
            stderr="",
        )
        with mock.patch.object(
            thunder.subprocess, "run", side_effect=[partition_result, node_result]
        ):
            result = thunder.compute_tasks_per_node("10G", None)

        self.assertEqual(result, (6, 63645, 63645, 1))

    def test_compute_tasks_per_node_honors_excluded_nodes(self):
        partition_result = SimpleNamespace(
            returncode=0,
            stdout="PartitionName=socket Default=NO Nodes=d26g[1-2]\n",
            stderr="",
        )
        node_result = SimpleNamespace(
            returncode=0,
            stdout=(
                "NodeName=d26g1 RealMemory=32768 State=IDLE Partitions=socket\n"
                "NodeName=d26g2 RealMemory=63645 State=IDLE Partitions=socket\n"
            ),
            stderr="",
        )
        excluded_result = SimpleNamespace(
            returncode=0,
            stdout="NodeName=d26g1 RealMemory=32768 State=IDLE Partitions=socket\n",
            stderr="",
        )
        with mock.patch.object(
            thunder.subprocess,
            "run",
            side_effect=[partition_result, node_result, excluded_result],
        ):
            result = thunder.compute_tasks_per_node("20G", "socket", "d26g1")

        self.assertEqual(result, (3, 63645, 63645, 1))

    def test_compute_tasks_per_node_returns_zero_when_no_node_is_eligible(self):
        partition_result = SimpleNamespace(
            returncode=0,
            stdout="PartitionName=socket Default=NO Nodes=d26g1\n",
            stderr="",
        )
        node_result = SimpleNamespace(
            returncode=0,
            stdout="NodeName=d26g1 RealMemory=1024 State=IDLE Partitions=socket\n",
            stderr="",
        )
        with mock.patch.object(
            thunder.subprocess, "run", side_effect=[partition_result, node_result]
        ):
            result = thunder.compute_tasks_per_node("20G", "socket")

        self.assertEqual(result, (0, 1024, 1024, 0))

    def test_compute_tasks_per_node_gives_each_task_the_idle_cores(self):
        partition_result = SimpleNamespace(
            returncode=0,
            stdout="PartitionName=socket Default=NO Nodes=d26g[1-2]\n",
            stderr="",
        )
        node_result = SimpleNamespace(
            returncode=0,
            stdout=(
                "NodeName=d26g1 CPUTot=16 RealMemory=63645 ThreadsPerCore=1 Partitions=socket\n"
                "NodeName=d26g2 CPUTot=32 RealMemory=63645 ThreadsPerCore=2 Partitions=socket\n"
            ),
            stderr="",
        )
        with mock.patch.object(
            thunder.subprocess, "run", side_effect=[partition_result, node_result]
        ):
            result = thunder.compute_tasks_per_node("15G", "socket")

        self.assertEqual(result, (4, 63645, 63645, 4))

    def test_compute_tasks_per_node_keeps_threads_within_a_socket(self):
        partition_result = SimpleNamespace(
            returncode=0,
            stdout="PartitionName=socket Default=NO Nodes=d26g1\n",
            stderr="",
        )
        node_result = SimpleNamespace(
            returncode=0,
            stdout="NodeName=d26g1 CPUTot=16 Sockets=2 RealMemory=63645 ThreadsPerCore=1 Partitions=socket\n",
            stderr="",
        )
        with mock.patch.object(
            thunder.subprocess, "run", side_effect=[partition_result, node_result]
        ):
            result = thunder.compute_tasks_per_node("20G", "socket")

        # 3 ranks per node: 16 // 3 = 5 cores each, but two ranks share an 8-core socket, so 4
        self.assertEqual(result, (3, 63645, 63645, 4))

    def test_one_rank_per_node_may_span_both_sockets(self):
        node = thunder.SlurmNode(63645, 16, 2)
        self.assertEqual(node.cores_per_task(1), 16)
        self.assertEqual(node.cores_per_task(2), 8)
        self.assertEqual(node.cores_per_task(4), 4)

    def test_node_memory_range_uses_one_value_when_uniform(self):
        self.assertEqual(thunder.format_node_memory_range(63645, 63645), "63645 MiB")

    def test_node_memory_range_uses_minimum_and_maximum_when_mixed(self):
        self.assertEqual(thunder.format_node_memory_range(1, 63645), "1-63645 MiB")


class CategoryTests(unittest.TestCase):
    @staticmethod
    def config(categories=None):
        config = {
            "schema_version": 1,
            "project_root": ".",
            "discovery": {"test_roots": ["examples"]},
            "build": {"mode": "grouped", "configure_command": ["true"]},
        }
        if categories is not None:
            config["test_categories"] = categories
        return config

    @staticmethod
    def make_test(test_id, category=None, tags="mpi", dependencies=""):
        info = {"TEST_ID": test_id, "TAGS": tags, "DEPENDS_ON": dependencies}
        if category is not None:
            info["CATEGORY"] = category
        return {
            "id": test_id,
            "info": info,
            "directory": Path("/tmp") / test_id,
            "metadata": Path("/tmp") / test_id / "REGRESSION_INFO",
        }

    def test_configured_categories_must_be_nonempty_and_unique(self):
        config_path = Path("/tmp/config.json")
        for categories in ([], ["physics", "physics"], ["physics", ""]):
            with self.subTest(categories=categories):
                with self.assertRaises(thunder.ThunderError):
                    thunder.validate_config(self.config(categories), config_path)

    def test_missing_and_unknown_categories_are_rejected(self):
        config = self.config(["physics", "code_correctness"])
        with self.assertRaisesRegex(thunder.ThunderError, "missing CATEGORY"):
            thunder.validate_test_categories([self.make_test("missing")], config)
        with self.assertRaisesRegex(thunder.ThunderError, "invalid CATEGORY 'other'"):
            thunder.validate_test_categories([self.make_test("unknown", "other")], config)

    def test_configs_without_categories_remain_backward_compatible(self):
        thunder.validate_test_categories([self.make_test("legacy")], self.config())

    def test_category_and_mode_filters_are_intersected(self):
        tests = [
            self.make_test("physics_mpi", "physics"),
            self.make_test("physics_serial", "physics", tags="serial"),
            self.make_test("code_mpi", "code_correctness"),
        ]
        args = SimpleNamespace(mode="mpi", test=None, category="physics")
        selected = thunder.selected_tests(tests, args, self.config())
        self.assertEqual([test["id"] for test in selected], ["physics_mpi"])

    def test_cross_category_dependencies_are_included(self):
        prerequisite = self.make_test("prerequisite", "code_correctness")
        physics = self.make_test("physics", "physics", dependencies="prerequisite")
        args = SimpleNamespace(mode="mpi", test=None, category="physics")
        selected = thunder.selected_tests([prerequisite, physics], args, self.config())
        self.assertCountEqual(
            [test["id"] for test in selected], ["prerequisite", "physics"]
        )

    def test_list_output_appends_category(self):
        test = self.make_test("physics", "physics")
        with mock.patch("builtins.print") as print_mock:
            thunder.list_tests([test])
        print_mock.assert_called_once_with(
            "physics\tmpi\t/tmp/physics\t/tmp/physics/REGRESSION_INFO\tphysics"
        )


class TestModeInferenceTests(unittest.TestCase):
    def test_explicit_test_without_mode_searches_all_modes(self):
        args = SimpleNamespace(mode="serial", test=["mpi_test"])
        thunder.infer_mode_for_explicit_tests(args, ["--test", "mpi_test"])
        self.assertEqual(args.mode, "all")

    def test_explicit_mode_still_constrains_test_selection(self):
        for command_line in (
            ["--mode", "serial", "--test", "mpi_test"],
            ["--mode=serial", "--test", "mpi_test"],
        ):
            with self.subTest(command_line=command_line):
                args = SimpleNamespace(mode="serial", test=["mpi_test"])
                thunder.infer_mode_for_explicit_tests(args, command_line)
                self.assertEqual(args.mode, "serial")

    def test_default_mode_is_unchanged_without_explicit_tests(self):
        args = SimpleNamespace(mode="serial", test=None)
        thunder.infer_mode_for_explicit_tests(args, [])
        self.assertEqual(args.mode, "serial")


class RunCommandTests(unittest.TestCase):
    def test_mode_default_and_test_override(self):
        run = {
            "default_command": "{binary}",
            "default_commands": {
                "mpi": 'mpirun -np ${SLURM_NTASKS} "{binary}"',
            },
        }
        self.assertEqual(thunder.run_command_value({}, run, "serial"), "{binary}")
        self.assertEqual(
            thunder.run_command_value({}, run, "mpi"),
            'mpirun -np ${SLURM_NTASKS} "{binary}"',
        )
        self.assertEqual(
            thunder.run_command_value({"RUN_COMMAND": "custom"}, run, "mpi"),
            "custom",
        )


class DependencyTests(unittest.TestCase):
    @staticmethod
    def make_test(test_id, dependencies=""):
        return {
            "id": test_id,
            "info": {"TEST_ID": test_id, "TAGS": "mpi", "DEPENDS_ON": dependencies},
        }

    def test_dependencies_are_added_and_topologically_ordered(self):
        child = self.make_test("child")
        aggregate = self.make_test("aggregate", "child")
        expanded = thunder.expand_test_dependencies([child, aggregate], [aggregate], "mpi")
        ordered = thunder.ordered_tests_by_dependencies(expanded)
        self.assertEqual([test["id"] for test in ordered], ["child", "aggregate"])

    def test_missing_dependency_is_rejected(self):
        aggregate = self.make_test("aggregate", "missing")
        with self.assertRaisesRegex(thunder.ThunderError, "Unknown test dependency"):
            thunder.expand_test_dependencies([aggregate], [aggregate], "mpi")

    def test_dependency_cycle_is_rejected(self):
        first = self.make_test("first", "second")
        second = self.make_test("second", "first")
        with self.assertRaisesRegex(thunder.ThunderError, "Dependency cycle"):
            thunder.expand_test_dependencies([first, second], [first], "mpi")

    def test_dependency_outcome_propagates_failure(self):
        aggregate = self.make_test("aggregate", "first second")
        self.assertEqual(
            thunder.dependency_outcome(
                aggregate,
                {"first": thunder.STATUS_PASS, "second": thunder.STATUS_FAIL},
            ),
            ("blocked", ["second"]),
        )
        self.assertEqual(
            thunder.dependency_outcome(
                aggregate,
                {"first": thunder.STATUS_PASS, "second": thunder.STATUS_PASS},
            ),
            ("ready", []),
        )


class RerunFailedTests(unittest.TestCase):
    @staticmethod
    def make_test(test_id, dependencies="", legacy_id=None):
        info = {"TEST_ID": test_id, "TAGS": "mpi", "DEPENDS_ON": dependencies}
        if legacy_id is not None:
            info["LEGACY_TEST_ID"] = legacy_id
        return {"id": test_id, "info": info}

    @staticmethod
    def write_run_info(campaign, test_id, mode, check_result=None, phase=None):
        artifact = campaign / test_id if phase is None else campaign / phase / test_id
        artifact.mkdir(parents=True)
        lines = [f"Test name: {test_id}", f"Mode: {mode}"]
        if check_result is not None:
            lines.append(f"Check result: {check_result}")
        (artifact / thunder.RUN_INFO_FILENAME).write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def test_cli_accepts_latest_or_named_campaign(self):
        parser = thunder.build_parser({"defaults": {"mode": "all"}}, Path("config.json"))
        self.assertEqual(parser.parse_args(["--rerun-failed"]).rerun_failed, "latest")
        self.assertEqual(
            parser.parse_args(["--rerun-failed", "20260809_104554"]).rerun_failed,
            "20260809_104554",
        )

    def test_campaign_results_include_failed_and_planned_missing_tests(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            campaign = Path(temporary_directory)
            passed = self.make_test("passed")
            failed = self.make_test("failed")
            incomplete = self.make_test("incomplete")
            thunder.write_campaign_plan(
                campaign,
                [("mpi", passed), ("serial", failed), ("mpi", incomplete)],
            )
            self.write_run_info(campaign, "passed", "mpi", "PASS")
            self.write_run_info(campaign, "failed", "serial", "FAIL", phase="serial")

            self.assertEqual(
                thunder.load_campaign_results(campaign),
                {
                    ("mpi", "passed"): True,
                    ("serial", "failed"): False,
                    ("mpi", "incomplete"): False,
                },
            )

    def test_passed_dependencies_are_restored_for_failed_tests(self):
        dependency = self.make_test("dependency")
        failed = self.make_test("failed", dependencies="dependency")
        unrelated = self.make_test("unrelated")
        tests = [dependency, failed, unrelated]
        results = {
            ("mpi", "dependency"): True,
            ("mpi", "failed"): False,
            ("mpi", "unrelated"): True,
        }

        rerun, observed, passed, non_passing = thunder.filter_rerun_failed_tests(
            tests, tests, "mpi", results
        )

        self.assertCountEqual([test["id"] for test in rerun], ["dependency", "failed"])
        self.assertEqual(observed, {"dependency", "failed", "unrelated"})
        self.assertEqual(passed, {"dependency", "unrelated"})
        self.assertEqual(non_passing, {"failed"})

    def test_legacy_test_id_matches_previous_campaign(self):
        renamed = self.make_test("new_name", legacy_id="old_name")
        rerun, observed, _, non_passing = thunder.filter_rerun_failed_tests(
            [renamed], [renamed], "mpi", {("mpi", "old_name"): False}
        )
        self.assertEqual([test["id"] for test in rerun], ["new_name"])
        self.assertEqual(observed, {"new_name"})
        self.assertEqual(non_passing, {"new_name"})

    def test_latest_campaign_ignores_newer_empty_directories(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact_root = Path(temporary_directory)
            campaign = artifact_root / "20260809_100000"
            thunder.write_campaign_plan(campaign, [("mpi", self.make_test("failed"))])
            (artifact_root / "20260809_110000").mkdir()
            self.assertEqual(thunder.latest_campaign(artifact_root), campaign)

    def test_malformed_campaign_plan_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            campaign = Path(temporary_directory)
            (campaign / thunder.CAMPAIGN_PLAN_FILENAME).write_text("[]\n", encoding="utf-8")
            with self.assertRaisesRegex(thunder.ThunderError, "Invalid campaign plan"):
                thunder.load_campaign_results(campaign)

    def test_new_run_root_avoids_timestamp_collisions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact_root = Path(temporary_directory)
            with mock.patch.object(thunder.time, "strftime", return_value="20260809_120000"):
                (artifact_root / "20260809_120000").mkdir()
                (artifact_root / "20260809_120000_1").mkdir()
                self.assertEqual(
                    thunder.new_run_root(artifact_root),
                    artifact_root / "20260809_120000_2",
                )


class SlurmWaitTests(unittest.TestCase):
    def test_fast_build_and_run_advance_from_queued_to_checking(self):
        def fake_run(command, **_kwargs):
            if command[0] == "squeue":
                return SimpleNamespace(stdout="", stderr="", returncode=0)
            if command[0] == "sacct" and "--format=State" in command:
                return SimpleNamespace(stdout="COMPLETED\n", stderr="", returncode=0)
            raise AssertionError(f"unexpected command: {command}")

        job = {
            "status": thunder.STATUS_QUEUED,
            "build_job_id": "100_0",
            "run_job_id": "101",
        }
        with mock.patch.object(thunder.subprocess, "run", side_effect=fake_run):
            thunder.poll_job_states([job])

        self.assertEqual(job["status"], thunder.STATUS_CHECKING)

    def test_cancelled_job_with_zero_exit_code_is_failure(self):
        def fake_run(command, **_kwargs):
            if command[0] == "squeue":
                return SimpleNamespace(stdout="", stderr="", returncode=0)
            if command[0] == "sacct" and "--format=State" in command:
                return SimpleNamespace(stdout="CANCELLED by 0\n", stderr="", returncode=0)
            if command[0] == "sacct" and "--format=ExitCode" in command:
                return SimpleNamespace(stdout="0:0\n", stderr="", returncode=0)
            raise AssertionError(f"unexpected command: {command}")

        with mock.patch.object(thunder.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(thunder.time, "sleep"), \
             mock.patch.object(thunder, "unregister_job_id"):
            self.assertEqual(thunder.wait_for_job("123", "smoke", "Building"), 1)


class SlurmTimeLimitTests(unittest.TestCase):
    def test_metadata_time_limit_overrides_generic_mpi_default(self):
        info = {"TAGS": "mpi", "SLURM_TIME_LIMIT": "02:00:00"}
        self.assertEqual(
            thunder.test_timeout_seconds(info, "sedov_3d_mpi", "mpi"),
            2 * 60 * 60,
        )

    def test_mode_specific_day_time_limit_is_supported(self):
        info = {"TAGS": "mpi", "SLURM_TIME_LIMIT_MPI": "1-02:03:04"}
        self.assertEqual(
            thunder.test_timeout_seconds(info, "long_case", "mpi"),
            93784,
        )

    def test_timeout_seconds_remains_the_explicit_override(self):
        info = {
            "TAGS": "mpi",
            "TIMEOUT": "60",
            "SLURM_TIME_LIMIT": "02:00:00",
        }
        self.assertEqual(
            thunder.test_timeout_seconds(info, "short_case", "mpi"), 60
        )


class BuildFreeTests(unittest.TestCase):
    def test_prepare_slurm_commands_omits_build_and_binary_check(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            test_directory = root / "aggregate"
            artifact = root / "artifact"
            test_directory.mkdir()
            artifact.mkdir()
            test = {
                "id": "aggregate",
                "relative": "aggregate",
                "directory": test_directory,
                "metadata": test_directory / "REGRESSION_INFO",
                "provider": "rich",
                "info": {
                    "TEST_ID": "aggregate",
                    "TAGS": "mpi",
                    "SKIP_BUILD": "YES",
                    "RUN_COMMAND": "echo aggregate",
                    "SLURM_NTASKS": "1",
                    "EXCLUSIVE": "NO",
                    "TIMEOUT": "60",
                },
            }
            config = {
                "runs": {"rich": {"mode": "slurm", "tasks": 1}},
                "environment": {},
            }
            args = SimpleNamespace(
                mode="mpi",
                nproc=8,
                compile_jobs=8,
                partition=None,
                exclude="d25g65",
                project=None,
                config="gnuReleaseMPI",
            )
            result = thunder.prepare_slurm_commands(
                config, args, root, test, artifact, {"build_dir": "build"}
            )
            self.assertIsNotNone(result)
            build_job, run_job, _, _, _ = result
            self.assertEqual(build_job, [])
            self.assertIn(f"--chdir={test_directory}", run_job)
            self.assertIn("--exclude=d25g65", run_job)
            wrapped_run = run_job[run_job.index("--wrap") + 1]
            self.assertNotIn("test -x", wrapped_run)
            self.assertIn("echo aggregate", wrapped_run)


class UseThreadsTests(unittest.TestCase):
    def run_job(self, use_threads, **metadata):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            test_directory = root / "slab"
            artifact = root / "artifact"
            test_directory.mkdir()
            artifact.mkdir()
            test = {
                "id": "slab",
                "relative": "slab",
                "directory": test_directory,
                "metadata": test_directory / "REGRESSION_INFO",
                "provider": "rich",
                "info": {
                    "TEST_ID": "slab",
                    "TAGS": "mpi",
                    "SKIP_BUILD": "YES",
                    "RUN_COMMAND": "echo slab",
                    "SLURM_NTASKS": "8",
                    "SLURM_MEM_PER_CPU": "15G",
                    "TIMEOUT": "60",
                    **metadata,
                },
            }
            test["info"] = {key: value for key, value in test["info"].items() if value is not None}
            config = {"runs": {"rich": {"mode": "slurm", "tasks": 1}}, "environment": {}}
            args = SimpleNamespace(
                mode="mpi", nproc=8, compile_jobs=8, partition="socket", exclude=None,
                project=None, config="gnuReleaseMPI", use_threads=use_threads,
            )
            fit = thunder.NodeFit(4, 63645, 63645, 4)
            with mock.patch.object(thunder, "compute_tasks_per_node", return_value=fit):
                result = thunder.prepare_slurm_commands(
                    config, args, root, test, artifact, {"build_dir": "build"}
                )
            return result[1]

    def test_use_threads_gives_each_rank_the_idle_cores_and_splits_its_memory(self):
        run_job = self.run_job(True)
        self.assertIn("--ntasks-per-node=4", run_job)
        self.assertIn("--nodes=2", run_job)
        self.assertIn("--cpus-per-task=4", run_job)
        self.assertIn("--mem-per-cpu=3840M", run_job)
        wrapped = run_job[run_job.index("--wrap") + 1]
        self.assertIn("export OMP_NUM_THREADS=4", wrapped)
        self.assertIn(thunder.shell_thread_binding(4), wrapped)

    def test_without_use_threads_each_rank_has_one_cpu(self):
        run_job = self.run_job(False)
        self.assertIn("--ntasks-per-node=4", run_job)
        self.assertIn("--mem-per-cpu=15G", run_job)
        self.assertFalse(any(item.startswith("--cpus-per-task") for item in run_job))
        self.assertNotIn("OMP_NUM_THREADS", run_job[run_job.index("--wrap") + 1])
        self.assertNotIn("mpirun --version", run_job[run_job.index("--wrap") + 1])

    def test_threads_per_rank_gives_each_rank_that_many_cores(self):
        run_job = self.run_job(False, THREADS_PER_RANK="8", SLURM_MEM_PER_CPU=None)
        self.assertIn("--cpus-per-task=8", run_job)
        self.assertFalse(any(item.startswith("--mem-per-cpu") for item in run_job))
        wrapped = run_job[run_job.index("--wrap") + 1]
        self.assertIn("export OMP_NUM_THREADS=8", wrapped)
        self.assertIn(thunder.shell_thread_binding(8), wrapped)

    def test_threads_per_rank_takes_precedence_over_use_threads(self):
        run_job = self.run_job(True, THREADS_PER_RANK="2")
        self.assertIn("--cpus-per-task=2", run_job)
        self.assertIn("--mem-per-cpu=7680M", run_job)


class IsolatedBuildDirectoryTests(unittest.TestCase):
    def test_metadata_binary_can_reuse_a_shared_build_target(self):
        root = Path("/tmp/project")
        test = {
            "id": "densmore2012_mc_ddmc",
            "directory": root / "examples" / "densmore2012_mc_ddmc",
            "relative": "densmore2012_mc_ddmc",
            "metadata": root / "examples" / "densmore2012_mc_ddmc" / "REGRESSION_INFO",
            "info": {
                "BUILD_TARGET": "densmore2012_mc",
                "BINARY": "{project_root}/examples/densmore2012_mc/densmore2012_mc",
            },
        }
        build = {
            "mode": "grouped",
            "build_dir": "build",
            "configure_command": ["cmake", "-B", "{build_dir}"],
            "build_command": ["cmake", "--build", "{build_dir}"],
        }
        args = SimpleNamespace(
            config="gnuReleaseMPI", mode="mpi", nproc=8, compile_jobs=4
        )

        _, build_command, binary = thunder.build_plan(
            {}, args, root, test, build, True
        )

        self.assertEqual(
            binary, root / "examples" / "densmore2012_mc" / "densmore2012_mc"
        )
        self.assertEqual(build_command[-2:], ["--target", "densmore2012_mc"])

    def test_grouped_slurm_builds_are_isolated_by_profile_and_test(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            test = {
                "id": "nested/smoke",
                "directory": root / "smoke",
                "relative": "nested/smoke",
                "metadata": root / "smoke" / "REGRESSION_INFO",
                "info": {"BUILD_TARGET": "smoke"},
            }
            build = {
                "mode": "grouped",
                "build_dir": "build",
                "binary": "{build_dir}/rich_{config}",
                "configure_command": ["cmake", "-B", "{build_dir}"],
                "build_command": ["cmake", "--build", "{build_dir}"],
            }

            def plan(profile):
                args = SimpleNamespace(
                    config=profile, mode="mpi", nproc=8, compile_jobs=4
                )
                return thunder.build_plan({}, args, root, test, build, True)

            gnu_configure, _, gnu_binary = plan("gnuReleaseMPI")
            intel_configure, _, intel_binary = plan("intelReleaseMPI")

            self.assertIn(
                str(root / "build" / "thunder_jobs" / "gnuReleaseMPI" /
                    "nested__smoke"),
                gnu_configure,
            )
            self.assertIn(
                str(root / "build" / "thunder_jobs" / "intelReleaseMPI" /
                    "nested__smoke"),
                intel_configure,
            )
            self.assertNotEqual(gnu_binary, intel_binary)

    def test_slurm_run_command_uses_isolated_build_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            test_directory = root / "smoke"
            artifact = root / "artifact"
            test_directory.mkdir()
            artifact.mkdir()
            test = {
                "id": "smoke",
                "directory": test_directory,
                "relative": "smoke",
                "metadata": test_directory / "REGRESSION_INFO",
                "info": {
                    "TAGS": "mpi",
                    "MPI_NP": "4",
                    "RUN_COMMAND_MPI": 'launch "{build_dir}" "{binary}"',
                },
            }
            build = {
                "mode": "grouped",
                "build_dir": "build",
                "binary": "{test_dir}/smoke",
                "configure_command": ["cmake", "-B", "{build_dir}"],
                "build_command": ["cmake", "--build", "{build_dir}"],
            }
            config = {"run": {"mode": "slurm", "tasks": 1}, "environment": {}}
            args = SimpleNamespace(
                mode="mpi",
                nproc=8,
                compile_jobs=4,
                partition=None,
                exclude=None,
                project=None,
                config="gnuReleaseMPI",
                local=False,
                dry_run=True,
                verbose=False,
            )

            result = thunder.prepare_slurm_commands(
                config, args, root, test, artifact, build
            )

            self.assertIsNotNone(result)
            _, run_job, _, _, _ = result
            wrapped_run = run_job[run_job.index("--wrap") + 1]
            isolated = root / "build" / "thunder_jobs" / "gnuReleaseMPI" / "smoke"
            self.assertIn(f'launch "{isolated}"', wrapped_run)

            with mock.patch.object(thunder, "initialize_run_info"), \
                    mock.patch.object(thunder, "append_run_info") as append_run_info, \
                    mock.patch.object(thunder, "print_command"):
                self.assertTrue(
                    thunder.run_test(config, args, root, test, artifact, build)
                )

            recorded_lines = [
                line
                for call in append_run_info.call_args_list
                for line in call.args[1]
            ]
            self.assertIn(
                f'Run command: launch "{isolated}"', "\n".join(recorded_lines)
            )


class RunDirectoryTests(unittest.TestCase):
    def test_input_directory_uses_run_dir_rel(self):
        root = Path("/tmp/project")
        test = {"info": {"RUN_DIR_REL": "cases/foo"}, "directory": "/tmp/project/cases/foo"}
        self.assertEqual(thunder.test_input_directory(root, test), (root / "cases/foo").resolve())

    def test_check_uses_artifact_not_execution_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source"
            artifact = root / "artifact"
            source.mkdir()
            artifact.mkdir()
            (artifact / "run.stdout.log").write_text("", encoding="utf-8")
            (artifact / "run.stderr.log").write_text("", encoding="utf-8")
            check_library = root / "checks.sh"
            check_library.write_text(
                f'check_smoke() {{ [[ "$1" == "{artifact}" ]]; }}\n',
                encoding="utf-8",
            )
            test = {
                "info": {"CHECK_FUNCTION": "check_smoke"},
                "provider": "rich",
                "run_directory": source,
            }
            passed, _ = thunder.run_check(
                {"checks": {"library": "checks.sh"}},
                test,
                artifact,
                root,
                SimpleNamespace(),
            )
            self.assertTrue(passed)

    def test_only_new_source_outputs_are_collected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source"
            artifact = root / "artifact"
            source.mkdir()
            artifact.mkdir()
            old_input = source / "input.py"
            old_input.write_text("input", encoding="utf-8")
            os.utime(old_input, (0, 0))
            marker = artifact / ".thunder_run_start"
            marker.touch()
            os.utime(marker, (1, 1))
            generated = source / "profiles" / "profile.txt"
            generated.parent.mkdir()
            generated.write_text("output", encoding="utf-8")
            result = subprocess.run(
                ["bash", "-lc", thunder.shell_collect_outputs(source, artifact, marker)],
                check=False,
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(
                (artifact / "profiles" / "profile.txt").read_text(encoding="utf-8"),
                "output",
            )
            self.assertFalse((artifact / "input.py").exists())

    def test_submission_host_reconciles_source_outputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "case"
            artifact = root / "artifact"
            source.mkdir()
            artifact.mkdir()
            (artifact / "run_info.txt").write_text(
                "Run start time: 1970-01-01T00:00:01+00:00\n",
                encoding="utf-8",
            )
            output = source / "profile.txt"
            output.write_text("profile", encoding="utf-8")
            test = {"info": {}, "directory": source}
            thunder.collect_generated_outputs(root, test, artifact)
            self.assertEqual(
                (artifact / "profile.txt").read_text(encoding="utf-8"),
                "profile",
            )

    def test_build_job_requests_single_node_cpus(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            test_directory = root / "cases" / "demo"
            artifact = root / "artifact"
            test_directory.mkdir(parents=True)
            artifact.mkdir()
            test = {
                "id": "demo",
                "relative": "demo",
                "directory": test_directory,
                "metadata": test_directory / "REGRESSION_INFO",
                "provider": "rich",
                "info": {
                    "TEST_ID": "demo",
                    "TAGS": "serial",
                    "RUN_COMMAND": "\"${RICH_BIN}\"",
                    "TIMEOUT": "60",
                },
            }
            config = {
                "builds": {
                    "rich": {
                        "mode": "grouped",
                        "build_dir": "build",
                        "configure_command": ["cmake", "-S", "{project_root}", "-B", "{build_dir}"],
                        "build_command": ["cmake", "--build", "{build_dir}", "-j", "{nproc}"],
                        "binary": "{build_dir}/demo",
                    }
                },
                "runs": {"rich": {"mode": "slurm", "tasks": 1}},
                "environment": {},
            }
            args = SimpleNamespace(
                mode="serial",
                nproc=8,
                compile_jobs=8,
                partition="socket",
                exclude=None,
                project=None,
                config="intelRelease",
            )
            result = thunder.prepare_slurm_commands(
                config, args, root, test, artifact, config["builds"]["rich"]
            )
            self.assertIsNotNone(result)
            build_job, _, _, _, _ = result
            self.assertIn("--nodes=1", build_job)
            self.assertIn("--ntasks=1", build_job)
            self.assertIn("--cpus-per-task=8", build_job)
            self.assertNotIn("--ntasks=8", build_job)


if __name__ == "__main__":
    unittest.main()
