import json
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from exp_manager.app import create_app
from exp_manager.services.experiment_runner import (
    CONTINUOUS_CASE_COUNT,
    CONTINUOUS_ENVIRONMENTS,
    CONTINUOUS_SECURITY_SCENARIOS,
    ExperimentManager,
)
from exp_manager.services.sequential_clients import SequentialClientRunner


class RunningProcess:
    def poll(self):
        return None


class ProcessManager:
    server_process = RunningProcess()

    def sync_client_registry(self):
        return None


def scenario_cases():
    return [
        {
            "environment_template": environment,
            "security_scenario": security,
            "name": (
                f"{CONTINUOUS_ENVIRONMENTS[environment]['label']} · "
                f"{CONTINUOUS_SECURITY_SCENARIOS[security]['label']}"
            ),
        }
        for environment in CONTINUOUS_ENVIRONMENTS
        for security in CONTINUOUS_SECURITY_SCENARIOS
    ]


def test_continuous_start_creates_24_unique_experiments_and_metadata():
    with tempfile.TemporaryDirectory() as temporary_directory:
        results_dir = Path(temporary_directory)
        manager = ExperimentManager(ProcessManager(), results_dir, client_count=10)
        manager.config.update(experiment_type="federated", num_rounds=3)
        cases = scenario_cases()
        cases[0].update(
            seed=77,
            local_epochs=4,
            batch_size=16,
            learning_rate=0.005,
            device="cpu",
            round_timeout=120,
            max_train_samples=30,
            max_test_samples=20,
            malicious_clients=[3, 4, 5],
            round_configs=[
                {
                    "participation_rate": 0.75,
                    "attack_enabled": True,
                    "delay_clients": [1],
                    "defense_enabled": True,
                    "defense": "coordinate_median",
                }
            ],
        )
        with patch("exp_manager.services.experiment_runner.threading.Thread") as thread:
            status = manager.start_continuous_experiments(cases)

        batch = status["continuous_experiment"]
        assert batch["total_cases"] == CONTINUOUS_CASE_COUNT == 24
        assert batch["status"] == "running"
        ids = [case["experiment_id"] for case in batch["cases"]]
        assert len(set(ids)) == CONTINUOUS_CASE_COUNT
        by_scenario = {
            (case["environment_template"], case["security_scenario"]): case
            for case in batch["cases"]
        }
        assert by_scenario[("baseline", "normal")]["configuration"][
            "participation_rate"
        ] == 1
        normal_config = by_scenario[("baseline", "normal")]["configuration"]
        assert normal_config["seed"] == 77
        assert normal_config["local_epochs"] == 4
        assert normal_config["batch_size"] == 16
        assert normal_config["learning_rate"] == 0.005
        assert normal_config["round_timeout"] == 120
        assert normal_config["max_train_samples"] == 30
        assert normal_config["max_test_samples"] == 20
        assert normal_config["malicious_clients"] == [3, 4, 5]
        assert normal_config["round_configs"][0]["defense"] == "coordinate_median"
        assert by_scenario[("delay", "normal")]["configuration"][
            "delay_clients"
        ] == [2, 5, 8]
        assert by_scenario[("partial", "normal")]["configuration"][
            "participation_rate"
        ] == 0.5
        assert by_scenario[("label-bias", "normal")]["configuration"][
            "data_distribution"
        ] == "non_iid"
        assert by_scenario[("baseline", "defense_norm_clipping")]["configuration"][
            "defense_enabled"
        ] is True
        assert by_scenario[("baseline", "defense_norm_clipping")]["configuration"][
            "defense"
        ] == "norm_clipping"
        assert by_scenario[("baseline", "defense_coordinate_median")]["configuration"][
            "defense"
        ] == "coordinate_median"
        assert by_scenario[("baseline", "attack_defense_norm_clipping")]["configuration"][
            "attack_enabled"
        ] is True
        assert by_scenario[("baseline", "attack_defense_norm_clipping")]["configuration"][
            "defense"
        ] == "norm_clipping"
        assert by_scenario[("baseline", "attack_defense_coordinate_median")]["configuration"][
            "attack_enabled"
        ] is True
        assert by_scenario[("baseline", "attack_defense_coordinate_median")]["configuration"][
            "defense"
        ] == "coordinate_median"
        manifest_path = Path(batch["manifest_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["batch_id"] == batch["batch_id"]
        assert len(manifest["cases"]) == CONTINUOUS_CASE_COUNT
        for case in manifest["cases"]:
            info_path = results_dir / case["experiment_id"] / "experiment_info.json"
            info = json.loads(info_path.read_text(encoding="utf-8"))
            assert info["experiment_id"] == case["experiment_id"]
            assert info["scenario"]["environment_label"] == case["environment_label"]
            assert info["scenario"]["security_label"] == case["security_label"]
            assert info["configuration"]["num_rounds"] == 3
            assert "local_epochs" in info["configuration"]
            assert "round_configs" in info["configuration"]
        normal_manifest_case = next(
            case
            for case in manifest["cases"]
            if case["security_scenario"] == "normal"
            and case["environment_template"] == "baseline"
        )
        assert normal_manifest_case["configuration"]["seed"] == 77
        assert normal_manifest_case["configuration"]["local_epochs"] == 4
        assert normal_manifest_case["configuration"]["round_configs"][0][
            "attack_enabled"
        ] is True
        thread.assert_called_once()


@pytest.mark.parametrize(
    "protocol_options", [{}, {"data_protocol": "e32"}], ids=["smallcnn-default", "e32"]
)
def test_continuous_worker_runs_cases_in_order_and_persists_outcomes(protocol_options):
    with tempfile.TemporaryDirectory() as temporary_directory:
        results_dir = Path(temporary_directory)
        manager = ExperimentManager(ProcessManager(), results_dir, client_count=10)
        manager.config.update(experiment_type="federated", num_rounds=1, **protocol_options)
        batch_id = "batch-test"
        cases = manager._prepare_continuous_cases(
            scenario_cases(), batch_id, manager.get_config()
        )
        manifest_path = results_dir / "continuous_runs" / batch_id / "manifest.json"
        manifest_path.parent.mkdir(parents=True)
        manifest = {
            "batch_id": batch_id,
            "status": "running",
            "total_cases": CONTINUOUS_CASE_COUNT,
            "current_case": 0,
            "cases": [
                manager._continuous_case_manifest(index, config, "pending")
                for index, config in enumerate(cases, start=1)
            ],
        }
        manager._write_continuous_manifest(manifest_path, manifest)
        for index, config in enumerate(cases, start=1):
            manager._write_continuous_experiment_info(index, config, len(cases))
        distribution_calls = []

        class DataManager:
            def status(self):
                return {"configured": False}

            def distribute(self, **options):
                distribution_calls.append(options)

        manager.data_manager = DataManager()
        manager.state["status"] = "running"
        manager.state["continuous_experiment"] = {
            "batch_id": batch_id,
            "status": "running",
            "current_case": 0,
            "total_cases": CONTINUOUS_CASE_COUNT,
            "current_case_name": "",
            "manifest_path": str(manifest_path),
            "cases": manifest["cases"],
        }

        started = []

        def finish_case(config, round_id):
            started.append((config["experiment_id"], round_id))
            manager.state.update(status="completed", current_round=round_id)

        base_config = manager.get_config()
        with patch.object(manager, "_start_round", side_effect=finish_case):
            manager._run_continuous_experiments(
                cases, manifest, manifest_path, base_config
            )

        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert saved["status"] == "completed"
        assert [case["status"] for case in saved["cases"]] == [
            "completed"
        ] * CONTINUOUS_CASE_COUNT
        assert started == [(case["experiment_id"], 1) for case in cases]
        assert distribution_calls == [
            {"seed": case["seed"], "distribution": case["data_distribution"], **protocol_options}
            for case in cases
        ]
        assert manager.state["status"] == "completed"
        assert manager.state["continuous_experiment"]["status"] == "completed"
        assert manager.get_config()["experiment_id"] == base_config["experiment_id"]


def test_continuous_worker_continues_after_a_failed_case():
    with tempfile.TemporaryDirectory() as temporary_directory:
        results_dir = Path(temporary_directory)
        manager = ExperimentManager(ProcessManager(), results_dir, client_count=10)
        manager.config.update(experiment_type="federated", num_rounds=1)
        cases = manager._prepare_continuous_cases(
            scenario_cases(), "batch-failure-test", manager.get_config()
        )
        manifest_path = (
            results_dir
            / "continuous_runs"
            / "batch-failure-test"
            / "manifest.json"
        )
        manifest_path.parent.mkdir(parents=True)
        manifest = {
            "batch_id": "batch-failure-test",
            "status": "running",
            "total_cases": len(cases),
            "current_case": 0,
            "cases": [
                manager._continuous_case_manifest(index, config, "pending")
                for index, config in enumerate(cases, start=1)
            ],
        }
        manager._write_continuous_manifest(manifest_path, manifest)
        manager.state["status"] = "running"
        manager.state["continuous_experiment"] = {
            "batch_id": "batch-failure-test",
            "status": "running",
            "current_case": 0,
            "total_cases": len(cases),
            "current_case_name": "",
            "manifest_path": str(manifest_path),
            "cases": manifest["cases"],
        }
        started = []

        def finish_case(config, round_id):
            started.append(config["experiment_id"])
            manager.state.update(
                status="failed" if len(started) == 1 else "completed",
                current_round=round_id,
                message="simulated case failure" if len(started) == 1 else "done",
            )

        with patch.object(manager, "_start_round", side_effect=finish_case):
            manager._run_continuous_experiments(
                cases, manifest, manifest_path, manager.get_config()
            )

        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert started == [case["experiment_id"] for case in cases]
        assert [case["status"] for case in saved["cases"]] == [
            "failed",
            *("completed" for _ in cases[1:]),
        ]
        assert saved["status"] == "failed"
        assert manager.state["continuous_experiment"]["status"] == "failed"
        assert "실패 1개" in manager.state["message"]


@pytest.mark.parametrize(
    "endpoint, reason",
    [
        ("/api/experiment/continuous/start", "24개 연속 실험"),
        ("/api/experiment/continuous/dlg/start", "DLG 연속 실험"),
        ("/api/experiment/continuous/linked/start", "통합 실험"),
    ],
)
def test_sequential_mode_rejects_batch_requests_before_start(tmp_path, endpoint, reason):
    app = create_app("127.0.0.1", 0, 10, 5000, 5101, sequential_clients=True)
    manager = app.extensions["experiment_manager"]
    manager.results_dir = tmp_path
    initial_status = manager.status()

    with patch("exp_manager.services.experiment_runner.threading.Thread") as thread:
        response = app.test_client().post(endpoint, json={"cases": scenario_cases()})

    assert response.status_code == 409
    assert "순차 클라이언트 모드" in response.json["error"]
    assert reason in response.json["error"]
    assert manager.status() == initial_status
    assert not list(tmp_path.iterdir())
    thread.assert_not_called()


def test_individual_sequential_start_saves_schedule_before_first_round(tmp_path):
    processes = ProcessManager()
    processes.sequential_runner = SequentialClientRunner(10, tmp_path, "http://server")
    manager = ExperimentManager(processes, tmp_path, client_count=10)
    manager.config.update(experiment_id="normal-sequential", num_rounds=2, seed=17)
    observed = []

    def observe_first_round(config, round_id):
        schedule_path = tmp_path / config["experiment_id"] / "round_schedule.json"
        observed.append((round_id, json.loads(schedule_path.read_text(encoding="utf-8"))))

    with patch.object(manager, "_start_round", side_effect=observe_first_round):
        assert manager.start()["status"] == "running"
        manager.worker.join(timeout=5)

    (round_id, schedule), = observed
    assert round_id == 1
    assert schedule["seed"] == 17
    assert schedule["registered_clients"] == list(range(10))
    assert [item["round"] for item in schedule["rounds"]] == [1, 2]


def test_individual_start_redistributes_using_experiment_seed_and_distribution():
    with tempfile.TemporaryDirectory() as temporary_directory:
        manager = ExperimentManager(ProcessManager(), Path(temporary_directory), 10)
        manager.config.update(seed=17, data_distribution="non_iid")
        calls = []

        class DataManager:
            def status(self):
                return {
                    "configured": True,
                    "test_range": {"source_dir": "dataset", "ranges": []},
                    "client_ranges": [],
                    "seed": 17,
                    "distribution": "non_iid",
                }

            def distribute(self, seed, distribution):
                calls.append((seed, distribution))

        manager.data_manager = DataManager()
        with patch("exp_manager.services.experiment_runner.threading.Thread"):
            manager.start()

        assert calls == [(17, "non_iid")]


def test_continuous_start_rejects_missing_matrix_cases():
    with tempfile.TemporaryDirectory() as temporary_directory:
        manager = ExperimentManager(
            ProcessManager(), Path(temporary_directory), client_count=10
        )
        manager.config["experiment_type"] = "federated"
        with pytest.raises(ValueError, match="24개"):
            manager._prepare_continuous_cases(
                scenario_cases()[:-1], "batch-test", manager.get_config()
            )
        invalid = scenario_cases()
        invalid[0]["delay_clients"] = [True]
        with pytest.raises(ValueError, match="지연 클라이언트"):
            manager._prepare_continuous_cases(
                invalid, "batch-test", manager.get_config()
            )
        invalid = scenario_cases()
        invalid[0]["malicious_clients"] = [1, 1]
        with pytest.raises(ValueError, match="악성 클라이언트 후보"):
            manager._prepare_continuous_cases(
                invalid, "batch-test", manager.get_config()
            )


def test_active_continuous_batch_blocks_other_experiment_operations():
    with tempfile.TemporaryDirectory() as temporary_directory:
        manager = ExperimentManager(
            ProcessManager(), Path(temporary_directory), client_count=10
        )
        manager.state["status"] = "completed"
        manager.state["continuous_experiment"] = {"status": "running"}

        assert manager.status()["running"] is True
        with pytest.raises(ValueError, match="실행 중"):
            manager.update_config({"learning_rate": 0.02})
        with pytest.raises(RuntimeError, match="연속 실험"):
            manager.start()
        with pytest.raises(RuntimeError, match="실행 중"):
            manager.reset()


def test_manager_page_exposes_continuous_experiment_controls():
    app = create_app(
        "127.0.0.1",
        0,
        client_count=10,
        server_port=5000,
        client_base_port=5101,
    )
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert 'id="continuous-mode-panel"' in page
    assert 'id="continuous-experiments"' in page
    assert 'id="start-continuous-button"' in page
    assert 'id="continuous-shared-seed"' in page
    assert 'id="save-continuous-config-button"' in page
    assert "연합학습 카드를 선택해 실행 여부를 지정" in page
    assert "학습·실행 상세 설정" not in page
    assert "continuous-experiments.js" in page
    assert 'id="round-configs"' not in page
    assert "round-config.js" not in page
    script = client.get("/static/js/continuous-experiments.js").get_data(as_text=True)
    assert "continuous-case-enabled" in script
    assert "continuous-dlg-scenario" in script
    assert "학습·실행 상세 설정" not in script
    assert "continuous-round-editor" not in script
    assert "continuous-round-config-row" not in script
    assert any(
        rule.rule == "/api/experiment/continuous/start"
        for rule in app.url_map.iter_rules()
    )

