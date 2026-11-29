"""고정 업데이트를 반환하는 대체 함수로 프로세스 내부 Flask 경로를 검증한다. 실제 CNN은 학습하지 않는다."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlsplit
from types import SimpleNamespace

from flask import Response
import torch

from clients.app import create_app as create_client_app
from clients.routes.experiment import _submit_round_update
from clients.services.client_state import ClientState
from clients.services.training_service import build_round_update
from common.updates import update_delta
from common.model import create_model, decode_weights, encode_weights, weights_hash, weights_norm, SmallCNN
from exp_manager.services.experiment_runner import ExperimentManager
from exp_manager.services.process_manager import ProcessManager
from server.app import create_app as create_server_app
from server.routes.aggregation import (
    _deliver_round_models,
    _finish_round,
    _run_round_aggregation,
)
from test_master_algorithms import make_update, vector_model


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        # 대체 함수 연결이 잘못되었으면 실제 학습이나 추론이 실행되기 전에 중단한다.
        for target in ("torch.Tensor.backward", "torch.optim.SGD", "common.model.SmallCNN.forward"):
            guard = patch(target, side_effect=AssertionError("Actual training/inference is forbidden in these tests"))
            guard.start()
            self.addCleanup(guard.stop)

    def test_no_completed_training_cannot_create_a_fake_update(self):
        state = ClientState(self.root)
        state.global_model = vector_model()
        with self.assertRaises(ValueError):
            build_round_update(state, 0, {"round": 1})

    def test_malicious_peer_share_waits_when_peer_training_is_incomplete(self):
        app = create_client_app(1, 5102)
        state = app.extensions["client_state"]
        state.set_malicious_peers(
            1, [{"client_id": 0, "url": "http://client0"}]
        )
        incoming_update = {"round": 1, "client_id": 0, "update": {"values": [1.0]}}

        response = app.test_client().post(
            "/api/round/update-share",
            json={
                "round": 1,
                "sender_id": 0,
                "update": incoming_update,
            },
        )

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json["status"], "pending")
        self.assertIsNone(response.json["peer_update"])
        self.assertEqual(
            state.received_malicious_updates[1][0], incoming_update
        )

    def test_malicious_peer_failure_is_returned_immediately(self):
        app = create_client_app(1, 5102)
        state = app.extensions["client_state"]
        state.set_malicious_peers(
            1, [{"client_id": 0, "url": "http://client0"}]
        )
        state.fail_training(
            1,
            "Training loss is NaN/Infinity",
            failure_code="non_finite_loss",
        )

        response = app.test_client().post(
            "/api/round/update-share",
            json={
                "round": 1,
                "sender_id": 0,
                "poll": True,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "failed")
        self.assertEqual(response.json["failure_code"], "non_finite_loss")
        self.assertEqual(response.json["error"], "Training loss is NaN/Infinity")

    def test_malicious_submission_polls_until_peer_update_is_ready(self):
        own_update = {"round": 1, "client_id": 0, "update": {}}
        peer_update = {"round": 1, "client_id": 1, "update": {}}
        attacked_update = {"round": 1, "client_id": 0, "update": {}}
        state = SimpleNamespace(
            global_model={},
            malicious_peers={},
            attack_scale_by_round={1: -5.0},
            save_submission=lambda *_args: None,
        )
        responses = [
            {"status": "pending", "peer_update": None},
            {"status": "ready", "peer_update": peer_update},
            {"status": "submitted"},
        ]
        with patch(
            "clients.routes.experiment.build_round_update",
            return_value=own_update,
        ), patch(
            "clients.routes.experiment.post_json",
            side_effect=responses,
        ) as post_json, patch(
            "clients.routes.experiment.collude_updates",
            return_value=attacked_update,
        ) as collude, patch("clients.routes.experiment.time.sleep"):
            result = _submit_round_update(
                state,
                0,
                {
                    "round": 1,
                    "malicious": True,
                    "attack_enabled": True,
                    "malicious_peers": [
                        {"client_id": 1, "url": "http://client1"}
                    ],
                    "update_deadline": (
                        datetime.now(timezone.utc) + timedelta(seconds=5)
                    ).isoformat(),
                    "server_url": "http://server",
                },
                "http://server",
            )

        self.assertEqual(result, {"status": "submitted"})
        self.assertEqual(post_json.call_count, 3)
        self.assertIn("update", post_json.call_args_list[0].args[1])
        self.assertEqual(
            post_json.call_args_list[1].args[1],
            {"round": 1, "sender_id": 0, "poll": True},
        )
        collude.assert_called_once_with({}, own_update, [peer_update], -5.0)

    def test_single_selected_malicious_client_uses_explicit_single_client_attack(self):
        own_update = {"round": 1, "client_id": 0, "update": {}}
        attacked_update = {"round": 1, "client_id": 0, "update": {}}
        state = SimpleNamespace(
            global_model={},
            malicious_peers={},
            attack_scale_by_round={1: -5.0},
            save_submission=lambda *_args: None,
        )
        with patch(
            "clients.routes.experiment.build_round_update",
            return_value=own_update,
        ), patch(
            "clients.routes.experiment.post_json",
            return_value={"status": "submitted"},
        ) as post_json, patch(
            "clients.routes.experiment.collude_updates",
            return_value=attacked_update,
        ) as collude:
            _submit_round_update(
                state,
                0,
                {
                    "round": 1,
                    "malicious": True,
                    "attack_enabled": True,
                    "malicious_peers": [],
                    "server_url": "http://server",
                },
                "http://server",
            )

        post_json.assert_called_once()
        collude.assert_called_once_with({}, own_update, [], -5.0)

    def test_malicious_peer_timeout_does_not_submit_a_single_sided_attack(self):
        own_update = {"round": 1, "client_id": 0, "update": {}}
        state = SimpleNamespace(
            global_model={},
            malicious_peers={},
            attack_scale_by_round={1: -5.0},
            save_submission=lambda *_args: None,
        )
        with patch(
            "clients.routes.experiment.build_round_update",
            return_value=own_update,
        ), patch(
            "clients.routes.experiment.post_json",
            return_value={"status": "pending", "peer_update": None},
        ) as post_json, patch(
            "clients.routes.experiment.collude_updates"
        ) as collude, patch("clients.routes.experiment.time.sleep"):
            with self.assertRaises(TimeoutError):
                _submit_round_update(
                    state,
                    0,
                    {
                        "round": 1,
                        "malicious": True,
                        "attack_enabled": True,
                        "malicious_peers": [
                            {"client_id": 1, "url": "http://client1"}
                        ],
                        "update_deadline": (
                            datetime.now(timezone.utc) - timedelta(seconds=1)
                        ).isoformat(),
                        "server_url": "http://server",
                    },
                    "http://server",
                )

        post_json.assert_not_called()
        collude.assert_not_called()

    def test_client_status_reports_training_progress_and_remaining_data(self):
        app = create_client_app(0, 5101)
        state = app.extensions["client_state"]
        state.set_dataset_range(
            {"ranges": [{"file": "train.bin", "start": 0, "end": 12}]}
        )
        state.global_model = {
            "round": 3,
            "training_config": {"max_train_samples": 8},
            "round_context": {"selected": True, "malicious": True, "delayed": False},
        }
        state.begin_training(3, 8, 2, malicious=True, delayed=False)
        state.update_training_progress(1, 2, 5, 8)

        status = app.test_client().get("/api/status").get_json()
        self.assertEqual(status["dataset_samples"], 12)
        self.assertEqual(status["trainable_samples"], 8)
        self.assertEqual(status["training"]["processed_samples"], 5)
        self.assertEqual(status["training"]["remaining_samples"], 3)
        self.assertTrue(status["malicious"])

    def test_server_status_reports_current_round_participation_and_aggregation(self):
        app = create_server_app("127.0.0.1", 5000)
        app.extensions["clients"] = {
            client_id: {"client_id": client_id, "url": f"http://client{client_id}"}
            for client_id in range(2)
        }
        app.extensions["round_progress"] = {
            "round": 2,
            "phase": "training",
            "message": "training",
        }
        app.extensions["round_config"] = {
            "participation_rate": 0.5,
            "attack_enabled": True,
            "malicious_clients": [1],
            "delay_clients": [0],
            "defense_enabled": True,
            "defense": "norm_clipping",
        }
        app.extensions["available_clients"][2] = [0, 1]
        app.extensions["availability_responses"][2] = [
            {"client_id": 0, "num_samples": 12},
            {"client_id": 1, "num_samples": 9},
        ]
        app.extensions["selected_clients"][2] = [0, 1]
        app.extensions["update_submission_status"][2] = {
            0: {"status": "waiting"},
            1: {"status": "received"},
        }
        app.extensions["round_updates"][2] = {1: {"num_samples": 9}}
        app.extensions.setdefault("expected_sample_counts", {})[2] = {0: 12, 1: 9}

        status = app.test_client().get("/api/status").get_json()
        self.assertEqual(status["round_phase"], "training")
        self.assertEqual(status["updates_received"], 1)
        self.assertTrue(status["client_activity"][0]["delayed"])
        self.assertTrue(status["client_activity"][1]["malicious"])
        self.assertEqual(status["client_activity"][1]["submitted_samples"], 9)
        self.assertEqual(status["client_activity"][1]["expected_samples"], 9)

    def test_process_manager_combines_server_and_client_live_status(self):
        class RunningProcess:
            def poll(self):
                return None

        manager = ProcessManager("127.0.0.1", 2, 5000, 5101)
        manager.server_process = RunningProcess()
        manager.client_processes = {0: RunningProcess(), 1: RunningProcess()}
        status_timeouts = {}

        def get_live_status(url, timeout):
            status_timeouts[url] = timeout
            if ":5000/" in url:
                return {
                    "current_round": 2,
                    "client_activity": [{"client_id": 1, "selected": True}],
                }
            client_id = int(url.split(":")[-1].split("/")[0]) - 5101
            return {"client_id": client_id, "training": {"status": "training"}}

        with patch.object(manager.rest_client, "get_json", side_effect=get_live_status):
            status = manager.status()

        self.assertTrue(status["server"]["reachable"])
        self.assertEqual(status["server"]["details"]["current_round"], 2)
        self.assertEqual(status["clients"][1]["details"]["training"]["status"], "training")
        self.assertTrue(status["clients"][1]["round_activity"]["selected"])
        self.assertEqual(status_timeouts["http://127.0.0.1:5000/api/status"], 2.0)
        self.assertEqual(status_timeouts["http://127.0.0.1:5101/api/status"], 0.3)

    def test_full_normal_and_attack_rounds_through_flask_with_stubs(self):
        starts = []
        submission_before_all_training_finished = []
        client_routes = {False: [], True: []}
        direct_peer_exchanges = {False: [], True: []}
        pending_peer_responses = {False: 0, True: 0}
        compact_submissions = {False: 0, True: 0}
        outcomes = {}
        for attack in (False, True):
            server = create_server_app("127.0.0.1", 5000)
            server.config["RESULTS_DIR"] = str(self.root)
            api = server.test_client()
            clients = {}
            for client_id, count in ((0, 2), (1, 6), (2, 6)):
                app = create_client_app(client_id, 5101 + client_id)
                app.config["SERVER_URL"] = "http://server"
                app.extensions["client_state"].results_dir = self.root
                app.extensions["client_state"].set_dataset_range({"source_dir": "unused", "ranges": [{"file": "fake", "start": 0, "end": count}]})
                clients[f"client{client_id}"] = app.test_client()
            if attack:
                for client_id, peer_id in ((0, 1), (1, 0)):
                    client_app = clients[f"client{client_id}"].application
                    client_app.extensions["client_state"].set_malicious_peers(
                        1,
                        [{"client_id": peer_id, "url": f"http://client{peer_id}"}],
                        -5.0,
                    )
            server.extensions["clients"] = {i: {"client_id": i, "url": f"http://client{i}"} for i in range(3)}
            server.extensions["dataset_range"] = {"source_dir": "unused", "ranges": [{"file": "fake", "start": 0, "end": 10}]}
            config = {"experiment_id": "attack" if attack else "normal", "round": 1, "seed": 42,
                      "model_config": {"channels": [2, 3], "hidden_size": 4},
                      "nums_clients": 3, "participation_rate": 1.0, "delay_clients": [],
                      "malicious_clients": [0, 1], "attack_enabled": attack, "attack_scale": -5.0,
                      "defense_enabled": False, "defense": "none", "round_timeout": 60.0,
                      "local_epochs": 3, "batch_size": 7, "learning_rate": 0.02}
            self.assertEqual(api.post("/api/round/config", json=config).status_code, 200)
            initial = decode_weights(server.extensions["global_model"]["weights"])
            training_state = {"completed": 0}
            training_lock = threading.Lock()
            all_training_finished = threading.Event()
            first_update_submitted = threading.Event()
            second_malicious_training_started = threading.Event()
            allow_second_malicious_training = threading.Event()

            def fake_train(global_model, dataset_range, training_config, round_id, client_id, **kwargs):
                if client_id in (0, 1):
                    self.assertTrue(first_update_submitted.wait(timeout=5))
                if attack and client_id == 1:
                    second_malicious_training_started.set()
                    self.assertTrue(allow_second_malicious_training.wait(timeout=5))
                if attack and client_id == 0:
                    self.assertTrue(second_malicious_training_started.wait(timeout=5))
                self.assertEqual((training_config["local_epochs"], training_config["batch_size"], training_config["learning_rate"]), (3, 7, 0.02))
                starts.append((attack, client_id, weights_hash(global_model["weights"])))
                base = decode_weights(global_model["weights"])
                delta = {key: torch.full_like(value, 1.0 if client_id == 0 else 3.0) for key, value in base.items()}
                update = make_update(global_model, client_id, delta, samples=2 if client_id == 0 else 6)
                result = {"local_model": update["local_model"], "model_delta": encode_weights(delta),
                          "num_samples": update["num_samples"], "training_loss": 1.0,
                          "training_accuracy": 0.5,
                          "base_model_hash": weights_hash(base), "base_model_version": global_model["model_version"],
                          "dataset_fingerprint": f"train-{client_id}", "training_config": training_config}
                with training_lock:
                    training_state["completed"] += 1
                    if training_state["completed"] == 3:
                        all_training_finished.set()
                return result

            def dispatch(url, payload, timeout=3.0, *, compact=False):
                parsed = urlsplit(url)
                if parsed.path in ("/api/round/execute", "/api/round/submit"):
                    client_routes[attack].append((parsed.netloc, parsed.path))
                if parsed.path == "/api/round/update-share" and "update" in payload:
                    direct_peer_exchanges[attack].append(
                        (payload.get("sender_id"), parsed.netloc)
                    )
                if parsed.path == "/api/model/global":
                    global_delivery_barrier.wait(timeout=5)
                target = server.test_client() if parsed.netloc == "server" else clients[parsed.netloc]
                if compact:
                    self.assertIn(
                        parsed.path,
                        ("/api/rounds/1/updates", "/api/round/update-share"),
                    )
                    if parsed.path == "/api/rounds/1/updates":
                        compact_submissions[attack] += 1
                    body = json.dumps(
                        payload,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    response = target.post(
                        parsed.path,
                        data=body,
                        headers={"Content-Type": "application/json"},
                    )
                else:
                    response = target.post(parsed.path, json=payload)
                if response.status_code >= 400:
                    raise ValueError(f"{parsed.path}: {response.get_json()}")
                if (
                    parsed.path == "/api/round/update-share"
                    and response.status_code == 202
                ):
                    pending_peer_responses[attack] += 1
                    allow_second_malicious_training.set()
                if parsed.netloc == "server" and parsed.path.endswith("/updates"):
                    submission_before_all_training_finished.append(
                        not all_training_finished.is_set()
                    )
                    first_update_submitted.set()
                return response.get_json()

            global_delivery_barrier = threading.Barrier(3)
            evaluation = {"accuracy": 0.25, "loss": 1.0, "num_test_samples": 10, "correct_predictions": 2,
                          "metrics": {}, "dataset_fingerprint": "same-test"}
            with patch("clients.services.training_service.train_local_model", side_effect=fake_train), \
                    patch("clients.routes.experiment.post_json", side_effect=dispatch), \
                    patch("server.routes.aggregation._post_json", side_effect=dispatch), \
                    patch("server.routes.aggregation.update_delta", wraps=update_delta) as ingress_delta, \
                    patch("common.updates.update_delta", wraps=update_delta) as repeated_delta, \
                    patch("server.routes.aggregation.evaluate_global_model", return_value=evaluation):
                response = api.post("/api/rounds/1/start", json={**config, "server_url": "http://server"})
                deadline = time.monotonic() + 10
                while 1 not in server.extensions["completed_rounds"] and time.monotonic() < deadline:
                    time.sleep(0.01)
            self.assertEqual(response.status_code, 202, response.get_json())
            self.assertEqual(response.get_json()["status"], "started")
            self.assertIn(1, server.extensions["completed_rounds"])
            self.assertEqual(ingress_delta.call_count, 3)
            if not attack:
                self.assertEqual(repeated_delta.call_count, 0)
            result = server.extensions["round_results"][-1]
            expected_execute_clients = []
            observed_execute_clients = sorted(
                int(host.removeprefix("client"))
                for host, path in client_routes[attack]
                if path == "/api/round/execute"
            )
            observed_submit_clients = sorted(
                int(host.removeprefix("client"))
                for host, path in client_routes[attack]
                if path == "/api/round/submit"
            )
            self.assertEqual(observed_execute_clients, expected_execute_clients)
            self.assertEqual(observed_submit_clients, [])
            self.assertEqual(compact_submissions[attack], 3)
            self.assertEqual(
                sorted(direct_peer_exchanges[attack]),
                [(0, "client1"), (1, "client0")] if attack else [],
            )
            if attack:
                self.assertGreaterEqual(pending_peer_responses[attack], 1)
            self.assertEqual(result["accepted_clients"], [0, 1, 2])
            self.assertEqual(result["attack_applied"], attack)
            client_values = {
                client_id: (-10.0 if attack and client_id in (0, 1) else 1.0 if client_id == 0 else 3.0)
                for client_id in range(3)
            }
            weights = result["fedavg_client_weights"]
            self.assertAlmostEqual(sum(weights.values()), 1.0)
            expected_delta = sum(
                weights[str(client_id)] * client_values[client_id]
                for client_id in range(3)
            )
            final = decode_weights(server.extensions["global_model"]["weights"])
            for key in initial:
                torch.testing.assert_close(final[key], initial[key] + expected_delta, atol=2e-6, rtol=1e-5)
            self.assertTrue(Path(result["global_model"]["checkpoint"]).is_file())
            self.assertNotIn("weights", result["global_model"])
            self.assertNotIn("values", result["client_updates"][0]["update"])
            self.assertEqual(result["accuracy"], 0.25)
            self.assertTrue(all(item["status"] == "accepted" for item in result["client_activity"]))
            self.assertEqual(result["client_activity"][0]["training_accuracy"], 0.5)
            self.assertIsNotNone(result["client_activity"][0]["update_norm_before_defense"])
            self.assertIsNotNone(result["client_activity"][0]["update_norm_after_defense"])
            self.assertEqual(api.post("/api/rounds/1/start", json={**config, "server_url": "http://server"}).status_code, 409)
            outcomes[attack] = result
        self.assertEqual(starts[0][2], starts[1][2])
        self.assertEqual(starts[0][2], starts[3][2])
        self.assertEqual(outcomes[False]["initial_model_hash"], outcomes[True]["initial_model_hash"])
        self.assertTrue(any(submission_before_all_training_finished))

    def test_round_delivery_includes_only_active_malicious_peers(self):
        app = create_server_app("127.0.0.1", 5000)
        app.extensions["round_payloads"][1] = {
            "attack_enabled": True,
            "malicious_clients": [0, 1],
            "attack_scale": -5.0,
            "delay_clients": [],
            "server_url": "http://server",
            "round_timeout": 30.0,
            "local_epochs": 1,
        }
        app.extensions["selected_clients"][1] = [0]
        app.extensions["clients"] = {
            client_id: {
                "client_id": client_id,
                "url": f"http://client{client_id}",
            }
            for client_id in (0, 1)
        }
        app.extensions["global_model"] = {"weights": {}}
        app.extensions["update_deadlines"][1] = (
            datetime.now(timezone.utc) + timedelta(seconds=30)
        ).isoformat()
        app.extensions["update_submission_status"][1] = {
            0: {"status": "waiting"}
        }
        app.extensions["round_submission_clients"][1] = {0}
        app.extensions["round_updates"][1] = {}
        app.extensions["round_delivery_complete"][1] = False
        app.extensions["round_deadline_reached"][1] = False
        delivered_payloads = []

        with patch(
            "server.routes.aggregation._post_json",
            side_effect=lambda _url, payload, **_kwargs: delivered_payloads.append(
                payload
            )
            or {},
        ):
            _deliver_round_models(app, 1)

        self.assertEqual(len(delivered_payloads), 1)
        self.assertEqual(
            delivered_payloads[0]["round_context"]["malicious_peers"], []
        )
        self.assertTrue(delivered_payloads[0]["round_context"]["malicious"])

    def test_failed_evaluation_returns_failure_without_fake_accuracy_or_model_commit(self):
        app = create_server_app("127.0.0.1", 5000)
        app.config["RESULTS_DIR"] = str(self.root)
        model = vector_model()
        app.extensions["global_model"] = model
        updates = [
            make_update(model, client_id, {"w": [1.0, 2.0]})
            for client_id in range(3)
        ]
        with patch("server.routes.aggregation.evaluate_global_model", side_effect=ValueError("missing test dataset")):
            response = app.test_client().post(
                "/api/rounds/1/execute",
                json={
                    "experiment_id": "test",
                    "selected_clients": [0, 1, 2],
                    "updates": updates,
                    "nums_clients": 3,
                },
            )
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("accuracy", response.get_json())
        self.assertEqual(app.extensions["global_model"], model)
        self.assertFalse(app.extensions["round_results"])

    def test_async_aggregation_failure_notifies_experiment_manager(self):
        app = create_server_app("127.0.0.1", 5000)
        error_response = Response(
            '{"error":"forced aggregation failure"}',
            status=500,
            mimetype="application/json",
        )
        with patch(
            "server.routes.aggregation.execute_result",
            return_value=error_response,
        ), patch("server.routes.aggregation._post_json") as callback, patch.object(
            app.logger, "exception"
        ):
            _run_round_aggregation(
                app,
                1,
                {
                    "experiment_id": "failed_round",
                    "experiment_manager_url": "http://manager",
                },
            )

        callback.assert_called_once()
        self.assertEqual(
            callback.call_args.args[0],
            "http://manager/api/results/round",
        )
        self.assertEqual(
            callback.call_args.args[1],
            {
                "round": 1,
                "experiment_id": "failed_round",
                "status": "failed",
                "error": "forced aggregation failure",
            },
        )

    def test_fewer_than_three_updates_are_logged_without_model_update(self):
        app = create_server_app("127.0.0.1", 5000)
        app.config["RESULTS_DIR"] = str(self.root)
        model = vector_model()
        model["experiment_id"] = "small-cohort"
        app.extensions["global_model"] = model
        updates = [
            make_update(model, client_id, {"w": [1.0, 2.0]})
            for client_id in range(2)
        ]
        evaluation = {
            "accuracy": 0.4,
            "loss": 1.0,
            "num_test_samples": 10,
            "dataset_fingerprint": "test",
        }
        with patch("server.routes.aggregation.evaluate_global_model", return_value=evaluation):
            response = app.test_client().post(
                "/api/rounds/1/execute",
                json={
                    "experiment_id": "small-cohort",
                    "selected_clients": [0, 1],
                    "updates": updates,
                    "malicious_clients": [0],
                    "nums_clients": 5,
                    "attack_enabled": True,
                },
            )
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertFalse(result["model_updated"])
        self.assertEqual(result["reason"], "insufficient_accepted_updates")
        self.assertEqual(result["malicious_ratio"], 0.2)
        self.assertEqual(result["accepted_malicious_ratio"], 0.5)
        self.assertEqual(app.extensions["global_model"], model)
        with patch("server.routes.aggregation.evaluate_global_model", return_value=evaluation):
            empty_response = app.test_client().post(
                "/api/rounds/2/execute",
                json={
                    "experiment_id": "small-cohort",
                    "selected_clients": [0],
                    "updates": [],
                    "malicious_clients": [0],
                    "nums_clients": 5,
                    "attack_enabled": True,
                },
            )
        self.assertEqual(empty_response.status_code, 200)
        self.assertEqual(empty_response.get_json()["accepted_malicious_ratio"], "N/A")

    def test_non_finite_client_failures_abort_a_round_without_enough_updates(self):
        app = create_server_app("127.0.0.1", 5000)
        app.config["RESULTS_DIR"] = str(self.root)
        model = vector_model()
        model["experiment_id"] = "diverged-round"
        app.extensions["global_model"] = model
        app.extensions["update_submission_attempts"][1] = [
            {
                "client_id": client_id,
                "status": "failed",
                "reason": "non_finite_loss",
                "failure_code": "non_finite_loss",
                "error": "Training loss is NaN/Infinity",
            }
            for client_id in range(7)
        ]
        evaluation = {
            "accuracy": 0.1,
            "loss": 1000.0,
            "num_test_samples": 10,
            "dataset_fingerprint": "test",
        }

        with patch("server.routes.aggregation.evaluate_global_model", return_value=evaluation):
            response = app.test_client().post(
                "/api/rounds/1/execute",
                json={
                    "experiment_id": "diverged-round",
                    "selected_clients": list(range(10)),
                    "updates": [
                        make_update(model, client_id, {"w": [1.0, 2.0]})
                        for client_id in (8, 9)
                    ],
                    "attack_enabled": True,
                    "attack_scale": -2.0,
                },
            )

        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertFalse(result["model_updated"])
        self.assertTrue(result["round_failed"])
        self.assertEqual(result["failure_reason"], "non_finite_loss")
        self.assertEqual(result["reason"], "non_finite_loss")
        self.assertEqual(app.extensions["global_model"], model)

    def test_update_endpoint_rejects_duplicate_late_and_invalid_updates(self):
        app = create_server_app("127.0.0.1", 5000)
        model = vector_model()
        app.extensions["global_model"] = model
        app.extensions["selected_clients"][1] = [0]
        update = make_update(model, 0, {"w": [1.0, 2.0]})
        api = app.test_client()
        self.assertEqual(api.post("/api/rounds/1/updates", json={**update, "num_samples": 0}).status_code, 400)
        self.assertEqual(api.post("/api/rounds/1/updates", json=update).status_code, 200)
        self.assertEqual(api.post("/api/rounds/1/updates", json=update).status_code, 409)
        app.extensions["update_deadlines"] = {1: (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()}
        self.assertEqual(api.post("/api/rounds/1/updates", json=update).status_code, 408)
        self.assertEqual(app.extensions["update_submission_status"][1][0]["status"], "received")
        self.assertEqual(
            app.extensions["update_submission_attempts"][1][0]["reason"],
            "num_samples must be an integer >= 1",
        )

    def test_completed_round_releases_large_update_weights_but_keeps_summary(self):
        app = create_server_app("127.0.0.1", 5000)
        app.extensions["round_updates"][1] = {
            0: {
                "round": 1,
                "client_id": 0,
                "num_samples": 10,
                "local_model": {
                    "architecture": "small_cnn_v1",
                    "weights": {"layer": [1.0, 2.0]},
                },
                "update": {"values": {"layer": [0.1, 0.2]}, "update_norm": 0.3},
            }
        }
        app.extensions["round_update_deltas"][1] = {0: {"layer": torch.tensor([0.1, 0.2])}}

        _finish_round(app, 1)

        update = app.extensions["round_updates"][1][0]
        self.assertEqual(update["num_samples"], 10)
        self.assertEqual(update["local_model"], {"architecture": "small_cnn_v1"})
        self.assertEqual(update["update"], {"update_norm": 0.3})
        self.assertNotIn(1, app.extensions["round_update_deltas"])

    def test_concurrent_submissions_match_server_and_manager_status(self):
        client_count = 10
        app = create_server_app("127.0.0.1", 5000)
        model = vector_model()
        app.extensions["global_model"] = model
        app.extensions["selected_clients"][1] = list(range(client_count))
        app.extensions["available_clients"][1] = list(range(client_count))
        app.extensions["round_progress"].update(
            round=1,
            phase="training",
            config={"participation_rate": 1.0, "attack_enabled": False},
        )
        app.extensions["clients"] = {
            client_id: {
                "client_id": client_id,
                "url": f"http://127.0.0.1:{5101 + client_id}",
            }
            for client_id in range(client_count)
        }
        app.extensions["update_submission_status"][1] = {
            client_id: {"status": "waiting"} for client_id in range(client_count)
        }
        updates = [
            make_update(model, client_id, {"w": [1.0, 2.0]}, samples=2)
            for client_id in range(client_count)
        ]

        def submit(update):
            with app.test_client() as client:
                response = client.post("/api/rounds/1/updates", json=update)
                return response.status_code, response.get_json()

        with ThreadPoolExecutor(max_workers=client_count) as executor:
            responses = list(executor.map(submit, updates))

        self.assertTrue(all(status == 200 for status, _ in responses))
        stored_updates = app.extensions["round_updates"][1]
        self.assertEqual(set(stored_updates), set(range(client_count)))

        api = app.test_client()
        server_status = api.get("/api/status").get_json()
        submission_status = api.get("/api/rounds/1/updates/status").get_json()
        self.assertEqual(server_status["updates_received"], len(stored_updates))
        self.assertEqual(
            submission_status["submitted_clients"], sorted(stored_updates)
        )
        self.assertTrue(
            all(
                item["update_status"] == "received"
                for item in server_status["client_activity"]
            )
        )

        class RunningProcess:
            def poll(self):
                return None

        manager = ProcessManager("127.0.0.1", 0, 5000, 5101)
        manager.server_process = RunningProcess()
        with patch.object(
            manager.rest_client,
            "get_json",
            side_effect=lambda _url, timeout: api.get("/api/status").get_json(),
        ):
            manager_status = manager.status()
        self.assertEqual(
            manager_status["server"]["details"]["updates_received"],
            len(stored_updates),
        )

    def test_round_log_distinguishes_selected_delayed_accepted_and_missing_clients(self):
        app = create_server_app("127.0.0.1", 5000)
        app.config["RESULTS_DIR"] = str(self.root)
        model = vector_model()
        app.extensions["global_model"] = model
        app.extensions["available_clients"][1] = [0, 1, 2]
        app.extensions["selected_clients"][1] = [0, 1, 2]
        selected_at = "2026-01-01T00:00:00+00:00"
        app.extensions["update_submission_status"][1] = {
            0: {
                "status": "excluded",
                "reason": "configured_delay",
                "selected_at": selected_at,
                "excluded_at": "2026-01-01T00:00:01+00:00",
                "delayed": True,
            },
            1: {
                "status": "received",
                "selected_at": selected_at,
                "received_at": "2026-01-01T00:00:02+00:00",
            },
            2: {"status": "waiting", "selected_at": selected_at},
        }
        app.extensions["round_updates"][1] = {
            1: make_update(model, 1, {"w": [1.0, 2.0]})
        }
        app.extensions["available_clients"][1] = [0, 1, 2]
        evaluation = {
            "accuracy": 0.25,
            "loss": 1.0,
            "num_test_samples": 10,
            "correct_predictions": 2,
            "metrics": {},
            "dataset_fingerprint": "test-data",
        }
        with patch(
            "server.routes.aggregation.evaluate_global_model",
            return_value=evaluation,
        ):
            response = app.test_client().post(
                "/api/rounds/1/execute",
                json={
                    "experiment_id": model["experiment_id"],
                    "selected_clients": [0, 1, 2],
                    "updates": [make_update(model, 1, {"w": [1.0, 2.0]})],
                    "attack_enabled": False,
                    "malicious_clients": [],
                    "nums_clients": 3,
                    "seed": 42,
                    "participation_rate": 1.0,
                    "delay_clients": [0],
                },
            )
        self.assertEqual(response.status_code, 200, response.get_json())
        activity = {item["client_id"]: item for item in response.json["client_activity"]}
        self.assertTrue(activity[0]["selected"])
        self.assertTrue(activity[0]["delayed"])
        self.assertEqual(activity[0]["status"], "excluded")
        self.assertEqual(activity[0]["reason"], "configured_delay")
        self.assertEqual(activity[0]["selected_at"], selected_at)
        self.assertEqual(activity[1]["status"], "accepted")
        self.assertEqual(activity[1]["submission_status"], "accepted")
        self.assertIsNotNone(activity[1]["received_at"])
        self.assertEqual(activity[1]["submitted_at"], activity[1]["received_at"])
        self.assertIsNotNone(activity[1]["accepted_at"])
        self.assertEqual(activity[2]["reason"], "no_update_received")
        self.assertFalse(activity[2]["delayed"])

    def test_round_timeout_does_not_overwrite_configured_delay_exclusion(self):
        app = create_server_app("127.0.0.1", 5000)
        app.extensions["selected_clients"][1] = [0, 1]
        app.extensions["round_updates"][1] = {}
        app.extensions["update_submission_status"][1] = {
            0: {
                "status": "excluded",
                "reason": "configured_delay",
                "delayed": True,
            },
            1: {"status": "waiting", "delayed": False},
        }

        response = app.test_client().post("/api/rounds/1/timeout")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["expired_clients"], [1])
        self.assertEqual(
            app.extensions["update_submission_status"][1][0]["status"],
            "excluded",
        )
        self.assertEqual(
            app.extensions["update_submission_status"][1][1]["status"],
            "expired",
        )

    def test_manager_propagates_settings_rolls_back_invalid_values_and_respects_candidates(self):
        class Processes:
            def client_registry(self):
                return [{"client_id": i, "ip": "127.0.0.1", "port": 5101 + i, "url": f"http://client{i}"} for i in range(10)]

        manager = ExperimentManager(Processes(), self.root, 10)
        manager.update_config({
            "learning_rate": 0.02,
            "local_epochs": 4,
            "malicious_clients": [2, 7],
            "attack_enabled": True,
            "attack_scale": -2.5,
        })
        config = manager.get_config()
        round_config = manager._round_config(1, config)
        self.assertEqual((round_config["learning_rate"], round_config["local_epochs"]), (0.02, 4))
        with patch.object(manager.rest_client, "post_json", return_value={}):
            self.assertEqual(manager.prepare_malicious_clients(1, round_config, config), [2, 7])
            self.assertEqual(manager.rest_client.post_json.call_count, 2)
            self.assertTrue(
                all(
                    call.args[1]["attack_scale"] == -2.5
                    for call in manager.rest_client.post_json.call_args_list
                )
            )
            self.assertTrue(
                all(
                    call.kwargs["timeout"] == 30.0
                    for call in manager.rest_client.post_json.call_args_list
                )
            )
            peers_by_url = {
                call.args[0]: call.args[1]["peers"]
                for call in manager.rest_client.post_json.call_args_list
            }
            self.assertEqual(peers_by_url["http://client2/api/round/malicious-peers"][0]["client_id"], 7)
            self.assertEqual(peers_by_url["http://client7/api/round/malicious-peers"][0]["client_id"], 2)
        with self.assertRaises(ValueError):
            manager.update_config({"learning_rate": -1})
        with self.assertRaises(ValueError):
            manager.update_config({"attack_scale": float("nan")})
        self.assertEqual(manager.get_config()["learning_rate"], 0.02)
        self.assertEqual(manager.get_config()["attack_scale"], -2.5)

    def test_client_uses_scale_received_from_manager_for_collusion(self):
        app = create_client_app(0, 5101)
        api = app.test_client()
        configured = api.post(
            "/api/round/malicious-peers",
            json={"round": 1, "peers": [], "attack_scale": -2.5},
        )
        self.assertEqual(configured.status_code, 200)

        own_update = {"client_id": 0, "round": 1}
        with patch(
            "clients.routes.experiment.collude_updates",
            side_effect=lambda model, own, peers, scale, minimum: {"scale": scale},
        ) as collude:
            response = api.post(
                "/api/round/collusion",
                json={
                    "round": 1,
                    "own_update": own_update,
                    "peer_updates": [{"client_id": 1}],
                    "attack_scale": -99,
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["scale"], -2.5)
        self.assertEqual(collude.call_args.args[3], -2.5)

    def test_callback_does_not_advance_until_server_request_returns(self):
        manager = ExperimentManager(object(), self.root, 10)
        manager.config.update(experiment_id="callback_test", num_rounds=2)
        manager.state["status"] = "running"
        result = {"experiment_id": "callback_test", "round": 1, "accuracy": 0.5, "loss": 1.0}
        with patch("exp_manager.services.experiment_runner.threading.Thread") as thread:
            manager.record_round_result(result)
            thread.assert_not_called()
            manager.record_round_result(result, advance=True)
            self.assertEqual(thread.call_count, 1)

    def test_round_with_non_finite_failures_does_not_advance_continuous_case(self):
        manager = ExperimentManager(object(), self.root, 10)
        manager.config.update(experiment_id="diverged-round", num_rounds=2)
        manager.state["status"] = "running"
        result = {
            "experiment_id": "diverged-round",
            "round": 1,
            "accuracy": 0.1,
            "loss": 1000.0,
            "round_failed": True,
            "failure_reason": "non_finite_loss",
        }

        with patch("exp_manager.services.experiment_runner.threading.Thread") as thread:
            manager.record_round_result(result, advance=True)

        thread.assert_not_called()
        self.assertEqual(manager.state["status"], "failed")
        self.assertIn("NaN/Inf", manager.state["message"])

    def test_stopping_experiment_cannot_reset_or_change_configuration(self):
        manager = ExperimentManager(object(), self.root, 10)
        manager.state["status"] = "stopping"
        with self.assertRaises(RuntimeError):
            manager.reset()
        with self.assertRaises(ValueError):
            manager.update_config({"learning_rate": 0.5})
        with self.assertRaises(RuntimeError):
            manager.start()

    def test_single_round_reserves_configuration_before_preparation(self):
        process_manager = Mock()
        process_manager.manager_url.return_value = "http://manager"
        process_manager.server_url.return_value = "http://server"
        manager = ExperimentManager(process_manager, self.root, 10)
        manager.config["experiment_id"] = "single_round_reservation"
        entered_prepare = threading.Event()
        continue_prepare = threading.Event()
        worker_errors = []

        def pause_prepare(*_args):
            entered_prepare.set()
            self.assertTrue(continue_prepare.wait(timeout=5))
            return []

        def execute_round():
            try:
                manager.execute_single_round(1, {})
            except Exception as error:
                worker_errors.append(error)

        with patch.object(
            manager.rest_client,
            "post_json",
            side_effect=[{}, {"status": "started", "round": 1}],
        ), patch.object(
            manager,
            "prepare_malicious_clients",
            side_effect=pause_prepare,
        ):
            worker = threading.Thread(
                target=execute_round,
            )
            worker.start()
            self.assertTrue(entered_prepare.wait(timeout=5))
            self.assertTrue(manager.single_round_active)
            self.assertEqual(manager.state["status"], "running")
            with self.assertRaises(ValueError):
                manager.update_config({"learning_rate": 0.02})
            continue_prepare.set()
            worker.join(timeout=5)

        self.assertFalse(worker.is_alive())
        self.assertEqual(worker_errors, [])
        manager.record_round_failure(
            {
                "round": 1,
                "experiment_id": "single_round_reservation",
                "error": "test cleanup",
            }
        )
        self.assertFalse(manager.single_round_active)

    def test_model_configuration_cannot_reset_a_running_round(self):
        app = create_server_app("127.0.0.1", 5000)
        import threading
        lock = threading.Lock()
        app.extensions["round_lock"] = lock
        lock.acquire()
        try:
            self.assertEqual(app.test_client().post("/api/round/config", json={"round": 1}).status_code, 409)
        finally:
            lock.release()

    def test_actual_evaluation_counts_last_batch_correctly_with_fixed_logits(self):
        from torch.utils.data import TensorDataset
        from server.services.model_evaluation import evaluate_global_model
        dataset = TensorDataset(torch.arange(3), torch.tensor([0, 1, 1]))
        dataset.fingerprint = "fixed-data"
        logits = torch.tensor([[4.0, 0.0], [0.0, 4.0], [4.0, 0.0]])

        class FixedModel:
            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, indices):
                return logits[indices]

        with patch("server.services.model_evaluation.CifarRangeDataset", return_value=dataset), \
                patch("server.services.model_evaluation.build_model", return_value=FixedModel()), \
                patch("fedsec.training.setup_runtime", return_value=torch.device("cpu")):
            result = evaluate_global_model({}, {}, {"batch_size": 2}, 1)
        self.assertEqual((result["num_test_samples"], result["correct_predictions"]), (3, 2))
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        expected = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 1])).item()
        self.assertAlmostEqual(result["loss"], expected, places=6)


if __name__ == "__main__":
    unittest.main()
