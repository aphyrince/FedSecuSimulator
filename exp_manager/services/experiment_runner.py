import os
import random
import json
import hashlib
import math
import threading
import time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import re
from common.training import TrainingSettings, sequential_round_schedule, virtual_timing
from common.runtime_log import runtime_logger
from common.model import (
    MODEL_FORMAT,
    build_model,
    encode_wire_weights,
    load_model_checkpoint,
    model_config,
    finite_number,
    positive_int,
    save_model_checkpoint,
    weights_hash,
)

from exp_manager.services.experiment_output import (
    experiment_output_directory,
    save_experiment_outputs,
    save_round_result,
)
from exp_manager.services.e32_data import E32_DATA_PROTOCOL
from exp_manager.services.pretrained_model import parse_pretrained_global_model
from exp_manager.services.rest_client import RestClient
from exp_manager.services.sequential_clients import SequentialClientRunner
from exp_manager.utils.project_root_path import PROJECT_ROOT_PATH
from common.model import load_model_checkpoint


CONTINUOUS_ENVIRONMENTS = {
    "baseline": {
        "label": "기준",
        "participation_rate": 1.0,
        "delay_clients": [],
        "data_distribution": "iid",
    },
    "delay": {
        "label": "지연",
        "participation_rate": 1.0,
        "delay_clients": [2, 5, 8],
        "data_distribution": "iid",
    },
    "partial": {
        "label": "부분 참여",
        "participation_rate": 0.5,
        "delay_clients": [],
        "data_distribution": "iid",
    },
    "label-bias": {
        "label": "레이블 편향",
        "participation_rate": 1.0,
        "delay_clients": [],
        "data_distribution": "non_iid",
    },
}

CONTINUOUS_SECURITY_SCENARIOS = {
    "normal": {
        "label": "정상",
        "attack_enabled": False,
        "defense_enabled": False,
    },
    "attack": {
        "label": "공격",
        "attack_enabled": True,
        "defense_enabled": False,
    },
    "defense_norm_clipping": {
        "label": "방어 · 노름 클리핑",
        "attack_enabled": False,
        "defense_enabled": True,
        "defense": "norm_clipping",
    },
    "defense_coordinate_median": {
        "label": "방어 · 좌표별 중앙값",
        "attack_enabled": False,
        "defense_enabled": True,
        "defense": "coordinate_median",
    },
    "attack_defense_norm_clipping": {
        "label": "공격 + 방어 · 노름 클리핑",
        "attack_enabled": True,
        "defense_enabled": True,
        "defense": "norm_clipping",
    },
    "attack_defense_coordinate_median": {
        "label": "공격 + 방어 · 좌표별 중앙값",
        "attack_enabled": True,
        "defense_enabled": True,
        "defense": "coordinate_median",
    },
}
CONTINUOUS_CASE_COUNT = (
    len(CONTINUOUS_ENVIRONMENTS) * len(CONTINUOUS_SECURITY_SCENARIOS)
)


class ExperimentManager:
    def __init__(self, process_manager, results_dir: Path, client_count: int):
        self.process_manager = process_manager
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.client_count = client_count
        self.lock = threading.RLock()
        self.worker = None
        self.stop_event = threading.Event()
        self.rest_client = RestClient()
        self.processed_rounds = set()
        self.advanced_rounds = set()
        self.single_round_active = False
        self.malicious_clients_by_round = {}
        self.dlg_images_by_round = {}
        self.dlg_labels_by_round = {}
        self.dlg_results_by_round = {}
        self.dlg_checkpoints_by_round = {}
        self.dlg_participant_by_round = {}
        self.config = {
            **TrainingSettings().to_dict(),
            "model_config": model_config(),
            "round_timeout": 900.0,
            "experiment_id": f"fedsec-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            "experiment_type": "federated",
            "seed": 42,
            "num_rounds": 10,
            "dlg_training_rounds": 5,
            "use_pretrained_global_model": False,
            "pretrained_global_model": None,
            "pretrained_model_format": "json",
            "dlg_client_id": None,
            "participation_rate": 1.0,
            "malicious_clients": [0, 1],
            "attack_enabled": False,
            "attack_scale": -5.0,
            "round_type": "federated",
            "dlg_noise_sigma": 0.0,
            "dlg_defense_enabled": False,
            "dlg_iterations": 200,
            "dlg_image": [],
            "dlg_label": 0,
            "dlg_image_path": "",
            "dlg_label_path": "",
            "defense": "none",
            "defense_enabled": False,
            "clip_norm": 1.0,
            "delay_clients": [],
            "virtual_timing": virtual_timing(),
            "data_distribution": "iid",
            "round_configs": [],
        }
        env_config = self._load_dlg_env()
        self.config.update(env_config)
        self.state = {
            "status": "idle",
            "current_round": 0,
            "round_results": [],
            "malicious_clients_by_round": {},
            "log_path": None,
            "result_path": None,
            "chart_path": None,
            "global_model_export_path": None,
            "continuous_experiment": None,
            "message": "",
        }

    def get_config(self) -> dict:
        with self.lock:
            return dict(self.config)

    def get_public_config(self) -> dict:
        config = self.get_config()
        config["sequential_clients"] = self._sequential_runner() is not None
        pretrained_model = config.pop("pretrained_global_model", None)
        dlg_image = config.pop("dlg_image", [])
        config["pretrained_global_model_loaded"] = pretrained_model is not None
        config["dlg_image_loaded"] = (
            isinstance(dlg_image, list) and len(dlg_image) == 3 * 32 * 32
        )
        if pretrained_model:
            config["pretrained_global_model_version"] = pretrained_model.get(
                "model_version", 0
            )
        return config

    @staticmethod
    def _load_dlg_env() -> dict:
        env_path = PROJECT_ROOT_PATH / "exp_manager" / ".env"
        values = {}
        if env_path.exists():
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
        image_path = values.get("DLG_IMAGE_PATH", "")
        label_path = values.get("DLG_LABEL_PATH", "")
        return {
            "dlg_image_path": os.getenv("DLG_IMAGE_PATH", image_path),
            "dlg_label_path": os.getenv("DLG_LABEL_PATH", label_path),
            "dlg_label": int(os.getenv("DLG_LABEL", values.get("DLG_LABEL", "0"))),
        }

    def update_config(self, payload: dict) -> dict:
        with self.lock:
            if (
                self.single_round_active
                or self.state["status"] in ("running", "stopping")
                or self._continuous_is_active()
            ):
                raise ValueError("실행 중에는 설정을 변경할 수 없습니다.")
            allowed = (
                "experiment_id",
                "experiment_type",
                "seed",
                "num_rounds",
                "dlg_training_rounds",
                "use_pretrained_global_model",
                "pretrained_model_format",
                "dlg_client_id",
                "participation_rate",
                "malicious_clients",
                "attack_enabled",
                "attack_scale",
                "round_type",
                "dlg_noise_sigma",
                "dlg_defense_enabled",
                "dlg_iterations",
                "dlg_image",
                "dlg_label",
                "dlg_image_path",
                "dlg_label_path",
                "defense",
                "defense_enabled",
                "clip_norm",
                "delay_clients",
                "virtual_timing",
                "data_distribution",
                "data_protocol",
                "round_configs",
            )
            allowed = (*allowed, *TrainingSettings.__dataclass_fields__, "model_config", "round_timeout")
            previous = self.config
            self.config = {**previous, **{key: payload[key] for key in allowed if key in payload}}
            try:
                use_pretrained = bool(
                    payload.get(
                        "use_pretrained_global_model",
                        previous["use_pretrained_global_model"],
                    )
                )
                self.config["use_pretrained_global_model"] = use_pretrained
                model_data = payload.get("pretrained_model_data") or ""
                if not isinstance(model_data, str):
                    raise ValueError("전역 모델 데이터는 텍스트 형식이어야 합니다.")
                if not use_pretrained:
                    self.config["pretrained_global_model"] = None
                elif model_data.strip():
                    self.config["pretrained_global_model"] = (
                        parse_pretrained_global_model(
                            model_data,
                            payload.get(
                                "pretrained_model_format",
                                self.config["pretrained_model_format"],
                            ),
                            self.config["model_config"],
                        )
                    )
                elif previous.get("pretrained_global_model") is None:
                    raise ValueError("전역 모델 파일을 선택하거나 모델 값을 입력하세요.")
                self._validate_config()
            except (ValueError, TypeError, KeyError):
                self.config = previous
                raise
            return dict(self.config)

    def _validate_config(self):
        TrainingSettings.from_dict(self.config)
        model_config(self.config.get("model_config"))
        if self.config.get("data_protocol") not in (None, E32_DATA_PROTOCOL):
            raise ValueError("지원하지 않는 데이터 프로토콜입니다.")
        if self.config["pretrained_model_format"] not in {"json", "csv", "text"}:
            raise ValueError("지원하지 않는 전역 모델 입력 형식입니다.")
        if (
            self.config["use_pretrained_global_model"]
            and self.config["pretrained_global_model"] is None
        ):
            raise ValueError("DLG 실험에 사용할 사전 전역 모델이 등록되지 않았습니다.")
        finite_number(self.config["round_timeout"], "round_timeout", positive=True)
        virtual_timing(self.config.get("virtual_timing"))
        positive_int(self.config["seed"], "seed", 0)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", self.config["experiment_id"]):
            raise ValueError("실험 ID는 영문·숫자·밑줄·하이픈으로 입력하세요.")
        if not 0 < self.config["participation_rate"] <= 1:
            raise ValueError("participation_rate는 0 초과 1 이하이어야 합니다.")
        finite_number(self.config["attack_scale"], "attack_scale")
        if self.config["num_rounds"] < 1:
            raise ValueError("num_rounds는 1 이상이어야 합니다.")
        if self.config["dlg_training_rounds"] < 1:
            raise ValueError("DLG 사전 연합학습 라운드는 1 이상이어야 합니다.")
        dlg_client_id = self.config.get("dlg_client_id")
        if (
            dlg_client_id is not None
            and not 0 <= int(dlg_client_id) < self.client_count
        ):
            raise ValueError("DLG 참가 클라이언트 ID 범위가 올바르지 않습니다.")
        if self.config["defense"] not in {"none", "norm_clipping", "coordinate_median"}:
            raise ValueError("지원하지 않는 방어 방식입니다.")
        if float(self.config["dlg_noise_sigma"]) < 0:
            raise ValueError("DLG 가우시안 노이즈 sigma는 0 이상이어야 합니다.")
        malicious = self.config["malicious_clients"]
        if len(malicious) > self.client_count or len(set(malicious)) != len(malicious):
            raise ValueError("악성 클라이언트 설정이 올바르지 않습니다.")
        if any(
            client_id < 0 or client_id >= self.client_count for client_id in malicious
        ):
            raise ValueError("악성 클라이언트 ID 범위가 올바르지 않습니다.")
        if len(self.config["round_configs"]) > self.total_round_count():
            raise ValueError("라운드 설정 수가 전체 라운드 수보다 많습니다.")

    def total_round_count(self) -> int:
        if self.config.get("experiment_type") == "dlg":
            if self.config.get("use_pretrained_global_model"):
                return 1
            return int(self.config.get("dlg_training_rounds", 5)) + 1
        return int(self.config.get("num_rounds", 1))

    @staticmethod
    def _uses_e32_data(config: dict) -> bool:
        return config.get("experiment_type") == "federated" and config.get("data_protocol") == E32_DATA_PROTOCOL

    def status(self) -> dict:
        with self.lock:
            return {
                **self.state,
                "malicious_clients_by_round": dict(self.malicious_clients_by_round),
                "config": self.get_public_config(),
                "total_rounds": self.total_round_count(),
                "dlg_participant_by_round": dict(self.dlg_participant_by_round),
                "running": (
                    self.state["status"] == "running" or self._continuous_is_active()
                ),
            }

    def continuous_results_summary(self) -> dict:
        manifest_paths = list(
            (self.results_dir / "continuous_runs").glob("*/manifest.json")
        )
        manifest_paths.extend(self.results_dir.glob("integrated-*/manifest.json"))
        integrated_batches = []
        for manifest_path in manifest_paths:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("experiment_type") != "federated_dlg":
                continue
            batch_id = manifest.get("batch_id")
            if not isinstance(batch_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{1,100}", batch_id
            ):
                continue
            integrated_batches.append((manifest_path, manifest))

        if not integrated_batches:
            return {"batch": None, "batches": [], "cases": []}

        active_batch = self.state.get("continuous_experiment")
        active_batch_id = (
            active_batch.get("batch_id")
            if active_batch
            and active_batch.get("experiment_type") == "federated_dlg"
            and active_batch.get("status") in {"running", "stopping"}
            else None
        )
        selected = next(
            (
                batch
                for batch in integrated_batches
                if batch[1].get("batch_id") == active_batch_id
            ),
            None,
        )
        if selected is None:
            selected = max(
                integrated_batches,
                key=lambda batch: (
                    batch[1].get("started_at") or "",
                    batch[0].stat().st_mtime,
                ),
            )

        manifest_path, manifest = selected
        batch_cases = []
        for item in manifest.get("cases", []):
            experiment_id = item.get("experiment_id")
            if not isinstance(experiment_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{1,100}", experiment_id
            ):
                continue
            experiment_dir = None
            result_directory = item.get("result_directory")
            if isinstance(result_directory, str):
                candidate = (manifest_path.parent / result_directory).resolve()
                if (
                    candidate.is_relative_to(self.results_dir.resolve())
                    and candidate.is_dir()
                ):
                    experiment_dir = candidate
            if experiment_dir is None:
                experiment_dir = (self.results_dir / experiment_id).resolve()
            if not experiment_dir.is_relative_to(self.results_dir.resolve()):
                continue
            is_dlg = item.get("experiment_type") == "dlg"
            result_path = experiment_dir / (
                "dlg_result.json" if is_dlg else "results.json"
            )
            result = (
                json.loads(result_path.read_text(encoding="utf-8"))
                if result_path.is_file()
                else {}
            )
            round_results = result.get("round_results", [])
            final_round = round_results[-1] if round_results else {}
            case_summary = {
                "batch_id": manifest.get("batch_id"),
                "batch_status": manifest.get("status"),
                "experiment_id": experiment_id,
                "experiment_type": item.get("experiment_type"),
                "environment_template": item.get("environment_template"),
                "environment_label": item.get("environment_label"),
                "security_scenario": item.get("security_scenario"),
                "security_label": item.get("security_label"),
                "name": item.get("name"),
                "status": item.get("status"),
                "parent_experiment_id": item.get("parent_experiment_id"),
                "accuracy": item.get("accuracy", final_round.get("accuracy")),
                "loss": item.get("loss", final_round.get("loss")),
                "mse": item.get("mse", result.get("mse")),
                "noise_sigma": item.get(
                    "noise_sigma", result.get("noise_sigma", 0.0) if is_dlg else None
                ),
                "iterations": item.get("iterations", result.get("iterations")),
                "result_path": str(result_path) if result_path.is_file() else None,
            }
            batch_cases.append(case_summary)

        batch_summary = {
            "batch_id": manifest.get("batch_id"),
            "experiment_type": manifest.get("experiment_type"),
            "status": manifest.get("status"),
            "started_at": manifest.get("started_at"),
            "completed_at": manifest.get("completed_at"),
            "total_cases": manifest.get("total_cases"),
            "manifest_path": str(manifest_path),
            "cases": len(batch_cases),
        }
        return {"batch": batch_summary, "batches": [batch_summary], "cases": batch_cases}

    def _continuous_is_active(self) -> bool:
        batch = self.state.get("continuous_experiment")
        return bool(batch and batch.get("status") in {"running", "stopping"})

    def start(self) -> dict:
        with self.lock:
            if self.single_round_active:
                raise RuntimeError("단일 라운드가 진행 중입니다.")
            if self._continuous_is_active():
                raise RuntimeError("연속 실험이 진행 중입니다.")
            if self.state["status"] == "running":
                return self.status()
            if self.state["status"] == "stopping" or self._continuous_is_active():
                raise RuntimeError("진행 중인 라운드가 종료될 때까지 기다려 주세요.")
            self._validate_config()
            runner = self._sequential_runner()
            schedule = None
            if runner is not None:
                if self.config["experiment_type"] != "federated":
                    raise ValueError("순차 실행은 정상 FedAvg 실험에서 사용할 수 있습니다.")
                schedule = self._build_sequential_schedule(self.config, runner)
            directory = self.results_dir / self.config["experiment_id"]
            if (
                (directory / "results.json").exists()
                or (directory / "experiment_info.json").exists()
                or any((directory / "rounds").glob("*.json"))
            ):
                raise RuntimeError("결과가 이미 있는 실험 ID입니다. 새 ID를 입력하세요.")
            server_process = self.process_manager.server_process
            if not server_process or server_process.poll() is not None:
                raise RuntimeError("중앙 서버가 실행 중이어야 합니다.")
            self.process_manager.sync_client_registry()
            data_manager = getattr(self, "data_manager", None)
            if data_manager is not None:
                if not data_manager.status().get("configured"):
                    raise RuntimeError("연합학습을 시작하기 전에 데이터를 분배해 주세요.")
                data_manager.distribute(
                    seed=self.config["seed"],
                    distribution=self.config["data_distribution"],
                    **({"data_protocol": E32_DATA_PROTOCOL} if self._uses_e32_data(self.config) else {}),
                )
            self._write_experiment_info(self.config)
            if schedule is not None:
                self._schedule_path(self.config).write_text(
                    json.dumps(schedule, ensure_ascii=False, indent=2), encoding="utf-8",
                )
            return self._begin_run()

    def _begin_run(self, **run_options) -> dict:
        self.stop_event.clear()
        self.processed_rounds.clear()
        self.advanced_rounds.clear()
        self.state.update(
            status="running", current_round=0, round_results=[], log_path=None, result_path=None,
            chart_path=None, global_model_export_path=None, continuous_experiment=None,
            message="실험을 시작했습니다.",
        )
        self.worker = threading.Thread(target=self._run, kwargs=run_options, daemon=True)
        self.worker.start()
        return self.status()

    def start_continuous_experiments(self, cases: list[dict]) -> dict:
        """환경·보안 조합 24개를 별도 ID로 순차 실행한다."""
        with self.lock:
            if (
                self.single_round_active
                or self.state["status"] in ("running", "stopping")
                or self._continuous_is_active()
            ):
                raise RuntimeError("다른 실험이 실행 중입니다.")
            if self._sequential_runner() is not None:
                raise ValueError("순차 클라이언트 모드는 개별 정상 FedAvg를 지원하며 24개 연속 실험은 지원하지 않습니다.")
            if self.config.get("experiment_type") != "federated":
                raise ValueError("연속 실험은 내부자 협력공격 모드에서만 사용할 수 있습니다.")
            self._validate_config()
            server_process = self.process_manager.server_process
            if not server_process or server_process.poll() is not None:
                raise RuntimeError("중앙 서버가 실행 중이어야 합니다.")

            batch_id = (
                f"batch-{datetime.now().strftime('%Y%m%d-%H%M%S')}-"
                f"{uuid.uuid4().hex[:6]}"
            )
            base_config = deepcopy(self.config)
            prepared_cases = self._prepare_continuous_cases(
                cases, batch_id, base_config
            )
            self.process_manager.sync_client_registry()

            batch_dir = self.results_dir / "continuous_runs" / batch_id
            batch_dir.mkdir(parents=True, exist_ok=False)
            manifest_path = batch_dir / "manifest.json"
            manifest = {
                "batch_id": batch_id,
                "experiment_type": "federated",
                "status": "running",
                "total_cases": len(prepared_cases),
                "current_case": 0,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
                "cases": [
                    self._continuous_case_manifest(index, config, "pending")
                    for index, config in enumerate(prepared_cases, start=1)
                ],
            }
            self._write_continuous_manifest(manifest_path, manifest)
            for index, config in enumerate(prepared_cases, start=1):
                self._write_continuous_experiment_info(index, config, len(prepared_cases))

            self.stop_event.clear()
            self.state.update(
                status="running",
                current_round=0,
                round_results=[],
                log_path=None,
                result_path=None,
                chart_path=None,
                global_model_export_path=None,
                continuous_experiment={
                    "batch_id": batch_id,
                    "status": "running",
                    "current_case": 0,
                    "total_cases": len(prepared_cases),
                    "current_case_name": "",
                    "manifest_path": str(manifest_path),
                    "cases": deepcopy(manifest["cases"]),
                },
                message=f"연속 실험 {len(prepared_cases)}개를 시작했습니다.",
            )
            self.worker = threading.Thread(
                target=self._run_continuous_experiments,
                args=(prepared_cases, manifest, manifest_path, base_config),
                daemon=True,
            )
            self.worker.start()
            return self.status()

    def start_continuous_dlg_experiments(self, payload: dict) -> dict:
        """Run the three DLG cases against one uploaded checkpoint and image."""
        with self.lock:
            if (
                self.single_round_active
                or self.state["status"] in ("running", "stopping")
                or self._continuous_is_active()
            ):
                raise RuntimeError("다른 실험이 실행 중입니다.")
            if self._sequential_runner() is not None:
                raise ValueError("순차 클라이언트 모드에서는 DLG 연속 실험을 실행할 수 없습니다.")
            if not isinstance(payload, dict):
                raise ValueError("연속 DLG 설정은 객체 형식이어야 합니다.")

            checkpoint_data = payload.get("checkpoint_data")
            checkpoint = parse_pretrained_global_model(
                checkpoint_data, "json", self.config["model_config"]
            )
            image = payload.get("image")
            if (
                not isinstance(image, list)
                or len(image) != 3 * 32 * 32
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                    for value in image
                )
            ):
                raise ValueError("원본 이미지는 RGB 32×32 픽셀 3072개여야 합니다.")
            label = payload.get("label")
            if type(label) is not int or not 0 <= label <= 9:
                raise ValueError("레이블은 0~9 정수여야 합니다.")
            iterations = positive_int(payload.get("dlg_iterations", 2), "dlg_iterations")
            if iterations > 1000:
                raise ValueError("DLG 복원 반복 횟수는 1~1000이어야 합니다.")
            noise_small = finite_number(
                payload.get("noise_small", 0.01), "noise_small"
            )
            noise_large = finite_number(
                payload.get("noise_large", 0.1), "noise_large"
            )
            if noise_small < 0 or noise_large <= noise_small:
                raise ValueError("큰 노이즈 값은 작은 노이즈 값보다 커야 합니다.")

            server_process = self.process_manager.server_process
            if not server_process or server_process.poll() is not None:
                raise RuntimeError("중앙 서버가 실행 중이어야 합니다.")
            registry = self.process_manager.client_registry()
            if not registry:
                raise RuntimeError("실행 중인 클라이언트가 없습니다.")
            registered_ids = {client["client_id"] for client in registry}
            requested_client_id = payload.get("dlg_client_id")
            if requested_client_id is None:
                dlg_client_id = random.Random(self.config["seed"]).choice(
                    sorted(registered_ids)
                )
            else:
                dlg_client_id = positive_int(requested_client_id, "dlg_client_id", 0)
                if dlg_client_id not in registered_ids:
                    raise ValueError("선택한 DLG 클라이언트가 실행 중이 아닙니다.")

            batch_id = (
                f"batch-dlg-{datetime.now().strftime('%Y%m%d-%H%M%S')}-"
                f"{uuid.uuid4().hex[:6]}"
            )
            base_config = deepcopy(self.config)
            base_config.update(
                experiment_type="dlg",
                use_pretrained_global_model=True,
                pretrained_model_format="json",
                pretrained_global_model=checkpoint,
                dlg_iterations=iterations,
                dlg_initialization_seed=int(self.config["seed"]) + 1,
                dlg_client_id=dlg_client_id,
                dlg_image=list(image),
                dlg_label=label,
            )
            dlg_cases = [
                {
                    "key": "attack",
                    "label": "공격",
                    "defense_enabled": False,
                    "noise_sigma": 0.0,
                },
                {
                    "key": "attack_defense_noise_small",
                    "label": "공격 + 방어 (노이즈 작음)",
                    "defense_enabled": True,
                    "noise_sigma": noise_small,
                },
                {
                    "key": "attack_defense_noise_large",
                    "label": "공격 + 방어 (노이즈 큼)",
                    "defense_enabled": True,
                    "noise_sigma": noise_large,
                },
            ]
            prepared_cases = []
            for index, scenario in enumerate(dlg_cases, start=1):
                experiment_id = f"{batch_id}-{scenario['key']}"
                config = {
                    **base_config,
                    "experiment_id": experiment_id,
                    "num_rounds": 1,
                    "round_configs": [],
                    "dlg_defense_enabled": scenario["defense_enabled"],
                    "dlg_noise_sigma": scenario["noise_sigma"],
                    "continuous_batch_id": batch_id,
                    "continuous_case_index": index,
                    "continuous_case_count": len(dlg_cases),
                    "continuous_dlg": True,
                    "continuous_scenario": {
                        "name": scenario["label"],
                        "environment_template": "dlg",
                        "environment_label": "DLG",
                        "security_scenario": scenario["key"],
                        "security_label": scenario["label"],
                    },
                }
                self._validate_config_for_continuous_case(config, index)
                if (self.results_dir / experiment_id).exists():
                    raise RuntimeError(
                        f"실험 ID 결과 폴더가 이미 존재합니다: {experiment_id}"
                    )
                prepared_cases.append(config)

            self.process_manager.sync_client_registry()
            batch_dir = self.results_dir / "continuous_runs" / batch_id
            batch_dir.mkdir(parents=True, exist_ok=False)
            manifest_path = batch_dir / "manifest.json"
            manifest = {
                "batch_id": batch_id,
                "experiment_type": "dlg",
                "status": "running",
                "total_cases": len(prepared_cases),
                "current_case": 0,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
                "checkpoint_hash": checkpoint["initial_model_hash"],
                "original_label": label,
                "cases": [
                    self._continuous_case_manifest(index, config, "pending")
                    for index, config in enumerate(prepared_cases, start=1)
                ],
            }
            self._write_continuous_manifest(manifest_path, manifest)
            for index, config in enumerate(prepared_cases, start=1):
                self._write_continuous_experiment_info(
                    index, config, len(prepared_cases)
                )

            self.stop_event.clear()
            self.state.update(
                status="running",
                current_round=0,
                round_results=[],
                log_path=None,
                result_path=None,
                chart_path=None,
                global_model_export_path=None,
                continuous_experiment={
                    "batch_id": batch_id,
                    "experiment_type": "dlg",
                    "status": "running",
                    "current_case": 0,
                    "total_cases": len(prepared_cases),
                    "current_case_name": "",
                    "manifest_path": str(manifest_path),
                    "cases": deepcopy(manifest["cases"]),
                },
                message="연속 DLG 실험 3개를 시작했습니다.",
            )
            self.worker = threading.Thread(
                target=self._run_continuous_experiments,
                args=(prepared_cases, manifest, manifest_path, self.config.copy()),
                daemon=True,
            )
            self.worker.start()
            return self.status()

    def _validate_linked_dlg_options(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("연속 DLG 설정은 객체 형식이어야 합니다.")
        image = payload.get("image")
        if (
            not isinstance(image, list)
            or len(image) != 3 * 32 * 32
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
                for value in image
            )
        ):
            raise ValueError("원본 이미지는 RGB 32×32 픽셀 3072개여야 합니다.")
        label = payload.get("label")
        if type(label) is not int or not 0 <= label <= 9:
            raise ValueError("레이블은 0~9 정수여야 합니다.")
        iterations = positive_int(payload.get("dlg_iterations", 2), "dlg_iterations")
        if iterations > 1000:
            raise ValueError("DLG 복원 반복 횟수는 1~1000이어야 합니다.")
        noise_small = finite_number(payload.get("noise_small", 0.01), "noise_small")
        noise_large = finite_number(payload.get("noise_large", 0.1), "noise_large")
        if noise_small < 0 or noise_large <= noise_small:
            raise ValueError("큰 노이즈 값은 작은 노이즈 값보다 커야 합니다.")
        initialization_seed = positive_int(
            payload.get("initialization_seed", self.config["seed"]),
            "initialization_seed",
            0,
        )
        registry = self.process_manager.client_registry()
        if not registry:
            raise RuntimeError("실행 중인 클라이언트가 없습니다.")
        registered_ids = {client["client_id"] for client in registry}
        requested_client_id = payload.get("dlg_client_id")
        if requested_client_id is None:
            dlg_client_id = None
        else:
            dlg_client_id = positive_int(requested_client_id, "dlg_client_id", 0)
            if dlg_client_id not in registered_ids:
                raise ValueError("선택한 DLG 클라이언트가 실행 중이 아닙니다.")
        return {
            "image": list(image),
            "label": label,
            "dlg_iterations": iterations,
            "noise_small": noise_small,
            "noise_large": noise_large,
            "dlg_client_id": dlg_client_id,
            "initialization_seed": initialization_seed,
        }

    def start_continuous_linked_experiments(
        self, cases: list[dict], payload: dict
    ) -> dict:
        """Run enabled FL cases, then selected DLG cases for their normal checkpoints."""
        with self.lock:
            if (
                self.single_round_active
                or self.state["status"] in ("running", "stopping")
                or self._continuous_is_active()
            ):
                raise RuntimeError("다른 실험이 실행 중입니다.")
            if self._sequential_runner() is not None:
                raise ValueError("순차 클라이언트 모드에서는 연합학습과 DLG를 연결하는 통합 실험을 실행할 수 없습니다.")
            if self.config.get("experiment_type") != "federated":
                raise ValueError("연결 실험은 연합학습 설정에서 시작해야 합니다.")
            if self.config["model_config"].get("architecture", MODEL_FORMAT) != MODEL_FORMAT:
                raise ValueError(
                    f"통합 실험의 DLG 단계는 {MODEL_FORMAT} 체크포인트를 지원합니다."
                )
            self._validate_config()
            server_process = self.process_manager.server_process
            if not server_process or server_process.poll() is not None:
                raise RuntimeError("중앙 서버가 실행 중이어야 합니다.")

            batch_id = (
                f"integrated-{datetime.now().strftime('%Y%m%d-%H%M%S')}-"
                f"{uuid.uuid4().hex[:6]}"
            )
            base_config = deepcopy(self.config)
            batch_dir = self.results_dir / batch_id
            federated_cases = self._prepare_continuous_cases(
                cases,
                batch_id,
                base_config,
                integrated_experiment_id=batch_id,
            )
            dlg_scenario_keys = (
                "attack",
                "attack_defense_noise_small",
                "attack_defense_noise_large",
            )
            dlg_scenario_key_set = set(dlg_scenario_keys)
            for case, config in zip(cases, federated_cases):
                enabled = case.get("enabled", True)
                if type(enabled) is not bool:
                    raise ValueError("통합 실험 활성화 설정은 참/거짓이어야 합니다.")
                default_dlg_scenarios = (
                    list(dlg_scenario_keys)
                    if config["continuous_scenario"]["security_scenario"] == "normal"
                    else []
                )
                dlg_scenarios = case.get("dlg_scenarios", default_dlg_scenarios)
                if (
                    not isinstance(dlg_scenarios, list)
                    or any(
                        not isinstance(scenario, str)
                        or scenario not in dlg_scenario_key_set
                        for scenario in dlg_scenarios
                    )
                    or len(set(dlg_scenarios)) != len(dlg_scenarios)
                ):
                    raise ValueError("통합 실험의 DLG 선택 설정이 올바르지 않습니다.")
                if (
                    config["continuous_scenario"]["security_scenario"] != "normal"
                    and dlg_scenarios
                ):
                    raise ValueError("DLG 실험은 정상 연합학습 실험에서만 선택할 수 있습니다.")
                config["continuous_enabled"] = enabled
                config["linked_dlg_scenarios"] = dlg_scenarios if enabled else []

            if not any(config["continuous_enabled"] for config in federated_cases):
                raise ValueError("통합 실험에서 하나 이상의 연합학습 실험을 활성화하세요.")
            has_dlg_cases = any(
                config["linked_dlg_scenarios"] for config in federated_cases
            )
            options = self._validate_linked_dlg_options(payload) if has_dlg_cases else None
            normal_cases = [
                config
                for config in federated_cases
                if config["continuous_scenario"]["security_scenario"] == "normal"
            ]
            total_cases = len(federated_cases) + len(normal_cases) * 3
            manifest_cases = [
                self._continuous_case_manifest(index, config, "pending")
                for index, config in enumerate(federated_cases, start=1)
            ]
            noise_small = options["noise_small"] if options else None
            noise_large = options["noise_large"] if options else None
            dlg_scenarios = [
                ("attack", "공격", False, 0.0),
                (
                    "attack_defense_noise_small",
                    "공격 + 방어 (노이즈 작음)",
                    True,
                    noise_small,
                ),
                (
                    "attack_defense_noise_large",
                    "공격 + 방어 (노이즈 큼)",
                    True,
                    noise_large,
                ),
            ]
            for parent_index, parent in enumerate(normal_cases, start=1):
                for scenario_key, scenario_label, defense_enabled, sigma in dlg_scenarios:
                    case_index = len(manifest_cases) + 1
                    experiment_id = self._linked_dlg_experiment_id(
                        batch_id, parent_index, scenario_key
                    )
                    manifest_cases.append(
                        {
                            "case_index": case_index,
                            "experiment_id": experiment_id,
                            "experiment_type": "dlg",
                            "name": (
                                f"{parent['continuous_scenario']['name']} · "
                                f"DLG {scenario_label}"
                            ),
                            "environment_template": parent["continuous_scenario"][
                                "environment_template"
                            ],
                            "environment_label": parent["continuous_scenario"][
                                "environment_label"
                            ],
                            "security_scenario": scenario_key,
                            "security_label": scenario_label,
                            "parent_experiment_id": parent["experiment_id"],
                            "enabled": (
                                parent["continuous_enabled"]
                                and scenario_key in parent["linked_dlg_scenarios"]
                            ),
                            "status": "pending",
                            "result_directory": f"cases/{experiment_id}",
                            "configuration": {
                                "noise_sigma": sigma,
                                "dlg_defense_enabled": defense_enabled,
                                "initialization_seed": (
                                    options["initialization_seed"] if options else None
                                ),
                                "original_label": options["label"] if options else None,
                            },
                        }
                    )

            self.process_manager.sync_client_registry()
            batch_dir.mkdir(parents=True, exist_ok=False)
            (batch_dir / "cases").mkdir()
            dlg_inputs_path = batch_dir / "dlg_inputs.json"
            if options is not None:
                dlg_inputs_path.write_text(
                    json.dumps(
                        {
                            "image": options["image"],
                            "label": options["label"],
                            "dlg_iterations": options["dlg_iterations"],
                            "noise_small": options["noise_small"],
                            "noise_large": options["noise_large"],
                            "dlg_client_id": options["dlg_client_id"],
                            "initialization_seed": options["initialization_seed"],
                        },
                        ensure_ascii=False,
                        indent=2,
                        allow_nan=False,
                    ),
                    encoding="utf-8",
                )
            manifest_path = batch_dir / "manifest.json"
            manifest = {
                "batch_id": batch_id,
                "experiment_type": "federated_dlg",
                "status": "running",
                "total_cases": total_cases,
                "current_case": 0,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
                "original_label": options["label"] if options else None,
                "original_image_sha256": (
                    hashlib.sha256(
                        bytes(round(pixel * 255) for pixel in options["image"])
                    ).hexdigest()
                    if options
                    else None
                ),
                "dlg_inputs_path": str(dlg_inputs_path) if options else None,
                "cases": manifest_cases,
            }
            self._write_continuous_manifest(manifest_path, manifest)
            for index, config in enumerate(federated_cases, start=1):
                self._write_continuous_experiment_info(index, config, total_cases)

            self.stop_event.clear()
            self.state.update(
                status="running",
                current_round=0,
                round_results=[],
                log_path=None,
                result_path=None,
                chart_path=None,
                global_model_export_path=None,
                continuous_experiment={
                    "batch_id": batch_id,
                    "experiment_type": "federated_dlg",
                    "status": "running",
                    "current_case": 0,
                    "total_cases": total_cases,
                    "current_case_name": "",
                    "manifest_path": str(manifest_path),
                    "cases": deepcopy(manifest_cases),
                },
                message=(
                    f"연합학습 {sum(config['continuous_enabled'] for config in federated_cases)}개와 "
                    f"연결 DLG {sum(len(config['linked_dlg_scenarios']) for config in federated_cases)}개를 실행합니다."
                ),
            )
            self.worker = threading.Thread(
                target=self._run_continuous_experiments,
                args=(federated_cases, manifest, manifest_path, base_config, options),
                daemon=True,
            )
            self.worker.start()
            return self.status()

    @staticmethod
    def _linked_dlg_experiment_id(
        batch_id: str, parent_index: int, scenario_key: str
    ) -> str:
        return f"{batch_id}-dlg-{parent_index:02d}-{scenario_key}"

    def _prepare_continuous_cases(
        self,
        cases: list[dict],
        batch_id: str,
        base_config: dict,
        *,
        integrated_experiment_id: str | None = None,
    ) -> list[dict]:
        if not isinstance(cases, list) or len(cases) != CONTINUOUS_CASE_COUNT:
            raise ValueError(
                f"연속 실험은 {CONTINUOUS_CASE_COUNT}개 조합을 모두 포함해야 합니다."
            )
        expected_pairs = {
            (environment, security)
            for environment in CONTINUOUS_ENVIRONMENTS
            for security in CONTINUOUS_SECURITY_SCENARIOS
        }
        prepared = []
        seen_pairs = set()
        for index, item in enumerate(cases, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"{index}번 연속 실험 설정 형식이 올바르지 않습니다.")
            environment_key = item.get("environment_template")
            security_key = item.get("security_scenario")
            pair = (environment_key, security_key)
            if pair not in expected_pairs or pair in seen_pairs:
                raise ValueError(
                    "연속 실험은 환경·보안 조합을 한 번씩 모두 포함해야 합니다."
                )
            seen_pairs.add(pair)
            environment = CONTINUOUS_ENVIRONMENTS[environment_key]
            security = CONTINUOUS_SECURITY_SCENARIOS[security_key]
            name = item.get(
                "name", f"{environment['label']} · {security['label']}"
            )
            if not isinstance(name, str) or not name.strip() or len(name) > 80:
                raise ValueError(f"{index}번 실험 이름은 1~80자로 입력하세요.")

            participation_rate = finite_number(
                item.get("participation_rate", environment["participation_rate"]),
                "participation_rate",
                positive=True,
            )
            if participation_rate > 1:
                raise ValueError("참여율은 0 초과 1 이하여야 합니다.")
            delay_clients = item.get("delay_clients", environment["delay_clients"])
            if (
                not isinstance(delay_clients, list)
                or len(set(delay_clients)) != len(delay_clients)
                or any(
                    type(client_id) is not int
                    or not 0 <= client_id < self.client_count
                    for client_id in delay_clients
                )
            ):
                raise ValueError(f"{index}번 지연 클라이언트 설정이 올바르지 않습니다.")
            distribution = item.get("data_distribution", environment["data_distribution"])
            if distribution not in {"iid", "non_iid"}:
                raise ValueError(f"{index}번 데이터 분포 설정이 올바르지 않습니다.")
            attack_enabled = item.get("attack_enabled", security["attack_enabled"])
            defense_enabled = item.get("defense_enabled", security["defense_enabled"])
            if not isinstance(attack_enabled, bool) or not isinstance(defense_enabled, bool):
                raise ValueError(f"{index}번 공격·방어 설정은 참/거짓이어야 합니다.")
            default_defense = security.get(
                "defense", base_config.get("defense", "norm_clipping")
            )
            if default_defense == "none":
                default_defense = "norm_clipping"
            defense = item.get("defense", default_defense)
            if defense not in {"norm_clipping", "coordinate_median"}:
                raise ValueError(f"{index}번 방어 방식이 올바르지 않습니다.")
            attack_scale = finite_number(
                item.get("attack_scale", base_config["attack_scale"]), "attack_scale"
            )
            num_rounds = positive_int(
                item.get("num_rounds", base_config["num_rounds"]), "num_rounds"
            )
            seed = positive_int(item.get("seed", base_config["seed"]), f"{index}번 seed", 0)
            round_timeout = finite_number(
                item.get("round_timeout", base_config["round_timeout"]),
                f"{index}번 round_timeout",
                positive=True,
            )
            malicious_clients = item.get(
                "malicious_clients", base_config["malicious_clients"]
            )
            if (
                not isinstance(malicious_clients, list)
                or len(malicious_clients) > self.client_count
                or any(
                    type(client_id) is not int
                    or not 0 <= client_id < self.client_count
                    for client_id in malicious_clients
                )
                or len(set(malicious_clients)) != len(malicious_clients)
            ):
                raise ValueError(f"{index}번 악성 클라이언트 후보 설정이 올바르지 않습니다.")
            round_configs = item.get("round_configs", [])
            if not isinstance(round_configs, list) or len(round_configs) > num_rounds:
                raise ValueError(f"{index}번 라운드별 설정 수가 라운드 수와 맞지 않습니다.")
            self._validate_continuous_round_configs(round_configs, index)
            if (
                len(malicious_clients) < 2
                and (
                    attack_enabled
                    or any(
                        config.get("attack_enabled", attack_enabled)
                        for config in round_configs
                    )
                )
            ):
                raise ValueError(f"{index}번 공격에는 악성 클라이언트 후보가 2개 이상 필요합니다.")
            training_config = {
                key: item.get(key, base_config[key])
                for key in (
                    "local_epochs",
                    "batch_size",
                    "learning_rate",
                    "device",
                    "max_train_samples",
                    "max_test_samples",
                )
            }

            experiment_id = (
                f"{batch_id}-{environment_key}-{security_key}"
            )
            if len(experiment_id) > 100:
                raise ValueError("자동 생성된 실험 ID가 허용 길이를 초과했습니다.")
            config = {
                **base_config,
                "experiment_id": experiment_id,
                "experiment_type": "federated",
                "num_rounds": num_rounds,
                "seed": seed,
                "round_timeout": round_timeout,
                **training_config,
                "malicious_clients": malicious_clients,
                "round_configs": round_configs,
                "participation_rate": participation_rate,
                "delay_clients": delay_clients,
                "data_distribution": distribution,
                "attack_enabled": attack_enabled,
                "attack_scale": attack_scale,
                "defense_enabled": defense_enabled,
                "defense": defense,
                "continuous_batch_id": batch_id,
                "continuous_case_index": index,
                "continuous_case_count": CONTINUOUS_CASE_COUNT,
                "continuous_scenario": {
                    "name": name.strip(),
                    "environment_template": environment_key,
                    "environment_label": environment["label"],
                    "security_scenario": security_key,
                    "security_label": security["label"],
                },
            }
            if integrated_experiment_id is not None:
                config["integrated_experiment_id"] = integrated_experiment_id
            output_dir = experiment_output_directory(self.results_dir, config)
            if output_dir.exists():
                raise RuntimeError(f"실험 ID 결과 폴더가 이미 존재합니다: {experiment_id}")

            self._validate_config_for_continuous_case(config, index)
            prepared.append(config)
        if seen_pairs != expected_pairs:
            raise ValueError("연속 실험에서 환경·보안 조합이 누락되었습니다.")
        return prepared

    def _validate_continuous_round_configs(self, round_configs: list, case_index: int):
        for round_index, config in enumerate(round_configs, start=1):
            if not isinstance(config, dict):
                raise ValueError(
                    f"{case_index}번 실험의 {round_index}라운드 설정 형식이 올바르지 않습니다."
                )
            if "participation_rate" in config:
                participation = finite_number(
                    config["participation_rate"],
                    f"{case_index}번 {round_index}라운드 참여율",
                    positive=True,
                )
                if participation > 1:
                    raise ValueError("라운드 참여율은 0 초과 1 이하여야 합니다.")
            for key in ("attack_enabled", "defense_enabled"):
                if key in config and not isinstance(config[key], bool):
                    raise ValueError(
                        f"{case_index}번 {round_index}라운드 {key} 설정이 올바르지 않습니다."
                    )
            if "delay_clients" in config:
                delay_clients = config["delay_clients"]
                if (
                    not isinstance(delay_clients, list)
                    or any(
                        type(client_id) is not int
                        or not 0 <= client_id < self.client_count
                        for client_id in delay_clients
                    )
                    or len(set(delay_clients)) != len(delay_clients)
                ):
                    raise ValueError(
                        f"{case_index}번 {round_index}라운드 지연 클라이언트 설정이 올바르지 않습니다."
                    )
            if "defense" in config and config["defense"] not in {
                "norm_clipping",
                "coordinate_median",
            }:
                raise ValueError(
                    f"{case_index}번 {round_index}라운드 방어 방식이 올바르지 않습니다."
                )

    def _validate_config_for_continuous_case(self, config: dict, index: int):
        TrainingSettings.from_dict(config)
        finite_number(config["round_timeout"], f"{index}번 round_timeout", positive=True)
        positive_int(config["seed"], f"{index}번 seed", 0)

    @staticmethod
    def _continuous_case_manifest(index: int, config: dict, status: str) -> dict:
        scenario = config["continuous_scenario"]
        manifest_case = {
            "case_index": index,
            "experiment_id": config["experiment_id"],
            "experiment_type": config["experiment_type"],
            "name": scenario["name"],
            "environment_template": scenario["environment_template"],
            "environment_label": scenario["environment_label"],
            "security_scenario": scenario["security_scenario"],
            "security_label": scenario["security_label"],
            "status": status,
            "result_directory": (
                f"cases/{config['experiment_id']}"
                if config.get("integrated_experiment_id")
                else config["experiment_id"]
            ),
        }
        if "continuous_enabled" in config:
            manifest_case["enabled"] = config["continuous_enabled"]
            manifest_case["dlg_scenarios"] = list(
                config.get("linked_dlg_scenarios", [])
            )
        if config["experiment_type"] == "dlg":
            manifest_case["configuration"] = {
                "dlg_iterations": config["dlg_iterations"],
                "dlg_initialization_seed": config.get(
                    "dlg_initialization_seed", config.get("seed", 42) + 1
                ),
                "dlg_client_id": config["dlg_client_id"],
                "dlg_defense_enabled": config["dlg_defense_enabled"],
                "dlg_noise_sigma": config["dlg_noise_sigma"],
                "use_pretrained_global_model": True,
                "checkpoint_hash": config["pretrained_global_model"]["initial_model_hash"],
                "original_label": config["dlg_label"],
                "original_image_sha256": hashlib.sha256(
                    bytes(round(pixel * 255) for pixel in config["dlg_image"])
                ).hexdigest(),
            }
        else:
            manifest_case["configuration"] = {
                key: config[key]
                for key in (
                    "num_rounds",
                    "seed",
                    "model_config",
                    "optimizer",
                    "momentum",
                    "weight_decay",
                    "local_epochs",
                    "batch_size",
                    "learning_rate",
                    "device",
                    "round_timeout",
                    "max_train_samples",
                    "max_test_samples",
                    "participation_rate",
                    "delay_clients",
                    "data_distribution",
                    "attack_enabled",
                    "attack_scale",
                    "malicious_clients",
                    "defense_enabled",
                    "defense",
                    "round_configs",
                )
            }
            manifest_case["configuration"]["augmentation"] = config.get("augmentation", "none")
        return manifest_case

    def _write_continuous_experiment_info(
        self, index: int, config: dict, total_cases: int
    ):
        experiment_dir = experiment_output_directory(self.results_dir, config)
        experiment_dir.mkdir(parents=True, exist_ok=True)
        stored_config = {
            key: value
            for key, value in config.items()
            if key not in {"pretrained_global_model", "dlg_image"}
        }
        if config.get("experiment_type") == "dlg":
            stored_config["pretrained_global_model_hash"] = config[
                "pretrained_global_model"
            ]["initial_model_hash"]
            stored_config["dlg_image_sha256"] = hashlib.sha256(
                bytes(round(pixel * 255) for pixel in config["dlg_image"])
            ).hexdigest()
        info = {
            "experiment_id": config["experiment_id"],
            "experiment_type": config["experiment_type"],
            "batch_id": config["continuous_batch_id"],
            "case_index": index,
            "case_count": total_cases,
            "scenario": config["continuous_scenario"],
            "configuration": stored_config,
            "data_split": self._data_split_snapshot(),
        }
        (experiment_dir / "experiment_info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    def _data_split_snapshot(self) -> dict | None:
        data_manager = getattr(self, "data_manager", None)
        if data_manager is None:
            return None
        snapshot = data_manager.status()
        if not snapshot.get("configured"):
            return None
        manifest_path = snapshot.get("split_manifest_path")
        manifest = (
            json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            if manifest_path and Path(manifest_path).is_file()
            else {}
        )
        return {
            "seed": snapshot.get("seed"),
            "split_id": snapshot.get("split_id"),
            "distribution": snapshot.get("distribution"),
            "source_dir": snapshot["test_range"]["source_dir"],
            "test_range": snapshot["test_range"],
            "client_ranges": snapshot["client_ranges"],
            "client_class_counts": snapshot.get("client_class_counts", []),
            "client_sample_counts": snapshot.get(
                "client_sample_counts",
                [
                    {
                        "client_id": item["client_id"],
                        "num_samples": item["num_samples"],
                    }
                    for item in snapshot.get("client_class_counts", [])
                ],
            ),
            "training_image_set": snapshot.get(
                "training_image_set", manifest.get("training_image_set")
            ),
            "comparison_protocol": manifest.get("comparison_protocol"),
            "file_sha256": manifest.get("file_sha256", {}),
            "manifest_path": snapshot.get("split_manifest_path"),
            **{key: snapshot[key] for key in (
                "data_protocol", "scope", "validation_range", "final_test_range", "evaluation_sets"
            ) if snapshot.get(key) is not None},
        }

    def _write_experiment_info(
        self,
        config: dict,
        *,
        replay_of: dict | None = None,
        data_split: dict | None = None,
    ):
        experiment_dir = experiment_output_directory(self.results_dir, config)
        experiment_dir.mkdir(parents=True, exist_ok=True)
        stored_config = {
            key: value
            for key, value in config.items()
            if key not in {"pretrained_global_model", "dlg_image"}
        }
        info = {
            "experiment_id": config["experiment_id"],
            "experiment_type": config.get("experiment_type", "federated"),
            "configuration": stored_config,
            "data_split": data_split or self._data_split_snapshot(),
            "replay_of": replay_of,
        }
        if config.get("pretrained_global_model") is not None:
            info["pretrained_global_model_hash"] = config[
                "pretrained_global_model"
            ].get("initial_model_hash")
        if config.get("dlg_image"):
            info["dlg_image_sha256"] = hashlib.sha256(
                bytes(round(pixel * 255) for pixel in config["dlg_image"])
            ).hexdigest()
        info_path = experiment_dir / "experiment_info.json"
        if info_path.is_file():
            previous_info = json.loads(info_path.read_text(encoding="utf-8"))
            if info["data_split"] is None:
                info["data_split"] = previous_info.get("data_split")
            info = {**previous_info, **info}
        info_path.write_text(
            json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    def _find_experiment_output_directory(self, experiment_id: str) -> Path:
        direct_directory = self.results_dir / experiment_id
        if direct_directory.exists():
            return direct_directory
        nested_directories = [
            path
            for path in self.results_dir.glob(
                f"integrated-*/cases/{experiment_id}"
            )
            if path.resolve().is_relative_to(self.results_dir.resolve())
        ]
        if len(nested_directories) > 1:
            raise RuntimeError(f"실험 ID 결과 폴더가 여러 개 있습니다: {experiment_id}")
        return nested_directories[0] if nested_directories else direct_directory

    def replay_round(self, experiment_id: str, round_id: int) -> dict:
        """저장된 설정·분할·라운드 시작 모델로 한 라운드를 새 실험으로 재실행한다."""
        positive_int(round_id, "round")
        if not isinstance(experiment_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,100}", experiment_id
        ):
            raise ValueError("실험 ID 형식이 올바르지 않습니다.")
        source_dir = self._find_experiment_output_directory(experiment_id)
        if not source_dir.resolve().is_relative_to(self.results_dir.resolve()):
            raise ValueError("실험 결과 경로가 올바르지 않습니다.")
        info_path = source_dir / "experiment_info.json"
        if info_path.is_file():
            saved_info = json.loads(info_path.read_text(encoding="utf-8"))
            if saved_info.get("experiment_type") == "dlg":
                return self.replay_dlg(experiment_id, saved_info)
        result_path = source_dir / "rounds" / f"round_{round_id:03d}.json"
        if not info_path.is_file() or not result_path.is_file():
            raise FileNotFoundError("저장된 실험 설정 또는 라운드 로그가 없습니다.")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        split = info.get("data_split")
        if not split:
            raise ValueError("재실행에 필요한 데이터 분할 스냅샷이 없습니다.")
        source_root = (PROJECT_ROOT_PATH / split["source_dir"]).resolve()
        for relative_path, expected_hash in split.get("file_sha256", {}).items():
            dataset_path = (source_root / relative_path).resolve()
            if not dataset_path.is_relative_to(source_root) or not dataset_path.is_file():
                raise ValueError("저장된 데이터 분할 파일을 찾을 수 없거나 경로가 올바르지 않습니다.")
            actual_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                raise ValueError(f"재실행 데이터가 변경되었습니다: {relative_path}")
        model_path = Path(saved.get("start_checkpoint", ""))
        if (
            not model_path.resolve().is_relative_to(source_dir.resolve())
            or not model_path.is_file()
        ):
            raise FileNotFoundError("라운드 시작 모델 체크포인트가 없습니다.")
        sequential = saved["round_config"].get("client_execution") == "sequential"
        if sequential and self._sequential_runner() is None:
            raise ValueError("순차 라운드 재실행에는 --sequential-clients가 필요합니다.")
        model = load_model_checkpoint(model_path, tensor_payload=True) if sequential else load_model_checkpoint(model_path)
        if model.get("model_hash") != saved.get("start_model_hash"):
            raise ValueError("라운드 체크포인트 해시가 저장된 로그와 다릅니다.")
        if sequential:
            return self._replay_sequential_round(experiment_id, round_id, info, saved, model)

        rest = self.rest_client
        server_url = self.process_manager.server_url()
        rest.post_json(
            f"{server_url}/api/dataset/range",
            split["test_range"],
        )
        ranges_by_client = {
            item["client_id"]: item for item in split["client_ranges"]
        }
        for client_id in range(self.client_count):
            rest.post_json(
                f"{self.process_manager.client_url(client_id)}/api/dataset/range",
                {
                    "source_dir": split["source_dir"],
                    **{
                        key: ranges_by_client[client_id].get(key, [])
                        for key in ("ranges", "indices_by_file")
                    },
                },
            )

        replay_id = f"{experiment_id[:60]}-replay-r{round_id}-{uuid.uuid4().hex[:8]}"
        configuration = deepcopy(info["configuration"])
        configuration.pop("integrated_experiment_id", None)
        configuration.update(
            experiment_id=replay_id,
            seed=saved["round_config"]["seed"],
        )
        self.update_config(configuration)
        self._write_experiment_info(
            self.get_config(),
            replay_of={"experiment_id": experiment_id, "round": round_id},
            data_split=split,
        )
        replay_payload = {
            **saved["round_config"],
            "experiment_id": replay_id,
            "round": round_id,
            "seed": saved["round_config"]["seed"],
            "initial_global_model": model,
            "nums_clients": self.client_count,
            "experiment_manager_url": self.process_manager.manager_url(),
        }
        return self.execute_single_round(round_id, replay_payload)

    def _replay_sequential_round(self, experiment_id: str, round_id: int, info: dict, saved: dict, model: dict) -> dict:
        runner = self._sequential_runner()
        split = info["data_split"]
        saved_config = saved["round_config"]
        expected = sequential_round_schedule(saved_config, runner.clients)
        plan = saved_config.get("sequential_schedule", expected)
        source_schedule = self._find_experiment_output_directory(experiment_id) / "round_schedule.json"
        if source_schedule.is_file():
            schedule = json.loads(source_schedule.read_text(encoding="utf-8"))
            if schedule["registered_clients"] != sorted(runner.clients) or sum(row == plan for row in schedule["rounds"]) != 1:
                raise ValueError("저장된 실행 일정이 라운드 설정과 다릅니다.")
        if (
            plan != expected or plan["selected_clients"] != saved["selected_clients"]
            or model["model_version"] != saved.get("start_model_version", model["model_version"])
        ):
            raise ValueError("저장된 라운드 일정 또는 시작 모델 버전이 일치하지 않습니다.")
        assignments = {row["client_id"]: row for row in split["client_ranges"]}
        if set(assignments) != set(runner.clients) or len(split["client_ranges"]) != len(assignments):
            raise ValueError("저장된 데이터 배정과 실행기의 클라이언트가 일치하지 않습니다.")
        replay_id = f"{experiment_id[:60]}-replay-r{round_id}-{uuid.uuid4().hex[:8]}"
        configuration = {**info["configuration"], **TrainingSettings.from_dict(saved_config).to_dict(),
                         "experiment_id": replay_id, "seed": saved_config["seed"], "num_rounds": round_id,
                         "round_configs": [], "round_timeout": saved_config["round_timeout"]}
        configuration.pop("integrated_experiment_id", None)
        data = dict(split.get("validation_range") or split["test_range"])
        if split.get("final_test_range"):
            data["final_test_range"] = split["final_test_range"]
        with self.lock:
            self.update_config(configuration)
            self.rest_client.post_json(f"{self.process_manager.server_url()}/api/dataset/range", data)
            runner.configure_datasets(split["source_dir"], [
                {key: assignments[client_id][key] for key in ("ranges", "indices_by_file") if key in assignments[client_id]}
                for client_id in sorted(runner.clients)
            ])
            self.process_manager.sync_client_registry()
            self._write_experiment_info(self.config, replay_of={"experiment_id": experiment_id, "round": round_id}, data_split=split)
            self._schedule_path(self.config).write_text(json.dumps({
                "seed": saved_config["seed"], "registered_clients": sorted(runner.clients), "rounds": [plan],
            }, indent=2), encoding="utf-8")
            return self._begin_run(first_round=round_id, saved_round_config=saved_config, initial_model=model)

    def replay_dlg(self, experiment_id: str, info: dict | None = None) -> dict:
        """저장된 DLG 체크포인트·원본 이미지·레이블로 복원 공격을 재실행한다."""
        if not isinstance(experiment_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,100}", experiment_id
        ):
            raise ValueError("실험 ID 형식이 올바르지 않습니다.")
        source_dir = self._find_experiment_output_directory(experiment_id)
        if not source_dir.resolve().is_relative_to(self.results_dir.resolve()):
            raise ValueError("실험 결과 경로가 올바르지 않습니다.")
        info = info or json.loads(
            (source_dir / "experiment_info.json").read_text(encoding="utf-8")
        )
        input_path = source_dir / "dlg_inputs.json"
        result_path = source_dir / "dlg_result.json"
        model_path = source_dir / "inputs" / "model.pt"
        if not input_path.is_file() or not result_path.is_file() or not model_path.is_file():
            raise FileNotFoundError("DLG 재실행에 필요한 입력·모델 파일이 없습니다.")
        dlg_input = json.loads(input_path.read_text(encoding="utf-8"))
        prior_result = json.loads(result_path.read_text(encoding="utf-8"))
        model = load_model_checkpoint(model_path)
        if model.get("model_hash") and model["model_hash"] != dlg_input.get("checkpoint_hash"):
            raise ValueError("저장된 DLG 체크포인트 해시가 입력 기록과 다릅니다.")
        replay_id = f"{experiment_id[:60]}-replay-{uuid.uuid4().hex[:8]}"
        configuration = deepcopy(info.get("configuration", {}))
        configuration.pop("integrated_experiment_id", None)
        configuration.update(
            experiment_id=replay_id,
            experiment_type="dlg",
            use_pretrained_global_model=True,
            pretrained_model_format="json",
            pretrained_global_model=model,
            dlg_image=dlg_input["image"],
            dlg_label=dlg_input["label"],
            dlg_client_id=prior_result["client_id"],
            dlg_iterations=dlg_input["dlg_iterations"],
            dlg_initialization_seed=dlg_input.get(
                "reconstruction_initialization_seed",
                int(configuration.get("seed", 42)) + int(prior_result["round"]),
            ),
            dlg_noise_sigma=dlg_input["noise_sigma"],
            dlg_defense_enabled=dlg_input["defense_enabled"],
            continuous_dlg=True,
            round_configs=[],
        )
        with self.lock:
            if (
                self.single_round_active
                or self.state["status"] in {"running", "stopping"}
                or self._continuous_is_active()
            ):
                raise RuntimeError("다른 실험이 실행 중입니다.")
            self.config = {**self.config, **configuration}
            self._validate_config()
        self._write_experiment_info(
            self.get_config(),
            replay_of={"experiment_id": experiment_id, "round": prior_result["round"]},
            data_split=info.get("data_split"),
        )
        self._save_dlg_replay_inputs(replay_id, model, dlg_input)
        return self.execute_single_round(
            prior_result["round"],
            {
                "experiment_id": replay_id,
                "round": prior_result["round"],
                "round_type": "dlg",
                "seed": configuration["seed"],
            },
        )

    def _save_dlg_replay_inputs(
        self,
        experiment_id: str,
        model: dict,
        dlg_input: dict,
        config: dict | None = None,
    ):
        output_config = config or {"experiment_id": experiment_id}
        experiment_dir = experiment_output_directory(self.results_dir, output_config)
        model_path = experiment_dir / "inputs" / "model.pt"
        save_model_checkpoint(model, model_path)
        image_bytes = bytes(round(pixel * 255) for pixel in dlg_input["image"])
        (experiment_dir / "dlg_inputs.json").write_text(
            json.dumps(
                {
                    **dlg_input,
                    "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                    "model_checkpoint": str(model_path),
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _write_continuous_manifest(path: Path, manifest: dict):
        temporary_path = path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        temporary_path.replace(path)

    def _run_continuous_experiments(
        self,
        cases: list[dict],
        manifest: dict,
        manifest_path: Path,
        base_config: dict,
        linked_dlg_options: dict | None = None,
    ):
        try:
            for index, config in enumerate(cases, start=1):
                if self.stop_event.is_set():
                    break
                if not config.get("continuous_enabled", True):
                    skipped_case = manifest["cases"][index - 1]
                    skipped_case["status"] = "skipped"
                    skipped_case["message"] = (
                        "사용자 설정에서 비활성화되어 건너뛰었습니다."
                    )
                    manifest["current_case"] = index
                    with self.lock:
                        batch = self.state.get("continuous_experiment")
                        if batch:
                            batch["current_case"] = index
                            batch["cases"][index - 1] = deepcopy(skipped_case)
                    self._write_continuous_manifest(manifest_path, manifest)
                    continue
                completed = self._run_continuous_case(
                    config, index, manifest, manifest_path
                )
                if not completed and not self.stop_event.is_set():
                    runtime_logger.warning(
                        "continuous case failed; continuing batch batch=%s case=%s experiment=%s",
                        manifest.get("batch_id"),
                        index,
                        config["experiment_id"],
                    )

            if (
                manifest.get("experiment_type") == "federated_dlg"
                and not self.stop_event.is_set()
            ):
                normal_cases = [
                    config
                    for config in cases
                    if config["continuous_scenario"]["security_scenario"] == "normal"
                ]
                for parent_index, parent in enumerate(normal_cases, start=1):
                    if self.stop_event.is_set():
                        break
                    parent_case = manifest["cases"][
                        parent["continuous_case_index"] - 1
                    ]
                    if parent_case["status"] != "completed":
                        self._skip_linked_dlg_cases(
                            parent,
                            manifest,
                            manifest_path,
                            "선행 연합학습 케이스가 완료되지 않아 DLG를 건너뛰었습니다.",
                        )
                        continue
                    selected_scenarios = set(
                        parent.get("linked_dlg_scenarios", [])
                    )
                    if not selected_scenarios:
                        self._skip_linked_dlg_cases(
                            parent,
                            manifest,
                            manifest_path,
                            "사용자 설정에서 모든 연결 DLG 실험이 비활성화되어 건너뛰었습니다.",
                        )
                        continue
                    if linked_dlg_options is None:
                        raise RuntimeError("선택된 DLG 실험의 설정을 찾을 수 없습니다.")
                    self._skip_unselected_linked_dlg_cases(
                        parent,
                        selected_scenarios,
                        manifest,
                        manifest_path,
                    )
                    manifest["current_case"] = len(cases) + (
                        parent_index - 1
                    ) * 3 + 1
                    dlg_cases = self._prepare_linked_dlg_cases(
                        parent,
                        parent_index,
                        len(cases) + 1,
                        linked_dlg_options,
                        base_config,
                    )
                    for config in dlg_cases:
                        case_index = config["continuous_case_index"]
                        manifest["cases"][case_index - 1] = (
                            self._continuous_case_manifest(
                                case_index, config, "pending"
                            )
                        )
                        manifest["cases"][case_index - 1]["enabled"] = True
                        manifest["cases"][case_index - 1][
                            "parent_experiment_id"
                        ] = parent["experiment_id"]
                        with self.lock:
                            self.state["continuous_experiment"]["cases"][
                                case_index - 1
                            ] = deepcopy(manifest["cases"][case_index - 1])
                        self._write_continuous_manifest(manifest_path, manifest)
                        if not self._run_continuous_case(
                            config, case_index, manifest, manifest_path
                        ) and self.stop_event.is_set():
                            break
                    if self.stop_event.is_set():
                        break

            stopped = self.stop_event.is_set()
            failed = any(case["status"] == "failed" for case in manifest["cases"]) or (
                not stopped
                and any(
                    case["status"] in {"pending", "running"}
                    for case in manifest["cases"]
                )
            )
            failed_count = sum(case["status"] == "failed" for case in manifest["cases"])
            skipped_count = sum(case["status"] == "skipped" for case in manifest["cases"])
            pending_count = sum(case["status"] == "pending" for case in manifest["cases"])
            final_status = "stopped" if stopped else "failed" if failed else "completed"
            manifest["status"] = final_status
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            self._write_continuous_manifest(manifest_path, manifest)
            with self.lock:
                self.config = deepcopy(base_config)
                self.state.update(
                    status=final_status,
                    message=(
                        "연속 실험이 중단되었습니다."
                        if stopped
                        else (
                            "연속 실험 실행을 마쳤습니다. "
                            f"실패 {failed_count}개, 의존성 건너뜀 {skipped_count}개, "
                            f"미실행 {pending_count}개입니다."
                        )
                        if failed
                        else f"연속 실험 {manifest['total_cases']}개가 모두 완료되었습니다."
                    ),
                )
                batch_state = self.state["continuous_experiment"]
                batch_state["status"] = final_status
                batch_state["cases"] = deepcopy(manifest["cases"])
        except Exception as exc:
            current_index = int(manifest.get("current_case", 0))
            runtime_logger.exception("manager batch failed batch=%s case=%s", manifest.get("batch_id"), current_index)
            for case in manifest["cases"]:
                if case["status"] == "running":
                    case["status"] = "failed"
                    case["message"] = str(exc)
                    break
            else:
                if 1 <= current_index <= len(manifest["cases"]):
                    current_case = manifest["cases"][current_index - 1]
                    if current_case["status"] == "pending":
                        current_case["status"] = "failed"
                        current_case["message"] = str(exc)
            manifest["status"] = "failed"
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            manifest["error"] = str(exc)
            with self.lock:
                self.config = deepcopy(base_config)
                self.state.update(status="failed", message=f"연속 실험 실패: {exc}")
                batch_state = self.state.get("continuous_experiment")
                if batch_state:
                    batch_state["status"] = "failed"
                    batch_state["cases"] = deepcopy(manifest["cases"])
                    if 1 <= current_index <= len(manifest["cases"]):
                        batch_state["current_case"] = current_index
                        batch_state["current_case_name"] = manifest["cases"][current_index - 1]["name"]
            try:
                self._write_continuous_manifest(manifest_path, manifest)
            except OSError:
                runtime_logger.exception("manager could not persist failed batch manifest path=%s", manifest_path)

    def _skip_linked_dlg_cases(
        self,
        parent: dict,
        manifest: dict,
        manifest_path: Path,
        reason: str,
    ) -> None:
        for case in manifest["cases"]:
            if case.get("parent_experiment_id") != parent["experiment_id"]:
                continue
            case["status"] = "skipped"
            case["message"] = reason
            with self.lock:
                batch = self.state.get("continuous_experiment")
                if batch and case["case_index"] <= len(batch["cases"]):
                    batch["cases"][case["case_index"] - 1] = deepcopy(case)
        self._write_continuous_manifest(manifest_path, manifest)

    def _skip_unselected_linked_dlg_cases(
        self,
        parent: dict,
        selected_scenarios: set[str],
        manifest: dict,
        manifest_path: Path,
    ) -> None:
        for case in manifest["cases"]:
            if (
                case.get("parent_experiment_id") != parent["experiment_id"]
                or case.get("security_scenario") in selected_scenarios
            ):
                continue
            case["status"] = "skipped"
            case["message"] = "사용자 설정에서 비활성화되어 건너뛰었습니다."
            with self.lock:
                batch = self.state.get("continuous_experiment")
                if batch and case["case_index"] <= len(batch["cases"]):
                    batch["cases"][case["case_index"] - 1] = deepcopy(case)
        self._write_continuous_manifest(manifest_path, manifest)

    def _run_continuous_case(
        self, config: dict, index: int, manifest: dict, manifest_path: Path
    ) -> bool:
        if self.stop_event.is_set():
            return False
        manifest["current_case"] = index
        if config["experiment_type"] == "federated":
            data_manager = getattr(self, "data_manager", None)
            if data_manager is not None:
                data_manager.distribute(
                    seed=config["seed"],
                    distribution=config["data_distribution"],
                    **({"data_protocol": E32_DATA_PROTOCOL} if self._uses_e32_data(config) else {}),
                )
        self._write_continuous_experiment_info(
            index, config, manifest["total_cases"]
        )
        name = config["continuous_scenario"]["name"]
        with self.lock:
            self.config = deepcopy(config)
            self.processed_rounds.clear()
            self.advanced_rounds.clear()
            self.malicious_clients_by_round.clear()
            self.dlg_participant_by_round.clear()
            self.dlg_images_by_round.clear()
            self.dlg_labels_by_round.clear()
            self.dlg_results_by_round.clear()
            self.dlg_checkpoints_by_round.clear()
            self.state.update(
                status="running",
                current_round=0,
                round_results=[],
                log_path=None,
                result_path=None,
                chart_path=None,
                global_model_export_path=None,
                message=f"연속 실험 {index}/{manifest['total_cases']}: {name}",
            )
            batch_state = self.state["continuous_experiment"]
            batch_state.update(
                status="running",
                current_case=index,
                current_case_name=name,
            )
            batch_state["cases"][index - 1]["status"] = "running"
        manifest["cases"][index - 1]["status"] = "running"
        self._write_continuous_manifest(manifest_path, manifest)
        self._start_round(config, 1)
        while True:
            with self.lock:
                case_status = self.state["status"]
            if case_status in {"completed", "failed", "stopped"}:
                break
            if self.stop_event.is_set():
                break
            time.sleep(0.1)
        with self.lock:
            case_status = self.state["status"]
            case_message = self.state["message"]
        case_manifest = manifest["cases"][index - 1]
        case_manifest["status"] = (
            "stopped" if self.stop_event.is_set() else case_status
        )
        case_manifest["message"] = case_message
        result_name = (
            "dlg_result.json"
            if config["experiment_type"] == "dlg"
            else "results.json"
        )
        experiment_dir = experiment_output_directory(self.results_dir, config)
        result_path = experiment_dir / result_name
        case_manifest["result_path"] = (
            f"cases/{config['experiment_id']}/{result_name}"
            if config.get("integrated_experiment_id")
            else str(result_path)
        )
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if config["experiment_type"] == "dlg":
                case_manifest["mse"] = result.get("mse")
                case_manifest["noise_sigma"] = result.get("noise_sigma", 0.0)
                case_manifest["iterations"] = result.get("iterations")
                case_manifest["reconstruction_initial_image_sha256"] = result.get(
                    "reconstruction_initial_image_sha256"
                )
            else:
                rounds = result.get("round_results", [])
                if rounds:
                    case_manifest["accuracy"] = rounds[-1].get("accuracy")
                    case_manifest["loss"] = rounds[-1].get("loss")
        with self.lock:
            self.state["continuous_experiment"]["cases"][index - 1] = deepcopy(
                case_manifest
            )
        self._write_continuous_manifest(manifest_path, manifest)
        return not self.stop_event.is_set() and case_status == "completed"

    def _prepare_linked_dlg_cases(
        self,
        parent: dict,
        parent_index: int,
        first_case_index: int,
        options: dict,
        base_config: dict,
    ) -> list[dict]:
        checkpoint_path = (
            experiment_output_directory(self.results_dir, parent)
            / "global_model_for_dlg.json"
        )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"DLG 체크포인트를 찾을 수 없습니다: {checkpoint_path}"
            )
        checkpoint = parse_pretrained_global_model(
            checkpoint_path.read_text(encoding="utf-8"),
            "json",
            base_config["model_config"],
        )
        scenarios = [
            ("attack", "공격", False, 0.0),
            (
                "attack_defense_noise_small",
                "공격 + 방어 (노이즈 작음)",
                True,
                options["noise_small"],
            ),
            (
                "attack_defense_noise_large",
                "공격 + 방어 (노이즈 큼)",
                True,
                options["noise_large"],
            ),
        ]
        registry = self.process_manager.client_registry()
        registered_ids = sorted(item["client_id"] for item in registry)
        client_id = options["dlg_client_id"]
        if client_id is None:
            client_id = random.Random(
                options["initialization_seed"] + parent_index
            ).choice(registered_ids)
        parent_scenario = parent["continuous_scenario"]
        total_linked_cases = (
            CONTINUOUS_CASE_COUNT + len(CONTINUOUS_ENVIRONMENTS) * len(scenarios)
        )
        prepared = []
        for offset, (key, label, defense_enabled, sigma) in enumerate(
            scenarios
        ):
            if key not in parent.get("linked_dlg_scenarios", []):
                continue
            index = first_case_index + (parent_index - 1) * len(scenarios) + offset
            experiment_id = self._linked_dlg_experiment_id(
                parent["continuous_batch_id"], parent_index, key
            )
            config = {
                **base_config,
                "experiment_id": experiment_id,
                "experiment_type": "dlg",
                "num_rounds": 1,
                "round_configs": [],
                "seed": options["initialization_seed"],
                "dlg_initialization_seed": options["initialization_seed"],
                "use_pretrained_global_model": True,
                "pretrained_model_format": "json",
                "pretrained_global_model": {
                    **checkpoint,
                    "experiment_id": experiment_id,
                },
                "dlg_iterations": options["dlg_iterations"],
                "dlg_client_id": client_id,
                "dlg_image": options["image"],
                "dlg_label": options["label"],
                "dlg_defense_enabled": defense_enabled,
                "dlg_noise_sigma": sigma,
                "continuous_batch_id": parent["continuous_batch_id"],
                "integrated_experiment_id": parent["integrated_experiment_id"],
                "continuous_case_index": index,
                "continuous_case_count": total_linked_cases,
                "continuous_dlg": True,
                "linked_parent_experiment_id": parent["experiment_id"],
                "continuous_scenario": {
                    "name": f"{parent_scenario['name']} · DLG {label}",
                    "environment_template": parent_scenario[
                        "environment_template"
                    ],
                    "environment_label": parent_scenario["environment_label"],
                    "security_scenario": key,
                    "security_label": label,
                },
            }
            if index > total_linked_cases:
                raise ValueError("연결 실험의 DLG 케이스 인덱스가 범위를 벗어났습니다.")
            if experiment_output_directory(self.results_dir, config).exists():
                raise RuntimeError(
                    f"실험 ID 결과 폴더가 이미 존재합니다: {experiment_id}"
                )
            prepared.append(config)
        return prepared

    def stop(self) -> dict:
        self.stop_event.set()
        with self.lock:
            if self.state["status"] == "running" or self._continuous_is_active():
                self.state["status"] = "stopping"
                self.state["message"] = "실험 중단 요청을 처리 중입니다."
                batch = self.state.get("continuous_experiment")
                if batch and batch["status"] == "running":
                    batch["status"] = "stopping"
        return self.status()

    def reset(self) -> dict:
        with self.lock:
            if (
                self.single_round_active
                or self.state["status"] in ("running", "stopping")
                or self._continuous_is_active()
            ):
                raise RuntimeError("실행 중인 실험은 먼저 중단해야 합니다.")
            self.state.update(
                status="idle",
                current_round=0,
                round_results=[],
                log_path=None,
                result_path=None,
                chart_path=None,
                global_model_export_path=None,
                continuous_experiment=None,
                message="실험 상태를 초기화했습니다.",
            )
            self.malicious_clients_by_round.clear()
            self.processed_rounds.clear()
            self.advanced_rounds.clear()
            self.dlg_participant_by_round.clear()
            self.dlg_images_by_round.clear()
            self.dlg_labels_by_round.clear()
            self.dlg_results_by_round.clear()
            self.dlg_checkpoints_by_round.clear()
        return self.status()

    def _run(self, first_round: int = 1, *, saved_round_config: dict | None = None, initial_model: dict | None = None):
        config = self.get_config()
        round_results = []
        try:
            if self.stop_event.is_set():
                with self.lock:
                    self.state["status"] = "stopped"
                    self.state["message"] = "실험이 중단되었습니다."
                return
            if saved_round_config is None:
                self._start_round(config, first_round)
            else:
                self._start_round(config, first_round, saved_round_config=saved_round_config, initial_model=initial_model)
            if self.stop_event.is_set():
                with self.lock:
                    self.state.update(status="stopped", message="실험이 중단되었습니다.")
        except Exception as exc:
            runtime_logger.exception("manager experiment failed experiment=%s round=%s", config["experiment_id"], first_round)
            with self.lock:
                self.state["status"] = "failed"
                self.state["message"] = f"실험 실패: {exc}"

    def _sequential_runner(self) -> SequentialClientRunner | None:
        runner = getattr(self.process_manager, "sequential_runner", None)
        return runner if isinstance(runner, SequentialClientRunner) else None

    def _schedule_path(self, config: dict) -> Path:
        return experiment_output_directory(self.results_dir, config) / "round_schedule.json"

    def _build_sequential_schedule(self, config: dict, runner: SequentialClientRunner) -> dict:
        rounds = [
            sequential_round_schedule(
                {**self._round_config(round_id, config), "round": round_id, "seed": config["seed"],
                 "virtual_timing": config.get("virtual_timing")},
                runner.clients,
            )
            for round_id in range(1, self.total_round_count() + 1)
        ]
        if len({tuple(plan["delay_clients"]) for plan in rounds}) != 1:
            raise ValueError("가상 지연 대상은 모든 라운드에서 동일해야 합니다.")
        return {"seed": config["seed"], "registered_clients": sorted(runner.clients), "rounds": rounds}

    def _start_round(self, config: dict, round_id: int, *, saved_round_config: dict | None = None,
                     initial_model: dict | None = None):
        """라운드 설정을 중앙 서버에 전달하고 개별 라운드 시작 API를 호출한다."""
        if self.stop_event.is_set():
            return
        round_config = {
            **(saved_round_config if saved_round_config is not None else self._round_config(round_id, config)),
            "experiment_id": config["experiment_id"],
            "round": round_id,
            "seed": config["seed"],
            "nums_clients": self.client_count,
            "experiment_manager_url": self.process_manager.manager_url(),
        }
        if self._uses_e32_data(config) and saved_round_config is None:
            round_config["final_test_round"] = config["num_rounds"]
        if saved_round_config is not None:
            round_config["server_url"] = self.process_manager.server_url()
        malicious_clients = self.prepare_malicious_clients(
            round_id, round_config, config
        )
        round_config["malicious_clients"] = malicious_clients
        runner = self._sequential_runner()
        if runner is not None:
            schedule = json.loads(self._schedule_path(config).read_text(encoding="utf-8"))
            plan = next(row for row in schedule["rounds"] if row["round"] == round_id)
            round_config.update(
                client_execution="sequential", assigned_samples=runner.sample_counts(),
                sequential_schedule=plan, virtual_timing=plan["virtual_timing"],
                client_evaluation_max_samples=round_config.get("client_evaluation_max_samples", config["max_test_samples"]),
            )
        if round_config.get("round_type") == "dlg":
            self.execute_dlg_round(round_id, round_config)
            return
        server_config = round_config
        if initial_model is not None:
            server_config = {**round_config, "initial_global_model": {
                **initial_model, "weights": encode_wire_weights(initial_model["weights"]),
                "tensor_encoding": "base64_float32",
            }}
        self.rest_client.post_json(
            f"{self.process_manager.server_url()}/api/round/config",
            server_config,
            timeout=120.0 if initial_model is not None else 30.0,
        )
        runtime_logger.info("manager requesting round start experiment=%s round=%s", config["experiment_id"], round_id)
        result = self.rest_client.post_json(
            f"{self.process_manager.server_url()}/api/rounds/{round_id}/start",
            round_config,
            timeout=float(round_config["round_timeout"]) + 120.0,
        )
        if result.get("status") != "started" or result.get("round") != round_id:
            raise RuntimeError(f"중앙 서버가 라운드 시작을 확인하지 않았습니다: {result}")
        runtime_logger.info("manager received round start confirmation experiment=%s round=%s", config["experiment_id"], round_id)
        if runner is not None:
            runner.run_round(round_config, result, self.stop_event)

    def execute_dlg_round(self, round_id: int, round_config: dict) -> dict:
        """참가 클라이언트에서 실제 CIFAR-10 단일 샘플을 선택한다.

        서버에는 원본 이미지/레이블을 보내지 않는다. 원본은 클라이언트가
        /api/dlg/original 평가 관리자 endpoint로 직접 제출한다.
        """
        registry = self.process_manager.client_registry()
        if not registry:
            raise RuntimeError("DLG client is not registered")
        configured_client = self.config.get("dlg_client_id")
        if configured_client is None:
            rng = random.Random(int(self.config.get("seed", 42)) + round_id * 7919)
            client = rng.choice(registry)
        else:
            client = next(
                item for item in registry if item["client_id"] == int(configured_client)
            )
        self.dlg_participant_by_round[round_id] = client["client_id"]
        self.dlg_images_by_round[round_id] = []
        round_config["dlg_image_shape"] = [3, 32, 32]
        server_round_config = {
            key: value
            for key, value in round_config.items()
            if key not in {"dlg_image", "dlg_label"}
        }
        if self.config.get("use_pretrained_global_model"):
            server_round_config = {
                **round_config,
                "initial_global_model": self.config["pretrained_global_model"],
            }
            server_round_config.pop("dlg_image", None)
            server_round_config.pop("dlg_label", None)
        self.rest_client.post_json(
            f"{self.process_manager.server_url()}/api/round/config",
            server_round_config,
        )
        participant_payload = {
            **round_config,
            "client": client,
            "image_shape": [3, 32, 32],
            "noise_sigma": round_config.get("dlg_noise_sigma", 0.0),
            "defense_enabled": round_config.get("dlg_defense_enabled", False),
            "server_url": self.process_manager.server_url(),
        }
        if round_config.get("continuous_dlg"):
            checkpoint = {
                **self.config["pretrained_global_model"],
                "experiment_id": round_config["experiment_id"],
                "round": 0,
            }
            self.dlg_checkpoints_by_round[round_id] = checkpoint
            participant_payload.update(
                global_model=checkpoint,
                model_version=checkpoint.get("model_version", 0),
            )
            return self.rest_client.post_json(
                f"{client['url'].rstrip('/')}/api/dlg/start",
                participant_payload,
                timeout=float(round_config.get("round_timeout", 900)) + 120.0,
            )
        self.dlg_checkpoints_by_round[round_id] = self.rest_client.get_json(
            f"{self.process_manager.server_url()}/api/model/global"
        )
        return self.rest_client.post_json(
            f"{self.process_manager.server_url()}/api/dlg/participant",
            participant_payload,
            timeout=float(round_config.get("round_timeout", 900)) + 120.0,
        )

    def store_dlg_original(
        self,
        round_id: int,
        experiment_id: str,
        client_id: int,
        image: list[float],
        label: int | None = None,
    ) -> None:
        """신뢰된 매니저에 원본 등록. 공격 서버에는 원본을 노출하지 않는다."""
        import math
        if experiment_id != self.config["experiment_id"]:
            raise ValueError("Wrong DLG experiment ID")
        if self.dlg_participant_by_round.get(round_id) != client_id:
            raise ValueError("Wrong DLG participant")
        if not isinstance(image, list) or len(image) != 3 * 32 * 32:
            raise ValueError("Expected 3072 CIFAR-10 pixels")
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1 for x in image):
            raise ValueError("DLG original pixels must be finite in [0,1]")
        if label is not None and (type(label) is not int or not 0 <= label <= 9):
            raise ValueError("DLG original label must be an integer from 0 to 9")
        if self.config.get("continuous_dlg"):
            expected_image = self.config["dlg_image"]
            if any(abs(actual - expected) > 1e-6 for actual, expected in zip(image, expected_image)):
                raise ValueError("DLG original image does not match the submitted image")
            if label != self.config["dlg_label"]:
                raise ValueError("DLG original label does not match the submitted label")
            image = expected_image
        with self.lock:
            self.dlg_images_by_round[round_id] = list(image)
            if label is not None:
                self.dlg_labels_by_round[round_id] = label

    def get_dlg_original(self, round_id: int) -> list[float]:
        return self.dlg_images_by_round.get(round_id, [])

    def record_dlg_result(self, round_id: int, result: dict) -> Path:
        """DLG MSE/이미지를 별도 저장하고, 실험 상태를 completed로 종료한다."""
        import json
        config = self.get_config()
        result = {
            **result,
            "experiment_id": config["experiment_id"],
            "round": round_id,
            "round_type": "dlg",
            "experiment_type": "dlg",
            "attack_enabled": True,
            "attack_type": "dlg",
        }
        original_label = self.dlg_labels_by_round.get(round_id)
        if original_label is not None:
            result["original_label"] = original_label
        original_image = self.get_dlg_original(round_id)
        if original_image:
            result["original_image"] = original_image
        output_dir = experiment_output_directory(self.results_dir, config)
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_model = self.dlg_checkpoints_by_round.get(round_id)
        if checkpoint_model is None:
            raise RuntimeError("DLG 재실행용 모델 체크포인트를 찾을 수 없습니다.")
        dlg_input = {
            "image": original_image,
            "label": original_label,
            "noise_sigma": result.get("noise_sigma", 0.0),
            "defense_enabled": result.get("defense_enabled", False),
            "dlg_iterations": result.get("iterations", config.get("dlg_iterations", 200)),
            "checkpoint_hash": weights_hash(checkpoint_model["weights"]),
            "reconstruction_initialization_seed": result.get(
                "reconstruction_initialization_seed",
                config.get("dlg_initialization_seed"),
            ),
            "reconstruction_initial_image_sha256": result.get(
                "reconstruction_initial_image_sha256"
            ),
        }
        dlg_input["image_sha256"] = hashlib.sha256(
            bytes(round(pixel * 255) for pixel in original_image)
        ).hexdigest()
        result["original_image_sha256"] = dlg_input["image_sha256"]
        result["checkpoint_hash"] = dlg_input["checkpoint_hash"]
        self._save_dlg_replay_inputs(
            config["experiment_id"], checkpoint_model, dlg_input, config=config
        )
        self._write_experiment_info(config)
        from exp_manager.services.dlg_report import save_dlg_images
        result["images"] = save_dlg_images(
            original_image, result["reconstructed_image"], output_dir
        )
        result_path = output_dir / "dlg_result.json"
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.lock:
            self.dlg_results_by_round[round_id] = result
            self.state["current_round"] = round_id
            self.state["status"] = "completed"
            self.state["message"] = "실제 CNN DLG 복원 및 MSE 평가가 완료되었습니다."
            federated_results = list(self.state["round_results"])
        # 기존 accuracy/rounds 그래프는 정상 사전 학습 라운드만 사용한다.
        if federated_results:
            log_path, summary_path, chart_path = save_experiment_outputs(
                self.results_dir, config, federated_results
            )
            with self.lock:
                self.state.update(
                    log_path=str(log_path), result_path=str(summary_path), chart_path=str(chart_path)
                )
        return result_path

    def prepare_malicious_clients(
        self, round_id: int, round_config: dict, experiment_config: dict
    ) -> list[int]:
        """공격 라운드에서 악성 클라이언트 2개를 선택하고 피어 정보를 전달한다."""
        attack_enabled = bool(round_config.get("attack_enabled", False))
        if not attack_enabled:
            with self.lock:
                self.malicious_clients_by_round[round_id] = []
            return []

        rng = random.Random(int(experiment_config.get("seed", 42)) + round_id * 1009)
        candidates = list(round_config.get("malicious_clients", []))
        selected = sorted(rng.sample(candidates, min(2, len(candidates))))
        with self.lock:
            self.malicious_clients_by_round[round_id] = selected
            self.state["malicious_clients_by_round"] = dict(
                self.malicious_clients_by_round
            )

        registry = {
            client["client_id"]: client
            for client in self.process_manager.client_registry()
        }
        for client_id in selected:
            peers = [
                {
                    "client_id": peer_id,
                    "ip": registry[peer_id]["ip"],
                    "port": registry[peer_id]["port"],
                    "url": registry[peer_id]["url"],
                }
                for peer_id in selected
                if peer_id != client_id
            ]
            self.rest_client.post_json(
                f"{registry[client_id]['url']}/api/round/malicious-peers",
                {
                    "round": round_id,
                    "malicious": True,
                    "peers": peers,
                    "attack_scale": round_config.get("attack_scale", -5.0),
                },
                timeout=30.0,
            )
        return selected

    def record_round_result(self, result: dict, *, advance: bool = False) -> Path:
        """라운드 결과를 상태와 JSON 파일에 기록하고 예약된 다음 라운드를 시작한다."""
        round_id = int(result["round"])
        config = self.get_config()
        if result.get("experiment_id") != config["experiment_id"]:
            raise ValueError("다른 실험의 결과입니다.")
        runner = self._sequential_runner()
        if runner is not None and result.get("round_config", {}).get("client_execution") == "sequential":
            execution_log = runner.record_server_result(result)
            if execution_log is not None:
                path, summary = execution_log
                result = {**result, **summary, "client_execution_log": str(path)}
        round_config = self._round_config(round_id, config)
        malicious_clients = self.malicious_clients_by_round.get(
            round_id, result.get("malicious_clients", [])
        )
        attack_enabled = bool(round_config.get("attack_enabled", False))
        defense_enabled = bool(round_config.get("defense_enabled", False))
        result = {
            **result,
            "attack_enabled": bool(result.get("attack_enabled", attack_enabled)),
            "attack_type": (
                "insider_collusion"
                if result.get("attack_enabled", attack_enabled)
                else None
            ),
            "malicious_clients": malicious_clients,
            "malicious_selected": sorted(set(result.get("selected_clients", [])) & set(malicious_clients)),
            "defense_enabled": bool(result.get("defense_enabled", defense_enabled)),
            "defense": result.get("defense", round_config.get("defense", "none")),
            "defense_type": (
                result.get("defense")
                if result.get("defense_enabled", defense_enabled)
                else None
            ),
            "clip_norm": result.get("clip_norm", round_config.get("clip_norm", 1.0)),
            "attack_scale": result.get(
                "attack_scale", round_config.get("attack_scale", -5.0)
            ),
        }
        round_path = save_round_result(self.results_dir, config, result)
        runtime_logger.info(
            "manager saved round result experiment=%s round=%s accepted=%s path=%s",
            config["experiment_id"], round_id, len(result.get("accepted_clients", [])), round_path,
        )

        with self.lock:
            round_failed = bool(result.get("round_failed"))
            should_advance = (
                advance
                and round_id not in self.advanced_rounds
                and not round_failed
            )
            if should_advance:
                self.advanced_rounds.add(round_id)
            self.processed_rounds.add(round_id)
            results = [
                item
                for item in self.state["round_results"]
                if item.get("round") != round_id
            ]
            results.append(result)
            results.sort(key=lambda item: item["round"])
            self.state["round_results"] = results
            self.state["current_round"] = round_id
            if round_failed:
                self.single_round_active = False
                self.state.update(
                    status="failed",
                    message=(
                        f"{round_id}번 라운드에서 클라이언트 학습 손실이 "
                        "NaN/Inf로 발산했고 유효 업데이트가 부족해 실험을 중단했습니다."
                    ),
                )
            elif self.single_round_active and not advance:
                self.single_round_active = False
                self.state.update(
                    status="completed",
                    message=f"{round_id}번 라운드가 완료되었습니다.",
                )

        if (
            should_advance
            and round_id < self.total_round_count()
            and self.state["status"] == "running"
        ):
            next_round = round_id + 1
            threading.Thread(
                target=self._start_next_round,
                args=(config, next_round),
                daemon=True,
            ).start()
        elif (
            should_advance
            and round_id >= self.total_round_count()
            and self.state["status"] == "running"
        ):
            final_test = None
            if self._uses_e32_data(config) and result.get("round_config", {}).get("final_test_round", round_id) == round_id:
                try:
                    final_test = self.rest_client.post_json(
                        f"{self.process_manager.server_url()}/api/evaluation/final-test",
                        {"experiment_id": config["experiment_id"], "round": round_id},
                        timeout=float(config["round_timeout"]),
                    )
                except (OSError, ValueError) as exc:
                    with self.lock:
                        self.state.update(status="failed", message=f"공식 테스트 평가 실패: {exc}")
                    return round_path
            try:
                export_path = None
                if config.get("experiment_type") == "federated":
                    final_model = result.get("global_model")
                    checkpoint = final_model.get("checkpoint") if isinstance(final_model, dict) else None
                    linked_input = config.get("integrated_experiment_id") and (
                        config.get("continuous_scenario", {}).get("security_scenario") == "normal"
                    )
                    if not linked_input and isinstance(checkpoint, str) and checkpoint:
                        path = Path(checkpoint)
                        if path.suffix == ".pt" and path.resolve().is_relative_to(self.results_dir.resolve()) and path.is_file():
                            export_path = path
                    if export_path is None:
                        export_path = self._save_final_global_model_for_dlg(config)
                log_path, result_path, chart_path = save_experiment_outputs(
                    self.results_dir, config, self.state["round_results"],
                    **({"final_test": final_test} if final_test is not None else {}),
                )
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                runtime_logger.exception("manager final output failed experiment=%s round=%s", config["experiment_id"], round_id)
                with self.lock:
                    if self.config["experiment_id"] == config["experiment_id"] and self.state["status"] == "running":
                        self.state.update(status="failed", message=f"{round_id}번 라운드 최종 결과 저장 실패: {exc}")
                return round_path
            with self.lock:
                self.state.update(
                    status="completed",
                    log_path=str(log_path),
                    result_path=str(result_path),
                    chart_path=str(chart_path),
                    global_model_export_path=(
                        str(export_path) if export_path is not None else None
                    ),
                    message=(
                        f"실험이 완료되었습니다. 최종 전역 모델: {export_path}"
                        if export_path is not None
                        else "실험이 완료되었습니다."
                    ),
                )
        return round_path

    def record_round_failure(self, result: dict) -> None:
        round_id = int(result["round"])
        if result.get("experiment_id") != self.get_config()["experiment_id"]:
            raise ValueError("다른 실험의 결과입니다.")
        message = str(result.get("error", "중앙 서버 라운드 집계에 실패했습니다."))
        with self.lock:
            self.single_round_active = False
            self.state.update(
                status="failed",
                current_round=round_id,
                message=f"{round_id}번 라운드 실패: {message}",
            )

    def _save_final_global_model_for_dlg(self, config: dict) -> Path:
        """Export the final server model as a JSON checkpoint accepted by DLG settings."""
        model = self.rest_client.get_json(
            f"{self.process_manager.server_url()}/api/model/global",
            timeout=60.0,
        )
        if (
            not isinstance(model, dict)
            or model.get("experiment_id") != config["experiment_id"]
        ):
            raise RuntimeError(
                "중앙 서버에서 현재 실험의 최종 전역 모델을 가져오지 못했습니다."
            )
        build_model(model)

        export_path = (
            experiment_output_directory(self.results_dir, config)
            / "global_model_for_dlg.json"
        )
        export_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = export_path.with_suffix(".json.tmp")
        with temporary_path.open("w", encoding="utf-8") as output:
            json.dump(model, output, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        temporary_path.replace(export_path)
        return export_path

    def _start_next_round(self, config: dict, round_id: int):
        try:
            self._start_round(config, round_id)
        except Exception as error:
            with self.lock:
                self.state.update(status="failed", message=f"실험 실패: {error}")

    def _round_config(self, round_id: int, config: dict) -> dict:
        """라운드별 설정이 있으면 기본 설정 위에 덮어쓴다."""
        custom_rounds = config.get("round_configs", [])
        custom = custom_rounds[round_id - 1] if round_id <= len(custom_rounds) else {}
        round_type = custom.get("round_type", "federated")
        if config.get("experiment_type") == "dlg":
            round_type = (
                "dlg"
                if round_id
                == (
                    1
                    if config.get("use_pretrained_global_model")
                    else int(config.get("dlg_training_rounds", 5)) + 1
                )
                else "federated"
            )
        return {
            **TrainingSettings.from_dict({**config, **custom}).to_dict(),
            "model_config": custom.get("model_config", config["model_config"]),
            "round_timeout": custom.get("round_timeout", config["round_timeout"]),
            "participation_rate": custom.get(
                "participation_rate", config["participation_rate"]
            ),
            "malicious_clients": custom.get(
                "malicious_clients", config["malicious_clients"]
            ),
            "attack_enabled": custom.get("attack_enabled", config["attack_enabled"]),
            "attack_scale": custom.get("attack_scale", config["attack_scale"]),
            "round_type": round_type,
            "dlg_noise_sigma": custom.get("dlg_noise_sigma", config["dlg_noise_sigma"]),
            "dlg_defense_enabled": custom.get(
                "dlg_defense_enabled", config["dlg_defense_enabled"]
            ),
            "dlg_iterations": custom.get("dlg_iterations", config["dlg_iterations"]),
            "dlg_initialization_seed": config.get("dlg_initialization_seed"),
            "dlg_image": custom.get("dlg_image", config["dlg_image"]),
            "dlg_label": custom.get("dlg_label", config["dlg_label"]),
            "dlg_image_path": custom.get("dlg_image_path", config["dlg_image_path"]),
            "dlg_label_path": custom.get("dlg_label_path", config["dlg_label_path"]),
            "continuous_dlg": config.get("continuous_dlg", False),
            "defense": custom.get("defense", config["defense"]),
            "defense_enabled": custom.get("defense_enabled", config["defense_enabled"]),
            "clip_norm": custom.get("clip_norm", config["clip_norm"]),
            "delay_clients": custom.get("delay_clients", config["delay_clients"]),
            "data_distribution": custom.get(
                "data_distribution", config["data_distribution"]
            ),
        }

    def execute_single_round(self, round_id: int, payload: dict) -> dict:
        """관리자 요청을 클라이언트와 중앙 서버 REST API로 전달해 단일 라운드를 실행한다."""
        if round_id < 1:
            raise ValueError("라운드 번호는 1 이상이어야 합니다.")

        with self.lock:
            if (
                self.single_round_active
                or self.state["status"] in ("running", "stopping")
                or self._continuous_is_active()
            ):
                raise RuntimeError(
                    "다른 실험 또는 라운드가 실행 중입니다."
                )
            self.single_round_active = True
            self.state.update(
                status="running",
                current_round=round_id,
                message=f"{round_id}번 라운드를 준비하고 있습니다.",
            )
            config = deepcopy(self.config)

        try:
            round_config = dict(payload)
            round_config.setdefault("experiment_id", config["experiment_id"])
            round_config.setdefault("round", round_id)
            if round_config["experiment_id"] != config["experiment_id"]:
                raise ValueError("실험 ID 변경 후 설정을 먼저 저장하세요.")
            if (
                experiment_output_directory(self.results_dir, config)
                / "rounds"
                / f"round_{round_id:03d}.json"
            ).exists():
                raise RuntimeError("이미 저장된 라운드입니다. 새 실험 ID를 사용하세요.")
            self._write_experiment_info(config)

            inherited = self._round_config(round_id, config)
            round_config = {**inherited, **round_config}
            round_config["seed"] = config["seed"]
            round_config["nums_clients"] = self.client_count
            round_config.setdefault(
                "experiment_manager_url", self.process_manager.manager_url()
            )
            malicious_clients = self.prepare_malicious_clients(
                round_id, round_config, config
            )
            round_config["malicious_clients"] = malicious_clients

            if round_config.get("round_type") == "dlg":
                result = self.execute_dlg_round(round_id, round_config)
                with self.lock:
                    self.single_round_active = False
                    self.state.update(
                        current_round=round_id,
                        status="completed",
                        message=f"{round_id}번 DLG 라운드가 완료되었습니다.",
                    )
                return result

            self.rest_client.post_json(
                f"{self.process_manager.server_url()}/api/round/config", round_config
            )
            result = self.rest_client.post_json(
                f"{self.process_manager.server_url()}/api/rounds/{round_id}/start",
                round_config,
                timeout=float(round_config["round_timeout"]) + 120.0,
            )
            if result.get("status") != "started" or result.get("round") != round_id:
                raise RuntimeError(
                    f"중앙 서버가 라운드 시작을 확인하지 않았습니다: {result}"
                )
        except Exception as error:
            with self.lock:
                self.single_round_active = False
                self.state.update(
                    status="failed",
                    message=f"{round_id}번 라운드 실행 실패: {error}",
                )
            raise
        return result
