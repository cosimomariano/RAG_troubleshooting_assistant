import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.config import ApplicationConfigurationLoader
from app.evaluation.experiment import ExperimentCaseResult
from app.generation.errors import LLMServiceUnavailableError
from thesis_evidence import run_sft_campaign as campaign


def answer(case):
    return ExperimentCaseResult(
        caseId=case.id,
        question=case.question,
        expectedAnswer=case.expectedAnswer,
        generatedAnswer="Risposta sintetica",
        relevantDocuments=case.relevantDocuments,
        retrievedSources=(),
        recallAtK=0,
        reciprocalRank=0,
        latencyMs=1,
        operationalMetrics={
            "retrieval_latency_ms": 0,
            "reranking_latency_ms": 0,
            "prompt_build_latency_ms": 0,
            "generation_latency_ms": 1,
            "total_latency_ms": 1,
        },
    )


def test_counts_for_real_input_plan():
    for mode, expected in (("smoke", 2), ("pilot", 50), ("test", 250)):
        file, groups = campaign.load_plan(mode)
        campaign.verify_dataset(file)
        assert sum(map(len, groups.values())) == expected


def test_snapshot_validates_blob_settings_and_original_inputs(monkeypatch):
    config = ApplicationConfigurationLoader().load(
        "configs/application.yaml", ".env", environment={}
    )
    _, groups = campaign.load_plan("smoke")
    assert len(groups) == 2
    dataset = campaign.EVIDENCE / "dataset/development.jsonl"
    weights = "a" * 64
    original_hash = campaign.sha256
    monkeypatch.setattr(
        campaign, "sha256", lambda path: weights if path.suffix == ".gguf" else original_hash(path)
    )
    parameters = dict(campaign.PARAMETERS)

    def handle(request):
        if request.url.path == "/api/tags":
            payload = {"models": [{"name": campaign.MODEL, "digest": "b" * 64}]}
        elif request.url.path == "/api/show":
            payload = {
                "modelfile": f"FROM C:/models/blobs/sha256-{weights}",
                "parameters": "\n".join(f"{key} {value}" for key, value in parameters.items()),
            }
        else:
            assert request.url.path == "/api/version"
            payload = {"version": "simulated"}
        return httpx.Response(200, json=payload)

    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(handle)) as api:
        identity = campaign.snapshot(api, config, dataset)
        assert identity["weights_sha256"] == weights
        assert identity["ollama_id"] == "b" * 12
        assert set(identity["variants"]) == {"E0", "E1", "E2", "E3", "E4"}
        parameters["num_ctx"] = 1024
        with pytest.raises(ValueError, match="Parametri Ollama incompatibili"):
            campaign.snapshot(api, config, dataset)


def test_resume_preserves_completed_rows_and_recovers_torn_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "RUNS", tmp_path)
    _, groups = campaign.load_plan("smoke")
    key = "development_E0"
    case = groups[key][0]
    identity = {
        "ollama_digest": "synthetic",
        "weights_sha256": "synthetic",
    }

    class Api:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get(self, _):
            return SimpleNamespace(
                raise_for_status=lambda: SimpleNamespace(
                    json=lambda: {"models": [{"name": campaign.MODEL, "digest": "synthetic"}]},
                )
            )

    monkeypatch.setattr(campaign.httpx, "Client", Api)
    monkeypatch.setattr(campaign, "snapshot", lambda *_: identity.copy())
    monkeypatch.setattr(campaign, "gpu_command", lambda _: "0, 0, 0")
    monkeypatch.setattr(campaign.signal, "signal", lambda *_: None)
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *_, **__: "synthetic")
    monkeypatch.setattr(
        campaign,
        "RAGApplicationFactory",
        lambda _: SimpleNamespace(
            createRagService=lambda *_: object(),
        ),
    )
    for name in (
        "OLLAMA_MODEL",
        "HF_HUB_OFFLINE",
        "RETRIEVAL_TOP_K",
        "RERANKER_CANDIDATE_TOP_N",
        "EMBEDDING_MODEL",
        "RERANKER_MODEL",
        "OLLAMA_BASE_URL",
    ):
        monkeypatch.setenv(name, "http://127.0.0.1:11434" if name == "OLLAMA_BASE_URL" else "test")

    calls = []

    def interrupt(_, current, directory, group, phase, stop, monitor):
        calls.append(group)
        if group == key:
            return answer(current)
        stop.set()
        return None

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["runner", *args])
        return campaign.main()

    monkeypatch.setattr(campaign, "execute_case", interrupt)
    assert invoke("start", "smoke") == 1
    (directory,) = tmp_path.iterdir()
    assert calls == [key, "development_E4"]
    path = directory / f"{key}.jsonl"
    original = path.read_bytes()
    assert len(original.splitlines()) == 1
    e4 = directory / "development_E4.jsonl"
    e4.write_bytes(b'{"case_id":')
    assert len(list(directory.glob("*.tail-*"))) == 0
    with pytest.raises(ValueError, match="Ultima riga"):
        invoke("verify", directory.name)
    assert e4.read_bytes() == b'{"case_id":'

    identity["weights_sha256"] = "changed"
    with pytest.raises(ValueError, match="Ripresa incompatibile"):
        invoke("resume", directory.name)
    identity["weights_sha256"] = "synthetic"
    assert e4.read_bytes() == b'{"case_id":'

    def finish(_, current, directory, group, phase, stop, monitor):
        assert group == "development_E4"
        return answer(current)

    monkeypatch.setattr(campaign, "execute_case", finish)
    assert invoke("resume", directory.name) == 0
    assert invoke("verify", directory.name) == 0
    assert path.read_bytes() == original
    assert len(e4.read_bytes().splitlines()) == 1
    (backup,) = directory.glob("*.tail-*")
    assert backup.read_bytes() == b'{"case_id":'
    assert json.loads((directory / "manifest.json").read_text())["status"] == "complete"
    campaign.append_record(path, answer(case).model_dump_json())
    with pytest.raises(ValueError, match="duplicato"):
        invoke("verify", directory.name)


def test_lock_rejects_another_opener(tmp_path):
    with campaign.run_lock(tmp_path):
        with pytest.raises(ValueError, match="occupata"), campaign.run_lock(tmp_path):
            pytest.fail("Lock acquisito due volte")
    with campaign.run_lock(tmp_path):
        pass


def test_timeout_retries_and_failure_remains_missing_success(tmp_path):
    _, groups = campaign.load_plan("smoke")
    case = groups["development_E0"][0]
    attempts = []

    def timeout(_):
        attempts.append(case.id)
        raise LLMServiceUnavailableError("timeout simulato") from httpx.ReadTimeout("test")

    stop = SimpleNamespace(is_set=lambda: False, wait=lambda _: None)
    runner = SimpleNamespace(executeCase=timeout)
    assert (
        campaign.execute_case(runner, case, tmp_path, "development_E0", "measured", stop, False)
        is None
    )
    assert len(attempts) == 3
    manifest = {}
    campaign.reconcile(tmp_path, groups, manifest)
    assert campaign.totals(manifest) == {"completed": 0, "missing": 1, "failed": 1}
    assert not list(Path(tmp_path).glob("development_*.jsonl"))
