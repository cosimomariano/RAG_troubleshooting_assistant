"""Replay della campagna SFT. Avviare dalla radice del progetto."""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import httpx

from app.bootstrap import RAGApplicationFactory
from app.config import ApplicationConfigurationLoader
from app.evaluation import ExperimentConfigurationLoader, ExperimentRunner, GoldenCaseLoader
from app.evaluation.experiment import ExperimentCaseResult
from app.generation.errors import LLMClientError

MODEL = "rag-thesis-ministral-sft:v1"
PARAMETERS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 3072}
EVIDENCE = Path("thesis_evidence")
RUNS = EVIDENCE / "sft_runs"
VARIANTS = ("llm_only", "sparse", "dense", "hybrid", "hybrid_rerank")
MODES = {
    "smoke": ("development", (0, 4), 1),
    "pilot": ("development", tuple(range(5)), 10),
    "test": ("test", tuple(range(5)), 50),
}
SCHEMA = 1
MAX_ATTEMPTS = 3
GPU_FIELDS = (
    "timestamp_utc",
    "configuration",
    "phase",
    "gpu_util_percent",
    "gpu_memory_mib",
    "gpu_power_w",
)


def utc():
    return datetime.now(UTC).isoformat()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_manifest(directory, manifest):
    data = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
    write_atomic(directory / "manifest.json", (data + "\n").encode("utf-8"))


def append_record(path, data):
    with path.open("ab") as stream:
        stream.write((data + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def log(directory, kind, message, **fields):
    entry = {"timestamp": utc(), "event": kind, "message": message, **fields}
    print(json.dumps(entry, ensure_ascii=True), flush=True)
    append_record(directory / "events.jsonl", json.dumps(entry, ensure_ascii=False))
    if kind == "error":
        append_record(directory / "errors.jsonl", json.dumps(entry, ensure_ascii=False))


@contextmanager
def run_lock(directory):
    # Il file resta in sede. Il sistema operativo rilascia il lock alla chiusura del processo.
    with (directory / ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError(f"Campagna occupata: {directory.name}") from error
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Campagna occupata: {directory.name}") from error
        yield


def read_journal(path, parse, repair=False):
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    tail = lines.pop()
    rows = [parse(line) for line in lines]
    if tail:
        try:
            json.loads(tail)
        except (ValueError, UnicodeError):
            if not repair:
                raise ValueError(f"Ultima riga incompleta o non valida: {path}") from None
            backup = path.with_name(f"{path.stem}.tail-{uuid4().hex[:12]}")
            write_atomic(backup, tail)
            write_atomic(path, raw[: -len(tail)])
            print(f"Ultima riga archiviata in {backup}", flush=True)
        else:
            rows.append(parse(tail))
            if repair:
                write_atomic(path, raw + b"\n")
    return rows


def reconcile(directory, groups, manifest, repair=False):
    errors = read_journal(directory / "errors.jsonl", json.loads, repair)
    rows_by_group = {}
    progress = {}
    for group, cases in groups.items():
        path = directory / f"{group}.jsonl"
        rows = read_journal(path, ExperimentCaseResult.model_validate_json, repair)
        expected = {case.id: case for case in cases}
        completed = {}
        for row in rows:
            case = expected.get(row.caseId)
            if case is None or row.caseId in completed:
                raise ValueError(f"ID estraneo o duplicato in {path}: {row.caseId}")
            if (row.question, row.expectedAnswer, row.relevantDocuments) != (
                case.question,
                case.expectedAnswer,
                case.relevantDocuments,
            ) or not row.generatedAnswer.strip():
                raise ValueError(f"Risposta incompatibile in {path}: {row.caseId}")
            if group.endswith("_E0") and row.retrievedSources:
                raise ValueError(f"E0 contiene fonti in {path}: {row.caseId}")
            completed[row.caseId] = row
        failed = {
            error["case_id"]
            for error in errors
            if error.get("group") == group and error.get("phase") == "measured"
        }
        progress[group] = {
            "completed": list(completed),
            "missing": [key for key in expected if key not in completed and key not in failed],
            "failed": [key for key in expected if key not in completed and key in failed],
        }
        rows_by_group[group] = completed
    manifest["progress"] = progress
    return rows_by_group


def totals(manifest):
    return {
        key: sum(len(group[key]) for group in manifest["progress"].values())
        for key in ("completed", "missing", "failed")
    }


def load_plan(mode):
    split, numbers, count = MODES[mode]
    dataset = EVIDENCE / "dataset" / f"{split}.jsonl"
    cases = GoldenCaseLoader().load(dataset)
    expected_size = 50 if split == "test" else 10
    if len(cases) != expected_size:
        raise ValueError(f"Attesi {expected_size} casi in {dataset}")
    return dataset, {f"{split}_E{number}": cases[:count] for number in numbers}


def verify_dataset(dataset):
    historical = json.loads((EVIDENCE / "input/manifest.json").read_text(encoding="utf-8"))
    value = sha256(dataset)
    if value != historical["dataset_sha256_local"][dataset.name].lower():
        raise ValueError(f"Dataset diverso da quello storico: {dataset}")
    return historical, value


def installed_versions():
    packages = (
        "httpx",
        "pydantic",
        "PyYAML",
        "numpy",
        "sentence-transformers",
        "transformers",
        "torch",
        "faiss-cpu",
        "rank-bm25",
    )
    versions = {"python": platform.python_version()}
    for package in packages:
        with suppress(PackageNotFoundError):
            versions[package] = version(package)
    return versions


def snapshot(api, config, dataset):
    model = next(
        (
            row
            for row in api.get("/api/tags").raise_for_status().json()["models"]
            if row["name"] == MODEL
        ),
        None,
    )
    if model is None:
        raise ValueError(f"Modello Ollama assente: {MODEL}")
    info = api.post("/api/show", json={"model": MODEL}).raise_for_status().json()
    gguf = Path("fineTuning/model/Ministral-3-8B-Instruct-2512.Q4_K_M.gguf")
    weights = sha256(gguf)
    if not re.search(r"(?im)^FROM .*sha256[-:]" + weights + r'["\t ]*\r?$', info["modelfile"]):
        raise ValueError("Il blob indicato da Ollama non corrisponde al GGUF SFT")
    parameters = {}
    for line in info["parameters"].splitlines():
        parts = line.split()
        if parts and parts[0] in PARAMETERS:
            if parts[0] in parameters or len(parts) != 2:
                raise ValueError(f"Parametro Ollama ambiguo: {line}")
            parameters[parts[0]] = float(parts[1])
    if parameters != PARAMETERS:
        raise ValueError(f"Parametri Ollama incompatibili: {parameters}")

    historical, dataset_hash = verify_dataset(dataset)
    files = {dataset.as_posix(): dataset_hash, gguf.as_posix(): weights}
    for name, key in (("dense.index", "index_sha256"), ("chunks.json", "chunks_sha256")):
        path = Path(config.vectorStore.path) / name
        files[path.as_posix()] = sha256(path)
        if files[path.as_posix()] != historical[key].lower():
            raise ValueError(f"Indice diverso da quello storico: {path}")
    kb = config.ingestion.knowledgeBasePath
    documents = kb.rglob("*") if config.ingestion.recursive else kb.glob("*")
    variants = [Path("configs/experiments") / f"{name}.yaml" for name in VARIANTS]
    paths = [
        *variants,
        Path("configs/application.yaml"),
        Path(__file__),
        Path("fineTuning/model/Modelfile"),
        Path("fineTuning/model/training_report.json"),
        *Path("app").rglob("*.py"),
    ]
    paths.extend(
        path
        for path in documents
        if path.is_file() and path.suffix.lower() in config.ingestion.supportedExtensions
    )
    files.update({path.resolve().as_posix(): sha256(path) for path in sorted(paths)})
    # I resolver usano la cache locale e la revisione predefinita; registriamo lo snapshot.
    from huggingface_hub import try_to_load_from_cache

    cached_models = {}
    for name in (config.embeddings.model, config.reranker.model):
        cached = try_to_load_from_cache(name, "config.json")
        cached_models[name] = Path(cached).parent.name if isinstance(cached, str) else None
    return {
        "model": MODEL,
        "ollama_digest": model["digest"],
        "ollama_id": model["digest"].removeprefix("sha256:")[:12],
        "weights_sha256": weights,
        "parameters": parameters,
        "modelfile": info["modelfile"],
        "files_sha256": files,
        "config": config.model_dump(mode="json", by_alias=True),
        "variants": {
            f"E{i}": ExperimentConfigurationLoader()
            .load(path)
            .model_dump(mode="json", by_alias=True)
            for i, path in enumerate(variants)
        },
        "versions": installed_versions(),
        "cached_model_snapshots": cached_models,
        "ollama_version": api.get("/api/version").raise_for_status().json()["version"],
    }


def check_compatibility(previous, current):
    changed = [
        key
        for key in sorted(previous.keys() | current.keys())
        if previous.get(key) != current.get(key)
    ]
    if changed:
        raise ValueError(f"Ripresa incompatibile. Campi diversi: {', '.join(changed)}")


def gpu_command(query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", "0", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    ).strip()


@contextmanager
def gpu_samples(directory, group, phase):
    # I campioni di un tentativo si etichettano alla fine, anche se fallito o interrotto.
    samples = []
    stop = threading.Event()
    sampler_error = []

    def sample():
        while not stop.is_set():
            started = time.monotonic()
            try:
                values = gpu_command("utilization.gpu,memory.used,power.draw").split(",")
            except (OSError, subprocess.SubprocessError) as error:
                sampler_error.append(str(error))
                return
            samples.append((utc(), *[value.strip() for value in values]))
            stop.wait(max(0, 1 - (time.monotonic() - started)))

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        yield
    except BaseException:
        phase += "_unsuccessful"
        raise
    finally:
        stop.set()
        sampler.join()
        path = directory / "gpu_samples.csv"
        header = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if header:
                writer.writerow(GPU_FIELDS)
            label = group.rsplit("_", 1)[1]
            writer.writerows((timestamp, label, phase, *values) for timestamp, *values in samples)
        if sampler_error:
            print(f"Campionamento GPU non disponibile: {sampler_error[0]}", flush=True)


def execute_case(runner, case, directory, group, phase, stop, monitor):
    log(directory, "start", "Avvio caso", group=group, case_id=case.id, phase=phase)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if stop.is_set():
            return None
        try:
            if monitor:
                with gpu_samples(directory, group, phase):
                    return runner.executeCase(case)
            return runner.executeCase(case)
        except LLMClientError as error:
            cause = error.__cause__
            transient = isinstance(
                cause, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)
            ) or (
                isinstance(cause, httpx.HTTPStatusError)
                and cause.response.status_code in {429, 502, 503, 504}
            )
            log(
                directory,
                "error",
                str(error),
                group=group,
                case_id=case.id,
                phase=phase,
                attempt=attempt,
                transient=transient,
                cause=type(cause).__name__,
                detail=str(cause)[:600] if cause else None,
                http_status=cause.response.status_code
                if isinstance(cause, httpx.HTTPStatusError)
                else None,
                provider_error=cause.response.text[:600]
                if isinstance(cause, httpx.HTTPStatusError)
                else None,
            )
            if not transient or attempt == MAX_ATTEMPTS:
                return None
            stop.wait(2**attempt)
    return None


def run_campaign(config, api, directory, manifest, groups, stop):
    for name in ("events.jsonl", "errors.jsonl"):
        read_journal(directory / name, json.loads, repair=True)
    completed = reconcile(directory, groups, manifest, repair=True)
    manifest.update(status="running", finished=None, updated=utc())
    save_manifest(directory, manifest)
    monitor = manifest["mode"] in {"pilot", "smoke"}

    def check_model():
        models = api.get("/api/tags").raise_for_status().json()["models"]
        if not any(
            row["name"] == MODEL and row["digest"] == manifest["identity"]["ollama_digest"]
            for row in models
        ):
            raise ValueError("Il tag Ollama è cambiato durante la campagna")

    try:
        for group, cases in groups.items():
            pending = [case for case in cases if case.id not in completed[group]]
            if stop.is_set() or not pending:
                continue
            label = group.rsplit("_", 1)[1]
            variant_path = Path("configs/experiments") / f"{VARIANTS[int(label[1:])]}.yaml"
            variant = ExperimentConfigurationLoader().load(variant_path)
            check_model()
            service = RAGApplicationFactory(config).createRagService(
                variant.retrieval.mode,
                variant.reranker.enabled,
            )
            runner = ExperimentRunner(service, config.retrieval.topK)
            if (
                manifest["mode"] == "pilot"
                and execute_case(runner, cases[0], directory, group, "warmup", stop, monitor)
                is None
            ):
                continue
            for case in pending:
                if stop.is_set():
                    break
                row = execute_case(runner, case, directory, group, "measured", stop, monitor)
                if row is not None:
                    check_model()
                    append_record(directory / f"{group}.jsonl", row.model_dump_json(by_alias=True))
                    log(directory, "saved", "Risposta salvata", group=group, case_id=case.id)
            reconcile(directory, groups, manifest)
            manifest["updated"] = utc()
            save_manifest(directory, manifest)
            del runner, service
    except BaseException as error:
        log(
            directory,
            "error",
            str(error) or type(error).__name__,
            phase="campaign",
            error_type=type(error).__name__,
        )
        raise
    finally:
        reconcile(directory, groups, manifest)
        counts = totals(manifest)
        complete = not (counts["missing"] or counts["failed"])
        manifest.update(
            status="complete" if complete else "incomplete",
            finished=utc() if complete else None,
            updated=utc(),
        )
        manifest["sessions"][-1].update(ended=utc(), stop_requested=stop.is_set())
        save_manifest(directory, manifest)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("start")
    start.add_argument("mode", choices=MODES)
    start.add_argument("--conditions", default="Replay di input archiviati")
    resume = sub.add_parser("resume")
    resume.add_argument("run_id")
    resume.add_argument("--conditions")
    sub.add_parser("verify").add_argument("run_id")
    args = parser.parse_args()
    if args.action == "start":
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
        directory = RUNS / run_id
        directory.mkdir(parents=True)
        manifest = {
            "schema": SCHEMA,
            "run_id": run_id,
            "mode": args.mode,
            "started": utc(),
            "conditions": args.conditions,
            "sessions": [],
        }
    else:
        if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{12}", args.run_id):
            raise ValueError("Run ID non valido o appartenente a un formato storico")
        directory = RUNS / args.run_id
        if directory.is_symlink() or not directory.resolve().is_relative_to(RUNS.resolve()):
            raise ValueError("Directory della campagna esterna agli output SFT")
        manifest = None
    with run_lock(directory):
        if manifest is None:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("schema") != SCHEMA or manifest.get("run_id") != args.run_id:
                raise ValueError("Manifesto non compatibile")
        dataset, groups = load_plan(manifest["mode"])
        _, dataset_hash = verify_dataset(dataset)
        plan = {key: [case.id for case in cases] for key, cases in groups.items()}
        if args.action == "start":
            manifest.update(plan=plan, dataset_sha256=dataset_hash, status="preflight")
        elif manifest["plan"] != plan or manifest["dataset_sha256"] != dataset_hash:
            raise ValueError("Piano dei casi o dataset incompatibile")
        if args.action == "verify":
            reconcile(directory, groups, manifest)
            print(json.dumps(manifest["progress"], indent=2))
            counts = totals(manifest)
            print(counts)
            return 1 if counts["failed"] or counts["missing"] else 0
        if args.action == "start":
            reconcile(directory, groups, manifest)
            save_manifest(directory, manifest)
        print(f"Run ID: {directory.name}", flush=True)
        stop = threading.Event()

        def request_stop(*_):
            stop.set()

        signal.signal(signal.SIGINT, request_stop)
        os.environ.update(
            OLLAMA_MODEL=MODEL,
            HF_HUB_OFFLINE="1",
            RETRIEVAL_TOP_K="5",
            EMBEDDING_MODEL="intfloat/multilingual-e5-base",
            RERANKER_MODEL="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            RERANKER_CANDIDATE_TOP_N="20",
        )
        config = ApplicationConfigurationLoader().load("configs/application.yaml", ".env")
        if httpx.URL(config.llm.baseUrl).host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("La campagna richiede un endpoint Ollama locale")
        with httpx.Client(base_url=config.llm.baseUrl, timeout=30, trust_env=False) as api:
            identity = snapshot(api, config, dataset)
            if "identity" in manifest:
                check_compatibility(manifest["identity"], identity)
            else:
                manifest["identity"] = identity
            session = {
                "started": utc(),
                "conditions": args.conditions or manifest["conditions"],
                "platform": platform.platform(),
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            }
            try:
                session["gpu"] = gpu_command("name,driver_version,memory.total,memory.free")
            except (OSError, subprocess.SubprocessError) as error:
                session["gpu_probe_error"] = str(error)
            manifest["sessions"].append(session)
            save_manifest(directory, manifest)
            return 0 if run_campaign(config, api, directory, manifest, groups, stop) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, httpx.HTTPError, subprocess.SubprocessError) as error:
        print(f"Campagna interrotta: {error}", file=sys.stderr)
        sys.exit(2)
