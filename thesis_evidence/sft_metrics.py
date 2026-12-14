"""Elabora un run SFT concluso, offline e in una nuova directory di artefatti."""

import argparse
import json
import re
import shutil
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from thesis_evidence import metrics
from thesis_evidence import run_sft_campaign as campaign

WEIGHTS = "281bc340bb77dd108a3639cb0e7e13c0da81fe818056bd6e6a3071c6a8406ed4"
CITATION = re.compile(r"\bFONTE_[0-9]+\b", re.IGNORECASE)
HEADINGS = ("Causa probabile", "Evidenze", "Verifiche consigliate", "Fonti consultate")
REVIEW_COLUMNS = (
    "evaluation_id",
    "question",
    "incident_context",
    "expected_root_cause",
    "expected_answer",
    "relevant_documents",
    "risposta_generata",
    "fonti_recuperate",
    "passaggi_citati",
    "correttezza",
    "pertinenza",
    "completezza",
    "azionabilita",
    "chiarezza",
    "qualita_citazioni",
    "esito_causa_radice",
    "errore_principale",
    "note",
    "stato",
)
FIGURES = {
    "figure_5_1_dataset.png": (
        "Distribuzione dello split analizzato per fault, domanda e complessità."
    ),
    "figure_5_2_trace_example.png": "Trace Payment storica, riutilizzata come esempio di input.",
    "figure_5_3_response_example.png": "Estratti SFT di E0 ed E4 sulla stessa domanda.",
    "figure_6_1_retrieval_k.png": "Recall, MRR e Hit Rate a K=1, 3 e 5 per E1–E4.",
    "figure_6_2_query_type.png": "Recall@5 per tipo di domanda e configurazione RAG.",
    "figure_6_4_latency.png": "Latenze medie di generazione, retrieval e reranking.",
    "figure_6_5_tokens.png": "Token medi di input e output per richiesta.",
    "figure_6_6_gpu.png": "Utilizzo medio GPU e VRAM massima negli intervalli misurati.",
    "figure_6_7_retrieval_latency.png": "Associazione descrittiva tra Recall@5 e latenza media.",
    "figure_6_8_retrieval_errors.png": "Copertura parziale e assenza di documenti rilevanti a K=5.",
    "sft_latency_distribution.png": "Distribuzione della latenza totale per richiesta E0–E4.",
    "sft_response_checks.png": "Conteggi dei controlli formali, senza punteggi semantici.",
}


def load_run(run):
    manifest = metrics.read_json(run / "manifest.json")
    mode = manifest.get("mode")
    if (
        manifest.get("schema") != campaign.SCHEMA
        or manifest.get("run_id") != run.name
        or manifest.get("status") != "complete"
        or not manifest.get("finished")
        or mode not in {"pilot", "test"}
    ):
        raise ValueError("È richiesto un manifesto SFT completo di tipo pilot o test")
    identity = manifest["identity"]
    digest = identity["ollama_digest"].removeprefix("sha256:")
    if (
        identity["model"] != campaign.MODEL
        or identity["weights_sha256"] != WEIGHTS
        or not re.fullmatch(r"[a-f0-9]{64}", digest)
        or identity["ollama_id"] != digest[:12]
        or WEIGHTS not in identity["modelfile"]
        or identity["parameters"] != campaign.PARAMETERS
    ):
        raise ValueError("Identità del generatore o parametri SFT incoerenti")
    if (
        identity["config"]["llm"]["model"] != campaign.MODEL
        or identity["config"]["retrieval"]["top_k"] != 5
        or identity["config"]["reranker"]["candidate_top_n"] != 20
    ):
        raise ValueError("Configurazione sperimentale incompatibile")
    split = campaign.MODES[mode][0]
    dataset, groups = campaign.load_plan(mode)
    historical, dataset_hash = campaign.verify_dataset(dataset)
    if (
        manifest["dataset_sha256"] != dataset_hash
        or identity["files_sha256"].get(dataset.as_posix()) != dataset_hash
    ):
        raise ValueError("Hash del dataset incoerente con il manifesto SFT")
    for filename, key in (("dense.index", "index_sha256"), ("chunks.json", "chunks_sha256")):
        hashes = [
            value for path, value in identity["files_sha256"].items() if Path(path).name == filename
        ]
        if hashes != [historical[key].lower()]:
            raise ValueError(f"Hash dell'artefatto incoerente: {filename}")
    for i, variant in enumerate(campaign.VARIANTS):
        config_path = Path("configs/experiments") / f"{variant}.yaml"
        expected = campaign.ExperimentConfigurationLoader().load(config_path)
        if identity["variants"].get(f"E{i}") != expected.model_dump(mode="json", by_alias=True):
            raise ValueError(f"Configurazione E{i} incoerente")
    plan = {key: [case.id for case in cases] for key, cases in groups.items()}
    files = {
        path.name for path in run.glob("*.jsonl") if path.name.startswith(("development_", "test_"))
    }
    if manifest["plan"] != plan or files != {f"{key}.jsonl" for key in groups}:
        raise ValueError("Piano o file delle risposte incompatibili con lo split")
    expected_progress = manifest["progress"]
    answers = campaign.reconcile(run, groups, manifest)
    counts = campaign.totals(manifest)
    if manifest["progress"] != expected_progress or counts["missing"] or counts["failed"]:
        raise ValueError(f"Manifesto e risposte misurate incoerenti: {counts}")
    catalog_path = metrics.DATASET / "catalog.csv"
    if metrics.sha256(catalog_path) != historical["dataset_sha256_local"]["catalog.csv"].upper():
        raise ValueError("Il catalogo dei casi è diverso da quello storico")
    catalog = [row for row in metrics.read_csv(catalog_path) if row["split"] == split]
    cases = {case.id: case for case in next(iter(groups.values()))}
    if len(catalog) != len(cases) or {row["case_id"] for row in catalog} != set(cases):
        raise ValueError("Catalogo non allineato al dataset")
    for row in catalog:
        case = cases[row["case_id"]]
        row["relevant_documents"] = case.relevantDocuments
    return manifest, answers, cases, catalog, counts


def response_checks(answer):
    cited = sorted({match.upper() for match in CITATION.findall(answer.generatedAnswer)})
    allowed = {source.citationId for source in answer.retrievedSources}
    recognized = re.sub(r"[*_#\x60]", "", answer.generatedAnswer)
    missing = [
        heading
        for heading in HEADINGS
        if not re.search(
            rf"(?im)^\s*(?:[-•]\s+|\d+[.)]\s+)?{re.escape(heading)}\s*(?::|$)", recognized
        )
    ]
    return cited, {
        "empty_answer": not answer.generatedAnswer.strip(),
        "no_citations": not cited,
        "no_citations_with_sources": bool(allowed) and not cited,
        "invalid_citations": "|".join(sorted(set(cited) - allowed)),
        "missing_headings": "|".join(missing),
    }


def model_rows(answers, cases):
    rankings, requests, checks, review = [], [], [], []
    examples = {}
    example_case = next(iter(cases))
    for group, rows in answers.items():
        label = group.rsplit("_", 1)[1]
        for case_id, answer in rows.items():
            case = cases[case_id]
            sources = answer.retrievedSources
            key = {"configuration": label, "case_id": case_id}
            if label != "E0":
                if (
                    len(sources) != 5
                    or [s.rank for s in sources] != list(range(1, 6))
                    or len({s.citationId for s in sources}) != len(sources)
                ):
                    raise ValueError(f"Graduatoria incompleta o non valida: {label}/{case_id}")
                rankings.append({**key, "sources": [source.source for source in sources]})
            requests.append(
                {
                    **key,
                    "source_count": len(sources),
                    "operational_metrics": answer.operationalMetrics.model_dump(by_alias=True),
                }
            )
            cited, flags = response_checks(answer)
            checks.append({**key, "citations": "|".join(cited), **flags})
            review.append(
                {
                    **key,
                    "question": case.question,
                    "incident_context": case.incidentContext,
                    "expected_root_cause": case.expectedRootCause,
                    "expected_answer": case.expectedAnswer,
                    "relevant_documents": " | ".join(case.relevantDocuments),
                    "risposta_generata": answer.generatedAnswer,
                    "fonti_recuperate": " | ".join(f"{s.citationId}: {s.source}" for s in sources),
                    "passaggi_citati": " | ".join(cited),
                }
            )
            if case_id == example_case and label in {"E0", "E4"}:
                examples[label] = {
                    "case_id": case_id,
                    "source_count": len(sources),
                    "answer_prefix": answer.generatedAnswer[:400],
                    "answer_longer_than_excerpt": len(answer.generatedAnswer) > 280,
                }
    return rankings, requests, checks, review, examples


def stratified(rows, catalog):
    by_id = {row["case_id"]: row for row in catalog}
    result = []
    for field in ("failure_type", "query_type"):
        groups = defaultdict(list)
        for row in rows:
            groups[row["configuration"], row["K"], by_id[row["case_id"]][field]].append(row)
        for (configuration, k, stratum), group in sorted(groups.items()):
            result.append(
                {
                    "dimension": field,
                    "stratum": stratum,
                    "configuration": configuration,
                    "K": k,
                    "n_cases": len(group),
                    **{
                        name: statistics.mean(row[key] for row in group)
                        for name, key in (
                            ("mean_recall", "recall"),
                            ("mean_precision", "precision"),
                            ("hit_rate", "hit"),
                            ("mrr_at_k", "rr"),
                            ("mean_ndcg_binary", "ndcg_binary"),
                        )
                    },
                }
            )
    return result


def extra_figures(output, requests, summaries):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    labels = metrics.CONFIGURATIONS
    durations = [
        [row["total_ms"] / 1000 for row in requests if row["configuration"] == label]
        for label in labels
    ]
    boxes = ax.boxplot(durations, patch_artist=True, showmeans=True)
    for box, label in zip(boxes["boxes"], labels):
        box.set_facecolor(metrics.COLORS[label])
        box.set_alpha(0.65)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylabel("Latenza totale (s/richiesta)")
    ax.set_title("Distribuzione della latenza totale")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output / "sft_latency_distribution.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for i, (field, name) in enumerate(
        (
            ("invalid_citations", "ID di citazione estraneo"),
            ("no_citations_with_sources", "Fonti disponibili, citazioni assenti"),
            ("missing_headings", "Almeno un'intestazione assente"),
        )
    ):
        ax.bar(
            [x + (i - 1) * 0.24 for x in range(len(labels))],
            [row[field] for row in summaries],
            0.24,
            label=name,
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Numero di risposte")
    ax.set_title("Controlli formali sulle risposte SFT")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output / "sft_response_checks.png", dpi=300)
    plt.close(fig)


def write_review(output, review, seed):
    import random

    shuffled = list(review)
    random.Random(seed).shuffle(shuffled)
    mapping = []
    for i, row in enumerate(shuffled, start=1):
        row["evaluation_id"] = f"SFT-{i:04d}"
        mapping.append({key: row[key] for key in ("evaluation_id", "configuration", "case_id")})
    # CSV da importare come testo nel foglio Valutazioni; i campi della rubrica restano vuoti.
    metrics.write_csv(output / "valutazione_sft.csv", shuffled, REVIEW_COLUMNS)
    metrics.write_csv(output / "valutazione_mappa.csv", mapping, tuple(mapping[0]))


def write_report(output, run, manifest, counts, gpu, checks, events):
    files = sorted(path.name for path in (output / "figure").glob("*.png"))
    gpu_phases = Counter(row["phase"] for row in gpu)
    warmups = sum(row.get("event") == "start" and row.get("phase") == "warmup" for row in events)
    duration = (
        datetime.fromisoformat(manifest["finished"]) - datetime.fromisoformat(manifest["started"])
    ).total_seconds()
    overlap = [row for row in checks if row["invalid_citations"]]
    report = {
        "run_id": run.name,
        "split": campaign.MODES[manifest["mode"]][0],
        "counts": counts,
        "warmup_started": warmups,
        "gpu_samples_by_phase": dict(gpu_phases),
        "campaign_wall_seconds": duration,
        "invalid_citation_cases": overlap,
    }
    (output / "controlli.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "LEGGIMI.txt").write_text(
        f"Campagna {run.name} · {report['split']} · {counts['completed']} risposte misurate\n"
        f"Condizioni dichiarate: {manifest['conditions']}\n"
        f"Durata complessiva: {duration:.3f} s (include avvio, warm-up e log; "
        "in caso di ripresa include la pausa). Le latenze in tabella sono per richiesta.\n"
        f"Warm-up avviati: {warmups}. Campioni GPU per fase: {dict(gpu_phases)}.\n\n"
        "Retrieval (E1–E4, E0 N/A). K conta le posizioni dei chunk: si mantengono le "
        "posizioni originali, un documento rilevante conta solo alla prima occorrenza. "
        "Recall = rilevanti unici recuperati / rilevanti attesi. Precision = rilevanti unici "
        "/ K. Hit = almeno un rilevante. RR = inverso del primo rango rilevante entro K; "
        "MRR = media dei RR. nDCG binario sconta la posizione con log2(rango+1) e "
        "normalizza sul ranking ideale. Le aggregazioni sono medie per caso.\n"
        "Prestazioni: latenza in ms, deviazione standard campionaria e P95 interpolato. "
        "Cap token = output >= 3072, indicatore osservabile privo del motivo di terminazione. "
        "Solo i campioni GPU con fase measured entrano in gpu_summary.csv. Misurano l'intera GPU. "
        "Le configurazioni senza campioni non compaiono nel grafico GPU. Il runner attuale "
        "campiona GPU nel pilota e nel collaudo; il test può non avere tali dati.\n"
        "Controlli formali: presenza di token FONTE_n, confronto con gli ID restituiti e "
        "quattro intestazioni riconoscibili a inizio riga. Varianti nelle intestazioni possono "
        "attivare il controllo. L'assenza di citazioni in E0 è attesa quando non ci sono fonti. "
        "L'appartenenza di un ID alle fonti non dimostra che supporti un'affermazione.\n"
        "Le colonne di giudizio in valutazione_sft.csv sono vuote. Importare CSV UTF-8 come "
        "testo nelle colonne del foglio Valutazioni di una copia della scheda originale. "
        "Usare valutazione_mappa.csv dopo l'annotazione; contiene la chiave di associazione. "
        "Rubrica originale: correttezza, pertinenza, completezza, azionabilità, chiarezza e "
        "qualità citazioni (0–3), esito causa radice, errore principale e note.\n"
        "Confrontare latenze con la campagna storica solo dopo aver verificato ambiente e "
        "condizioni operative; le differenze osservate non stimano un effetto causale.\n\n"
        "Mappa artefatti. I CSV in tabelle/ conservano i nomi storici quando equivalenti. "
        "retrieval_strata.csv, response_checks.csv, response_check_summary.csv, "
        "gpu_phases.csv e configuration_summary.csv sono aggiunte SFT. "
        "Le figure numerate corrispondono agli artefatti storici; figure_5_2 è una trace "
        "storica, figure_5_3 usa le risposte SFT, i due file sft_*.png sono nuovi. "
        "Il manifesto riprodotto è accompagnato dagli hash degli input grezzi. "
        "Il pacchetto non contiene giudizi qualitativi.\n\n"
        + "\n".join(f"{name} · {FIGURES[name]}" for name in files)
        + "\n",
        encoding="utf-8",
    )


def build(run, output):
    manifest, answers, cases, catalog, counts = load_run(run)
    rankings, requests, checks, review, examples = model_rows(answers, cases)
    gpu_path = run / "gpu_samples.csv"
    gpu = metrics.read_csv(gpu_path) if gpu_path.is_file() else []
    events_path = run / "events.jsonl"
    events = metrics.read_jsonl(events_path) if events_path.is_file() else []
    case_rows, retrieval, types = metrics.calculate_retrieval(catalog, rankings)
    request_rows, latency, tokens, gpu_summary = metrics.calculate_generation(
        requests,
        gpu,
        require_gpu=False,
    )
    metrics.generate_tables(
        output, case_rows, retrieval, types, request_rows, latency, tokens, gpu_summary
    )
    tables = output / "tabelle"
    strata = stratified(case_rows, catalog)
    metrics.write_csv(tables / "retrieval_strata.csv", strata, tuple(strata[0]))
    metrics.write_csv(tables / "response_checks.csv", checks, tuple(checks[0]))
    summaries = [
        {
            "configuration": label,
            **{
                field: sum(bool(row[field]) for row in checks if row["configuration"] == label)
                for field in (
                    "empty_answer",
                    "no_citations",
                    "no_citations_with_sources",
                    "invalid_citations",
                    "missing_headings",
                )
            },
        }
        for label in metrics.CONFIGURATIONS
    ]
    metrics.write_csv(tables / "response_check_summary.csv", summaries, tuple(summaries[0]))
    phases = [
        {"configuration": label, "phase": phase, "samples": n}
        for (label, phase), n in sorted(
            Counter((row["configuration"], row["phase"]) for row in gpu).items()
        )
    ]
    metrics.write_csv(tables / "gpu_phases.csv", phases, ("configuration", "phase", "samples"))
    by_label = {row["configuration"]: row for row in retrieval if row["K"] == 5}
    combined = []
    for timing, token in zip((row for row in latency if row["phase"] == "total"), tokens):
        label = timing["configuration"]
        combined.append(
            {
                **{
                    key: timing[key] for key in ("configuration", "n_requests", "mean_ms", "p95_ms")
                },
                **{
                    key: by_label.get(label, {}).get(key, "N/A")
                    for key in (
                        "mean_recall",
                        "mean_precision",
                        "hit_rate",
                        "mrr_at_k",
                        "mean_ndcg_binary",
                    )
                },
                "total_tokens": (
                    token["total_input_tokens"] + token["total_output_tokens"]
                    if token["token_available"]
                    else "N/A"
                ),
                "at_output_cap": token["at_output_cap"] if token["token_available"] else "N/A",
            }
        )
    metrics.write_csv(tables / "configuration_summary.csv", combined, tuple(combined[0]))
    metrics.generate_figures(
        output,
        catalog,
        case_rows,
        retrieval,
        types,
        latency,
        tokens,
        gpu_summary,
        False,
        sft_examples=examples,
    )
    extra_figures(output / "figure", request_rows, summaries)
    write_review(output, review, manifest["run_id"])
    write_report(output, run, manifest, counts, gpu, checks, events)
    shutil.copyfile(run / "manifest.json", output / "manifest.json")


def fingerprint(run):
    return {
        path.name: campaign.sha256(path)
        for path in run.iterdir()
        if path.is_file() and (path.suffix in {".csv", ".jsonl"} or path.name == "manifest.json")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--output-name", default="artifacts")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{12}", args.run_id):
        parser.error("ID del run SFT non valido")
    if not re.fullmatch(r"artifacts(?:-[a-zA-Z0-9_-]+)?", args.output_name):
        parser.error("--output-name deve essere artifacts oppure artifacts-NOME")
    run = campaign.RUNS / args.run_id
    target = run / args.output_name
    if not run.resolve().is_relative_to(campaign.RUNS.resolve()) or target.exists():
        parser.error("Percorso esterno agli output SFT oppure destinazione già esistente")
    before = fingerprint(run)
    with TemporaryDirectory(dir=run, prefix=".metrics-") as directory:
        output = Path(directory) / "package"
        output.mkdir()
        build(run, output)
        if fingerprint(run) != before:
            raise ValueError("Gli input grezzi sono cambiati durante l'elaborazione")
        (output / "input_sha256.json").write_text(json.dumps(before, indent=2), encoding="utf-8")
        output.rename(target)
    print(f"Pacchetto SFT: {target}")


if __name__ == "__main__":
    main()
