"""MTEB-style document task registry with direct per-task data resolution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any


DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "DCI_DATA_ROOT",
        "/mnt/afs2/202611/embedding_models/dci-bench/eval_data/dci_bench_v1",
    )
)
TIERS: dict[str, int] = {"lite": 200, "full": 1000}
SPLITS: tuple[str, ...] = ("smoke", "dev", "test")


@dataclass(frozen=True)
class DocumentTask:
    """Definition of one frozen DCI-Bench document retrieval task."""

    name: str
    domain: str
    language: str
    dataset: str
    translated: bool = False
    task_instruction: str = ""
    data_root: Path | None = None

    def resolve_root(self, data_root: str | Path | None = None) -> Path:
        if data_root is not None:
            return Path(data_root).resolve()
        if self.data_root is not None:
            return Path(self.data_root).resolve()
        env_root = os.environ.get("DCI_DATA_ROOT")
        if env_root:
            return Path(env_root).resolve()
        return DEFAULT_DATA_ROOT.resolve()

    def task_dir(self, data_root: str | Path | None = None) -> Path:
        return self.resolve_root(data_root) / "tasks" / self.name

    def corpus_dir(self, data_root: str | Path | None = None) -> Path:
        tdir = self.task_dir(data_root)
        direct = tdir / "corpus"
        if direct.is_dir():
            return direct
        # Fallback to shared_corpus.json if corpus/ isn't directly under task_dir
        sc = self.pool_dir("full", data_root=data_root) / "shared_corpus.json"
        if sc.is_file():
            payload = json.loads(sc.read_text(encoding="utf-8"))
            return Path(payload["corpus"]).resolve()
        return self.pool_dir("full", data_root=data_root) / "workspaces" / self.name / "corpus"

    def pool_dir(self, tier: str, data_root: str | Path | None = None) -> Path:
        if tier not in TIERS:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {tuple(TIERS)}")
        return self.task_dir(data_root) / tier

    def metadata_dir(self, tier: str, data_root: str | Path | None = None) -> Path:
        return self.pool_dir(tier, data_root=data_root) / "metadata" / self.name

    def splits(self, data_root: str | Path | None = None) -> dict[str, Any]:
        splits_path = self.task_dir(data_root) / "splits.json"
        if splits_path.is_file():
            return json.loads(splits_path.read_text(encoding="utf-8"))
        manifest_path = self.resolve_root(data_root) / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            row = manifest["tasks"][self.name]
            return {
                "task": self.name,
                "domain": self.domain,
                "language": self.language,
                "dataset": self.dataset,
                "translated": self.translated,
                "task_instruction": self.task_instruction,
                "query_ids": row["query_ids"],
                "query_groups": row["query_groups"],
            }
        raise FileNotFoundError(f"Missing splits.json and manifest.json for task {self.name!r}")

    def query_ids(self, split: str = "test", data_root: str | Path | None = None) -> list[str]:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
        return list(self.splits(data_root)["query_ids"][split])

    def query_groups(self, data_root: str | Path | None = None) -> dict[str, str]:
        return dict(self.splits(data_root)["query_groups"])

    def load_queries(self, tier: str = "full", data_root: str | Path | None = None) -> dict[str, str]:
        path = self.metadata_dir(tier, data_root=data_root) / "queries.jsonl"
        return {
            row["_id"]: row["text"]
            for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        }

    def load_qrels(self, tier: str = "full", data_root: str | Path | None = None) -> dict[str, dict[str, float]]:
        path = self.metadata_dir(tier, data_root=data_root) / "qrels.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def load_candidates(
        self,
        tier: str,
        split: str | None = None,
        data_root: str | Path | None = None,
    ) -> dict[str, list[str]]:
        path = self.metadata_dir(tier, data_root=data_root) / "candidate_pools.json"
        pools = json.loads(path.read_text(encoding="utf-8"))["pools"]
        selected = self.query_ids(split, data_root=data_root) if split is not None else sorted(pools)
        return {qid: sorted(pools[qid]["candidate_doc_ids"]) for qid in selected}

    def load_inventory(self, tier: str = "full", data_root: str | Path | None = None) -> dict[str, dict[str, Any]]:
        path = self.metadata_dir(tier, data_root=data_root) / "file_inventory.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {row["alias"]: row for row in raw.values()}

    def load_doc_id_files(self, tier: str = "full", data_root: str | Path | None = None) -> dict[str, str]:
        path = self.metadata_dir(tier, data_root=data_root) / "doc_id_files.json"
        return json.loads(path.read_text(encoding="utf-8"))


_RAW_TASK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "argumentation_en",
        "domain": "argumentation",
        "language": "en",
        "dataset": "ArguAna / BEIR arguana",
        "translated": False,
        "task_instruction": "Retrieve counterarguments to the query argument.",
    },
    {
        "name": "argumentation_zh",
        "domain": "argumentation",
        "language": "zh",
        "dataset": "VelikayaScarlet/CEDAR",
        "translated": False,
        "task_instruction": "检索与查询论点存在明确支持或反对关系的论点和证据。不要返回查询论点自身；仅话题相同不代表相关。",
    },
    {
        "name": "encyclopedia_en",
        "domain": "encyclopedia",
        "language": "en",
        "dataset": "dgslibisey/MuSiQue",
        "translated": False,
        "task_instruction": "Retrieve every encyclopedia paragraph needed to answer the question, including all intermediate hops. Return document IDs.",
    },
    {
        "name": "encyclopedia_zh",
        "domain": "encyclopedia",
        "language": "zh",
        "dataset": "miracl/miracl",
        "translated": False,
        "task_instruction": "检索能够回答该中文问题的百科段落，返回相关段落的文档 ID。",
    },
    {
        "name": "enterprise_en",
        "domain": "enterprise",
        "language": "en",
        "dataset": "Wix/WixQA",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "enterprise_zh",
        "domain": "enterprise",
        "language": "zh",
        "dataset": "Wix/WixQA",
        "translated": True,
        "task_instruction": "",
    },
    {
        "name": "finance_en",
        "domain": "finance",
        "language": "en",
        "dataset": "FiQA-2018 / BEIR fiqa",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "finance_zh",
        "domain": "finance",
        "language": "zh",
        "dataset": "simpleai/HC3-Chinese",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "general_qa_en",
        "domain": "general_qa",
        "language": "en",
        "dataset": "gapfill_beir_quora",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "general_qa_zh",
        "domain": "general_qa",
        "language": "zh",
        "dataset": "simpleai/HC3-Chinese",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "legal_en",
        "domain": "legal",
        "language": "en",
        "dataset": "AbhilashaRavichander/PrivacyQA_EMNLP",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "legal_zh",
        "domain": "legal",
        "language": "zh",
        "dataset": "oneal2000/STARD",
        "translated": False,
        "task_instruction": "给定中文法律咨询问题，检索回答该问题所需的中国法律或司法解释条文。",
    },
    {
        "name": "medical_en",
        "domain": "medical",
        "language": "en",
        "dataset": "abachaa/MedQuAD",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "medical_zh",
        "domain": "medical",
        "language": "zh",
        "dataset": "gapfill_mteb_cmedqa_retrieval",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "scientific_en",
        "domain": "scientific",
        "language": "en",
        "dataset": "QASPER",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "scientific_zh",
        "domain": "scientific",
        "language": "zh",
        "dataset": "neuclir/tech with neuclir/csl",
        "translated": True,
        "task_instruction": "根据中文科学检索问题，检索能够回答该问题的相关学术文献。",
    },
    {
        "name": "software_en",
        "domain": "software",
        "language": "en",
        "dataset": "MTEB/cqadupstack-retrieval",
        "translated": False,
        "task_instruction": "Retrieve Android questions that are duplicates of the query question.",
    },
    {
        "name": "software_zh",
        "domain": "software",
        "language": "zh",
        "dataset": "THUIR/T2Ranking",
        "translated": False,
        "task_instruction": "",
    },
    {
        "name": "web_en",
        "domain": "web",
        "language": "en",
        "dataset": "Tevatron/browsecomp-plus-corpus",
        "translated": False,
        "task_instruction": "Retrieve documents providing evidence needed to answer the web research query.",
    },
    {
        "name": "web_zh",
        "domain": "web",
        "language": "zh",
        "dataset": "gapfill_mteb_duretrieval",
        "translated": False,
        "task_instruction": "",
    },
)


DOCUMENT_TASKS: dict[str, DocumentTask] = {
    spec["name"]: DocumentTask(**spec) for spec in _RAW_TASK_SPECS
}
DOCUMENT_TASK_IDS: tuple[str, ...] = tuple(sorted(DOCUMENT_TASKS))


def register_task(task: DocumentTask) -> None:
    """Register or replace a DocumentTask at runtime."""
    if not task.name:
        raise ValueError("Task name must be non-empty")
    DOCUMENT_TASKS[task.name] = task


def get_task(name: str, *, data_root: str | Path | None = None) -> DocumentTask:
    """Resolve one task by exact name, optionally binding a custom data_root."""
    if name not in DOCUMENT_TASKS:
        raise ValueError(
            f"Unknown task {name!r}; available tasks: {', '.join(sorted(DOCUMENT_TASKS))}"
        )
    task = DOCUMENT_TASKS[name]
    if data_root is not None:
        return DocumentTask(
            name=task.name,
            domain=task.domain,
            language=task.language,
            dataset=task.dataset,
            translated=task.translated,
            task_instruction=task.task_instruction,
            data_root=Path(data_root).resolve(),
        )
    return task


def resolve_tasks(
    tasks: str | Sequence[str] | None = None,
    *,
    language: str | None = None,
    domain: str | None = None,
    data_root: str | Path | None = None,
) -> list[DocumentTask]:
    """Resolve task names/groups ('all', 'en', 'zh', comma/space separated) to DocumentTask objects."""
    if tasks is None:
        names = list(sorted(DOCUMENT_TASKS))
    else:
        values = [tasks] if isinstance(tasks, str) else list(tasks)
        tokens: list[str] = []
        for value in values:
            if not isinstance(value, str):
                raise ValueError("Task names must be strings")
            for part in value.split(","):
                name = part.strip()
                if not name:
                    raise ValueError("Task names must not be empty")
                tokens.append(name)
        if not tokens:
            raise ValueError("Select at least one task")
        expanded: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            low = token.lower()
            if low == "all":
                batch = sorted(DOCUMENT_TASKS)
            elif low in {"en", "zh"}:
                batch = sorted(t for t, spec in DOCUMENT_TASKS.items() if spec.language == low)
            else:
                batch = [token]
            for item in batch:
                if item not in seen:
                    seen.add(item)
                    expanded.append(item)
        names = expanded

    resolved = [get_task(name, data_root=data_root) for name in names]
    if language is not None:
        resolved = [t for t in resolved if t.language == language]
    if domain is not None:
        resolved = [t for t in resolved if t.domain == domain]
    if not resolved:
        raise ValueError("No tasks matched the requested selection")
    resolved.sort(key=lambda t: t.name)
    return resolved
