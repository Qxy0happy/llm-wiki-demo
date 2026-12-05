"""Hard performance budgets for the 20-page demo (SPEC part 2, section 11.6).

The default test run excludes this module via ``addopts = -m 'not perf'``;
run the budgets explicitly with ``uv run pytest -m perf``.  Each test performs
the documented warmup, then asserts the median of the timed runs is strictly
below its budget.  A failure reports the budget id, median, budget, platform,
CPU, Python/package versions, and the demo fixture manifest SHA.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import statistics
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

# Single-threaded BLAS: the budgets are measured against a fixed thread count.
# ``tests/conftest.py`` already installs these defaults before any test module
# is imported; assigning here makes the requirement explicit at the point of
# measurement.  Must happen before scipy/numpy are first imported.
for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

from wikimem.agent import prefetch_candidates
from wikimem.cache_manager import build_static_prefix
from wikimem.compiler import run_index
from wikimem.config import load_config
from wikimem.graph_engine import (
    personalized_pagerank,
    read_graph_metrics,
    scan_wiki,
)
from wikimem.models import Config, GraphMetrics, Page, StaticPrefix
from wikimem.retrieval import (
    EmbeddingTable,
    build_seed_recall,
    load_mock_embeddings,
)
from wikimem.tokenizer import estimate_tokens

pytestmark = pytest.mark.perf

REPO_ROOT = Path(__file__).resolve().parents[2]
TOP_K = 15

P1_BUDGET_MS = 1000.0
P1_WARMUP = 1
P1_RUNS = 5

P2_BUDGET_MS = 10.0
P2_WARMUP = 20
P2_RUNS = 200

P3_BUDGET_MS = 50.0
P3_WARMUP = 5
P3_RUNS = 20


# ---------------------------------------------------------------------------
# Demo fixture
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _demo_generator() -> types.ModuleType:
    """Load the repository-root demo generator without spawning a process."""

    path = REPO_ROOT / "seed_demo_wiki.py"
    spec = importlib.util.spec_from_file_location("wikimem_demo_generator", path)
    if spec is None or spec.loader is None:  # pragma: no cover - build artefact
        raise AssertionError(f"cannot load demo generator at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest_sha256(workspace: Path) -> str:
    """SHA-256 of the sorted ``path sha256`` demo manifest (wiki/raw/acceptance)."""

    files = [path for path in (workspace / "wiki").glob("*") if path.is_file()]
    files += [path for path in (workspace / "raw").rglob("*") if path.is_file()]
    files.append(workspace / "acceptance.json")
    lines: list[str] = []
    for path in sorted(files, key=lambda item: item.relative_to(workspace).as_posix()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{path.relative_to(workspace).as_posix()} {digest}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _prepare_copy(template: Path, workspace: Path) -> Config:
    """Copy the pristine demo outside any timed region and load its config."""

    shutil.copytree(template, workspace)
    return load_config(workspace, mock=True, env={})


@dataclass(frozen=True)
class _IndexedDemo:
    config: Config
    pages: tuple[Page, ...]
    metrics: GraphMetrics
    embeddings: EmbeddingTable
    edges: tuple[tuple[str, str], ...]
    ids: tuple[str, ...]
    query: str
    prefix: StaticPrefix


@pytest.fixture(scope="module")
def demo_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ[name] == "1", f"{name} must be 1 for perf measurements"

    template = tmp_path_factory.mktemp("demo-template")
    pages, raws = _demo_generator().seed(template)
    assert (pages, raws) == (20, 8), "demo fixture drifted from the calibration"
    return template


@pytest.fixture(scope="module")
def fixture_sha(demo_template: Path) -> str:
    return _manifest_sha256(demo_template)


@pytest.fixture(scope="module")
def indexed_demo(
    demo_template: Path, tmp_path_factory: pytest.TempPathFactory
) -> _IndexedDemo:
    """One indexed demo workspace shared by the read-only P2/P3 measurements."""

    workspace = tmp_path_factory.mktemp("demo-indexed") / "workspace"
    config = _prepare_copy(demo_template, workspace)
    run_index(workspace=workspace, config=config, top_n=TOP_K)

    scan = scan_wiki(workspace)
    pages = tuple(sorted(scan.pages, key=lambda page: page.id))
    metrics = read_graph_metrics(workspace)
    assert metrics is not None
    embeddings = load_mock_embeddings(workspace, pages)
    acceptance = json.loads((workspace / "acceptance.json").read_text(encoding="utf-8"))
    return _IndexedDemo(
        config=config,
        pages=pages,
        metrics=metrics,
        embeddings=embeddings,
        edges=tuple(scan.edges),
        ids=tuple(page.id for page in pages),
        query=str(acceptance["scenario1"]["query"]),
        prefix=build_static_prefix(pages, metrics, config),
    )


# ---------------------------------------------------------------------------
# Measurement and diagnostics
# ---------------------------------------------------------------------------


def _measure(function, *, warmup: int, runs: int) -> tuple[float, list[float]]:
    """Ignore ``warmup`` calls, then return the median of ``runs`` timings in ms."""

    for _ in range(warmup):
        function()
    samples: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        function()
        samples.append((time.perf_counter() - started) * 1000.0)
    return statistics.median(samples), samples


def _distribution_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "unknown"


def _cpu_description() -> str:
    model = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    label = model or platform.processor() or platform.machine() or "unknown"
    cores = os.cpu_count()
    if cores:
        return f"{label} ({platform.machine()}, {cores} logical cores)"
    return f"{label} ({platform.machine()})"


def _environment(fixture_sha: str) -> str:
    versions = ", ".join(
        f"{name}={_distribution_version(name)}"
        for name in ("numpy", "scipy", "rank_bm25", "pytest", "wikimem")
    )
    return (
        f"platform={platform.platform()}; cpu={_cpu_description()}; "
        f"python={platform.python_implementation()} "
        f"{platform.python_version()}; versions=[{versions}]; "
        f"fixture_sha256={fixture_sha}"
    )


def _assert_within_budget(
    *,
    budget_id: str,
    median_ms: float,
    budget_ms: float,
    samples: list[float],
    fixture_sha: str,
) -> None:
    if median_ms < budget_ms:
        return
    raise AssertionError(
        f"{budget_id} exceeded budget: median={median_ms:.3f} ms, "
        f"budget<{budget_ms:g} ms, runs={len(samples)}, "
        f"min={min(samples):.3f} ms, max={max(samples):.3f} ms; "
        + _environment(fixture_sha)
    )


@dataclass
class _LLMMeter:
    """Counts any real LLM client construction, call, and prompt tokens."""

    client_constructions: int = 0
    calls: int = 0
    prompt_tokens: int = 0

    def fake_module(self) -> types.ModuleType:
        meter = self

        class _ChatCompletions:
            def create(self, **kwargs: object) -> object:
                meter.calls += 1
                meter.prompt_tokens += _payload_tokens(kwargs.get("messages"))
                return types.SimpleNamespace(
                    choices=[], usage=types.SimpleNamespace(total_tokens=0)
                )

        class _Embeddings:
            def create(self, **kwargs: object) -> object:
                meter.calls += 1
                meter.prompt_tokens += _payload_tokens(kwargs.get("input"))
                return types.SimpleNamespace(
                    data=[], usage=types.SimpleNamespace(total_tokens=0)
                )

        class OpenAI:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                meter.client_constructions += 1
                self.chat = types.SimpleNamespace(completions=_ChatCompletions())
                self.embeddings = _Embeddings()

        module = types.ModuleType("openai")
        setattr(module, "OpenAI", OpenAI)
        return module


def _payload_tokens(payload: object) -> int:
    text = json.dumps(payload, ensure_ascii=False, default=repr)
    return max(1, estimate_tokens(text))


def _assert_zero_llm(meter: _LLMMeter, fixture_sha: str) -> None:
    if meter.client_constructions or meter.calls or meter.prompt_tokens:
        raise AssertionError(
            "P3 LLM budget violated: mock query preprocessing must make 0 LLM "
            f"calls and use 0 tokens; client_constructions={meter.client_constructions}, "
            f"calls={meter.calls}, prompt_tokens={meter.prompt_tokens}; "
            + _environment(fixture_sha)
        )


# ---------------------------------------------------------------------------
# P1: full 20-page index, warm 1, median of 5, <1000 ms
# ---------------------------------------------------------------------------


def test_p1_full_index_budget(
    demo_template: Path, fixture_sha: str, tmp_path: Path
) -> None:
    warmup_workspace = tmp_path / "p1-warmup"
    warmup_config = _prepare_copy(demo_template, warmup_workspace)
    run_index(workspace=warmup_workspace, config=warmup_config, top_n=TOP_K)

    samples: list[float] = []
    report = None
    for index in range(P1_RUNS):
        workspace = tmp_path / f"p1-run-{index}"
        config = _prepare_copy(demo_template, workspace)
        started = time.perf_counter()
        report = run_index(workspace=workspace, config=config, top_n=TOP_K)
        samples.append((time.perf_counter() - started) * 1000.0)

    assert report is not None
    assert report.graph["nodes"] == 20 and report.graph["edges_directed"] == 74
    _assert_within_budget(
        budget_id="P1 index",
        median_ms=statistics.median(samples),
        budget_ms=P1_BUDGET_MS,
        samples=samples,
        fixture_sha=fixture_sha,
    )


# ---------------------------------------------------------------------------
# P2: single PPR with 4 seeds, Top-15, warm 20, median of 200, <10 ms
# ---------------------------------------------------------------------------


def test_p2_single_ppr_budget(indexed_demo: _IndexedDemo, fixture_sha: str) -> None:
    recall = build_seed_recall(
        indexed_demo.pages,
        indexed_demo.embeddings,
        indexed_demo.query,
        indexed_demo.config,
    )
    seeds = {hit.node_id: hit.seed_weight for hit in recall.rrf[:4]}
    assert len(seeds) == 4

    def run_ppr():
        return personalized_pagerank(
            indexed_demo.ids,
            indexed_demo.edges,
            seeds,
            alpha=indexed_demo.config.ppr.alpha,
            beta=indexed_demo.config.ppr.beta,
        ).ranking[:TOP_K]

    median_ms, samples = _measure(run_ppr, warmup=P2_WARMUP, runs=P2_RUNS)
    assert len(run_ppr()) == TOP_K
    _assert_within_budget(
        budget_id="P2 ppr",
        median_ms=median_ms,
        budget_ms=P2_BUDGET_MS,
        samples=samples,
        fixture_sha=fixture_sha,
    )


# ---------------------------------------------------------------------------
# P3: query preprocessing with the prefix already built, warm 5, 20 runs, <50 ms
# ---------------------------------------------------------------------------


def test_p3_query_preprocessing_budget(
    indexed_demo: _IndexedDemo,
    fixture_sha: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _LLMMeter()
    monkeypatch.setitem(sys.modules, "openai", meter.fake_module())

    def run_prefetch():
        return prefetch_candidates(
            pages=indexed_demo.pages,
            metrics=indexed_demo.metrics,
            embeddings=indexed_demo.embeddings,
            edges=indexed_demo.edges,
            query=indexed_demo.query,
            config=indexed_demo.config,
            top_k=TOP_K,
        )

    median_ms, samples = _measure(run_prefetch, warmup=P3_WARMUP, runs=P3_RUNS)

    result = run_prefetch()
    _assert_zero_llm(meter, fixture_sha)
    assert result.cards and len(result.cards) <= TOP_K
    assert result.seed_recall.rrf
    assert result.ppr_ranking
    rebuilt = build_static_prefix(
        indexed_demo.pages, indexed_demo.metrics, indexed_demo.config
    )
    assert rebuilt.sha256 == indexed_demo.prefix.sha256

    _assert_within_budget(
        budget_id="P3 query preprocessing",
        median_ms=median_ms,
        budget_ms=P3_BUDGET_MS,
        samples=samples,
        fixture_sha=fixture_sha,
    )
