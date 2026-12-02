"""EXPLORATORY local patch (scratch worktree, never merged): the constant column filter.

`BENCH_CONST_FILTER=No|Yes bench run --arm B5` on a split that is not `test` answers every `filter_column`
invocation with the constant, calling no model for it; every other call site is routed as B5 routes it.
The real patched CHESS on the synthetic repository, with the scripted model of test_agent_wiring.py and
the facts of test_agent_arms.py: no network. Agent environment only."""
import json
import pickle

import pytest

pytest.importorskip("langchain_core")

from bench import barrier, paths  # noqa: E402
from bench.agent import hooks, runner  # noqa: E402
from bench.contracts import clusters  # noqa: E402
from bench.contracts.calls import read_calls, validate_calls  # noqa: E402
from bench.contracts.facts import write_fact  # noqa: E402
from bench.data import DataError  # noqa: E402
from bench.evaluate import evaluate  # noqa: E402
from test_agent_arms import adapters_for, rel, repo, set_config  # noqa: E402,F401  (repo: a fixture)
from test_agent_wiring import ScriptedChess  # noqa: E402

FILTER_ADAPTER = "slm:qwen3-8b+lora:qwen3-8b-c0"
AGENT_ADAPTER = "slm:qwen3-8b+lora:qwen3-8b-c3"
MARKER = "is_column_information_relevant"  # only the column filter's prompt carries it


def three_ways(texts, embedding):
    """A stand-in for the embedding model, shaped like the real allocation: the column filter's prompts
    to c0, the agents' own prompts to c3, every other prompt to c1."""
    return [[1.0, 0.0, 0.0] if MARKER in t else [0.0, 0.0, 1.0] if "agent, in a team" in t else [0.0, 1.0, 0.0]
            for t in texts]


class Recording(ScriptedChess):
    """The scripted model of one engine: it records every prompt that reaches it."""

    def __init__(self, engine, seen):
        super().__init__()
        self.engine, self.seen = engine, seen

    def invoke(self, messages):
        self.seen.append((self.engine, messages[-1].content))
        return super().invoke(messages)


@pytest.fixture
def b5(monkeypatch, repo):  # noqa: F811
    """B5 as registered, in small: c0 (the column filter) and c3 (the agents) on their adapters, c1 left with
    the production LLM. Returns a function that runs it and what it saw."""
    for name in (hooks.CONST_FILTER_ENV, hooks.CONST_FILTER_CLUSTER_ENV):
        monkeypatch.delenv(name, raising=False)
    choice = write_fact("J6", "choice", {"slm": "qwen3-8b"})
    embedding = {"model": "unit-test", "revision": "0" * 40, "max_seq_length": 128, "truncation": "head", "text": "prompt"}
    centroids = write_fact("J5", "centroids", {"embedding": embedding, "clusters": {
        "c0": [1.0, 0.0, 0.0], "c1": [0.0, 1.0, 0.0], "c3": [0.0, 0.0, 1.0]}})
    adapters = adapters_for(choice, centroids, ("c0", "c1", "c3"))
    allocation = write_fact("J7", "allocation", {"centroids": centroids.parent.name, "adapters": adapters.parent.name,
                                                 "allocation": {"c0": "slm", "c3": "slm"}})
    set_config(repo, B5={"choice": rel(choice), "centroids": rel(centroids), "adapters": rel(adapters),
                         "allocation": rel(allocation)})
    monkeypatch.setattr(clusters, "embed", three_ways)

    def run(answer=None, cluster="c0", split="train", ids=("1", "2"), arm="B5", **kwargs):
        if answer is not None:
            monkeypatch.setenv(hooks.CONST_FILTER_ENV, answer)
            if cluster:
                monkeypatch.setenv(hooks.CONST_FILTER_CLUSTER_ENV, cluster)
        built, seen = [], []
        monkeypatch.setattr(hooks, "chat_model",
                            lambda engine, temperature: built.append(engine) or Recording(engine, seen))
        run_dir = runner.run_agent(str(repo), arm, split, ids=list(ids), **kwargs)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        return run_dir, manifest, read_calls(run_dir / "calls.jsonl"), built, seen
    return run


def routed(calls):
    """What the router decided for every call but the column filter's, in the run's order."""
    return [(c["question_id"], c["call_site"], c["invocation_key"], c["cluster"], c["engine"])
            for c in calls if c["call_site"] != "filter_column"]


def schema_sent_to(calls, site="select_tables", question="1"):
    return next(c["prompt_messages"][-1]["content"] for c in calls
                if c["call_site"] == site and c["question_id"] == question)


@pytest.mark.parametrize("answer", ["No", "Yes"])
def test_every_column_gets_the_constant_and_no_engine_is_called_for_it(b5, answer):
    run_dir, manifest, calls, built, seen = b5(answer)
    assert manifest["status"] == "done" and validate_calls(calls) == [] and manifest["c1_errors"] == 0
    filtered = [c for c in calls if c["call_site"] == "filter_column"]
    assert len(filtered) >= 2 * 2  # every column of the question's schema, for both questions
    for call in filtered:
        # the shape CHESS's own parser yields for the model's JSON: FilterColumn keeps on `.lower() == "yes"`
        assert call["parsed_ok"] and call["parsed_output"]["is_column_information_relevant"] == answer
        assert set(call["parsed_output"]) == {"chain_of_thought_reasoning", "is_column_information_relevant"}
        assert json.loads(call["response_text"]) == call["parsed_output"]
        assert (call["engine"], call["model"], call["endpoint"], call["cluster"]) == (f"const:{answer}", f"const:{answer}", "fake", None)
        assert call["usage"] == {"input": 0, "cached_input": 0, "output": 0, "reasoning": 0, "source": "estimated"}
        assert (call["latency_ms"], call["attempt"], call["retry_of"], call["error"]) == (0, 1, None, None)
        assert MARKER in call["prompt_messages"][-1]["content"]  # the prompt CHESS wrote is kept, though never sent
    # no engine saw a column-filter prompt, and the filter's adapter was not even built (so need not be served)
    assert not [engine for engine, text in seen if MARKER in text]
    assert FILTER_ADAPTER not in built and FILTER_ADAPTER not in manifest["engines_required"]
    assert set(manifest["engines_required"]) == {"production_llm", AGENT_ADAPTER}  # what B5's other clusters need
    # nothing was routed for the filter: no router line either
    routes = [json.loads(line) for line in (run_dir / "routes.jsonl").read_text().splitlines()]
    assert routes and "filter_column" not in {r["call_site"] for r in routes}


def test_no_drops_every_column_and_yes_keeps_every_column(b5):
    """The decision reaches the agent's state: what select_tables is sent after the filter."""
    _, _, kept, _, _ = b5("Yes")
    _, _, dropped, _, _ = b5("No")
    schema_kept, schema_dropped = schema_sent_to(kept), schema_sent_to(dropped)
    columns = {c["invocation_key"].split(".", 1)[1] for c in kept if c["call_site"] == "filter_column"}
    assert columns and all(column in schema_kept for column in columns)
    assert len(schema_dropped) < len(schema_kept) and [column for column in columns if column not in schema_dropped]


@pytest.mark.parametrize("answer", ["No", "Yes"])
def test_the_other_call_sites_are_routed_exactly_as_b5_routes_them(b5, answer):
    _, plain_manifest, plain, plain_built, _ = b5()
    _, manifest, calls, _, seen = b5(answer)
    assert routed(calls) == routed(plain) and routed(calls)
    engines = {(c["call_site"], c["engine"]) for c in calls if c["call_site"] != "filter_column"}
    assert {engine for site, engine in engines if site.startswith("agent_")} == {AGENT_ADAPTER}
    assert {engine for site, engine in engines if not site.startswith("agent_")} == {"production_llm"}
    assert {engine for engine, _ in seen} == {AGENT_ADAPTER, "production_llm"}  # and they reached their engines
    assert len(seen) == len(routed(calls))
    # the same arm, facts, few-shot settings and questions as the plain B5 run
    same = ("arm", "split", "facts", "few_shot", "few_shot_k", "few_shot_sha256", "question_ids", "databases", "config_sha256")
    assert {k: manifest[k] for k in same} == {k: plain_manifest[k] for k in same}
    # and plain B5 is unchanged: it calls the filter's adapter, and carries no marker
    assert FILTER_ADAPTER in plain_built and {c["engine"] for c in plain if c["call_site"] == "filter_column"} == {FILTER_ADAPTER}
    assert "exploratory_const_filter" not in plain_manifest and "engines_required" not in plain_manifest
    assert plain_manifest["run_id"].startswith("agent-B5-train-") and plain_manifest["status"] == "done"


@pytest.mark.parametrize("answer", ["No", "Yes"])
def test_the_manifest_the_run_id_and_the_calls_carry_the_markers(b5, answer):
    run_dir, manifest, calls, _, _ = b5(answer)
    assert manifest["exploratory_const_filter"] == {"answer": answer, "unneeded_cluster": "c0"}
    assert manifest["run_id"].startswith(f"agent-B5-const{answer}-train-") and run_dir.name == manifest["run_id"]
    assert manifest["arm"] == "B5" and not manifest["run_id"].startswith("agent-B5-train-")
    assert {c["engine"] for c in calls if c["call_site"] == "filter_column"} == {f"const:{answer}"}
    assert {c["run_id"] for c in calls} == {manifest["run_id"]}
    scored = json.loads((evaluate(run_dir.name) / "manifest.json").read_text())  # the eval execution reads it as any run
    assert scored["n"] == 2


def test_without_the_unneeded_cluster_every_engine_of_b5_stays_required(b5):
    _, manifest, calls, built, seen = b5("No", cluster=None)
    assert FILTER_ADAPTER in built and FILTER_ADAPTER in manifest["engines_required"]  # checked, yet never called
    assert manifest["exploratory_const_filter"] == {"answer": "No", "unneeded_cluster": None}
    assert not [engine for engine, text in seen if MARKER in text]


def test_the_switch_is_refused_on_the_test_split(b5, monkeypatch):
    before = sorted(paths.RUNS.iterdir()) if paths.RUNS.exists() else []
    with pytest.raises(barrier.TestSplitLocked, match="BENCH_CONST_FILTER"):
        b5("No", split="test", ids=("9",))
    with pytest.raises(barrier.TestSplitLocked, match="BENCH_CONST_FILTER"):  # whatever the arm or the value
        b5("maybe", split="test", ids=("9",), arm="B0")
    # the two guards behind the first: opening a run of any kind on test, and the hooks of a test run
    with pytest.raises(barrier.TestSplitLocked, match="BENCH_CONST_FILTER"):
        runner.open_run({}, "config.yaml", "agent", "B5-constNo", "test", {"exploratory_const_filter": {}}, [])
    hooks.configure(runner.load_config(str(paths.ROOT / "config.yaml")))
    with pytest.raises(hooks.HarnessError, match="refused on the test split"):
        hooks.start_run("r", "B5", paths.ROOT / "calls.jsonl", allowed_call_sites=["filter_column"], const_filter="No")
    assert (sorted(paths.RUNS.iterdir()) if paths.RUNS.exists() else []) == before  # no run was opened


def test_the_switch_is_never_silently_ignored(b5, monkeypatch):
    with pytest.raises(DataError, match="one of"):
        b5("no")
    with pytest.raises(DataError, match="--arm B5"):
        b5("No", arm="B0")
    with pytest.raises(DataError, match="--arm B5"):
        b5("No", arm="B2", engine="production_llm")
    with pytest.raises(DataError, match="no cluster"):
        b5("No", cluster="c9")
    with pytest.raises(barrier.TestSplitLocked, match="refused everywhere else"):  # a replay, an eval: not an agent run of B5
        runner.open_run({}, "config.yaml", "replay", "B5", "train", {}, [])
    monkeypatch.delenv(hooks.CONST_FILTER_ENV)
    with pytest.raises(DataError, match="without"):
        b5()  # the cluster alone


def test_the_constant_reaches_the_workers_of_a_run(b5, monkeypatch):
    """`--workers N`: the constant travels in what each worker process is started with (picklable), under
    the name `_execute_questions` takes. The worker's part is answered here, in this process."""
    def in_this_process(execute, kwargs, parts, outcome):
        assert pickle.loads(pickle.dumps({k: v for k, v in kwargs.items() if k != "config"}))["const_filter"] == "Yes"
        for k, part in enumerate(parts):
            execute(dataset=part, outcome=outcome, part=f".w{k}", **kwargs)
        (kwargs["run_dir"] / "calls.jsonl").write_text("".join(
            (kwargs["run_dir"] / f"calls.w{k}.jsonl").read_text() for k in range(len(parts))))
    monkeypatch.setattr(runner, "_in_workers", in_this_process)
    _, manifest, calls, _, seen = b5("Yes", workers=2)
    assert manifest["status"] == "done" and manifest["workers"] == 2 and validate_calls(calls) == []
    assert {c["engine"] for c in calls if c["call_site"] == "filter_column"} == {"const:Yes"}
    assert {c["question_id"] for c in calls} == {"1", "2"} and not [e for e, text in seen if MARKER in text]


def test_a_run_is_resumed_only_as_the_same_control(b5, monkeypatch):
    run_dir, manifest, _, _, _ = b5("No")
    manifest["status"] = "interrupted"
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.delenv(hooks.CONST_FILTER_ENV)
    monkeypatch.delenv(hooks.CONST_FILTER_CLUSTER_ENV)
    with pytest.raises(DataError, match="exploratory_const_filter"):
        runner.run_agent(str(paths.ROOT / "config.yaml"), "B5", "train", resume_from=run_dir.name)
    with pytest.raises(DataError, match="exploratory_const_filter"):
        b5("Yes", ids=None, resume_from=run_dir.name)
