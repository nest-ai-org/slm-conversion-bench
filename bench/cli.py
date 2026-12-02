"""The `bench` command (SPEC-aligned seam: each subcommand has one consumer, see the design §3.2)."""
import argparse
import sys

from bench.agent.hooks import HarnessError
from bench.barrier import TestSplitLocked
from bench.contracts.config import ConfigError
from bench.contracts.facts import FactError
from bench.data import DataError

AGENT_ARMS = ("B0", "B1", "B3", "B4", "B5")
RUN_ARMS = ("B0", "B1", "B2", "B3", "B4", "B5")  # B2: one call per question, no agent (F1)
SPLITS = ("train", "calib", "test")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="bench")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="download, check and pin the inputs; write data/MANIFEST.json and data/splits.json")
    p.add_argument("--config", default="config.yaml")

    p = sub.add_parser("preprocess", help="CHESS preprocessing of databases with the configured embeddings")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--db", action="append", required=True, help="database id (repeatable)")

    p = sub.add_parser("run", help="an agent execution: one arm on one split")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--arm", required=True, choices=RUN_ARMS)
    p.add_argument("--split", required=True, choices=SPLITS)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ids", nargs="+", help="question ids, all inside the split")
    group.add_argument("--limit", type=int, help="the first N questions of the split, by id")
    p.add_argument("--engine", help="B2 only: the engine of the single call (EXPLORATORY local patch: slm:<candidate>[+lora:<name>] off the test split)")
    p.add_argument("--workers", type=int, default=1,
                   help="answer the questions in this many processes: still one run and one manifest (default 1)")
    p.add_argument("--resume-from", metavar="RUN_ID",
                   help="resume an agent run that stopped on an infrastructure failure (status failed or "
                        "interrupted; train or calib only): a new run that copies the questions it completed "
                        "(C1 lines, predictions) and answers the others; arm, split, engine and configuration "
                        "(by hash) must be the source's")
    teacher = p.add_mutually_exclusive_group()
    teacher.add_argument("--batch", action="store_true",
                         help="K1 only (B0 on train, Anthropic teacher): send the calls through the Message Batches "
                              "API, at half price; latencies are then not measurements")
    teacher.add_argument("--via-claude-code", action="store_true",
                         help="K1 only (B0 on train, Anthropic teacher): send the calls through `claude -p` on the "
                              "logged-in Claude subscription (SPEC D25); costs and latencies are then not measurements")

    # ---- F1: replay and the call-site registry
    p = sub.add_parser("replay", help="resend the first attempt of every invocation of a B0 run to another engine")
    p.add_argument("source_run_id")
    p.add_argument("--config", default="config.yaml")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--engine", help="a fixed engine: production_llm, cheap_alt, slm:<candidate>[+lora:<served name>]")
    group.add_argument("--arm", choices=AGENT_ARMS, help="route each call as this arm does")
    p.add_argument("--call-sites", nargs="+", help="only these call sites")
    p.add_argument("--ids", nargs="+", help="only these questions of the source run")
    p.add_argument("--workers", type=int, default=1,
                   help="replay the questions in this many processes: still one run and one manifest (default 1)")
    p.add_argument("--resume-from", metavar="RUN_ID",
                   help="resume a replay that stopped on an infrastructure failure (status failed with harness "
                        "errors, or interrupted): a new replay that copies the invocations it completed (C1 lines) "
                        "and sends the others; source, engine or arm, call sites, ids and configuration (by hash) "
                        "must be the failed replay's")

    p = sub.add_parser("call-sites", help="add the call sites of done train/calib runs to registry/call_sites.json")
    p.add_argument("run_ids", nargs="+")
    # ---- end F1

    p = sub.add_parser("eval", help="the eval execution of a run's predictions (paired by question_id)")
    p.add_argument("run_id")
    p.add_argument("--per-call", action="store_true",
                   help="score the SQL of every generate_candidate and revise invocation in the run's calls.jsonl")

    p = sub.add_parser("prereg", help="write and commit prereg/manifest.json and prereg/HASH (push to publish)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--replace", action="store_true", help="register anew over a different registration (needs --reason)")
    p.add_argument("--reason", help="with --replace: the defect that made a new registration necessary; it becomes "
                                    "a dated line of prereg/DEVIATIONS.md, which the report prints")

    # F3 · training, load test and preflight (bench/train.py, bench/loadtest.py, bench/preflight.py)
    p = sub.add_parser("train", help="S5: one LoRA adapter for a cluster; registers the adapters fact once every cluster has one")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--cluster", required=True)
    p.add_argument("--on", required=True, choices=("local", "modal", "tinker"),
                   help="local: this machine; modal: a Modal GPU (the registered configuration's); tinker: "
                        "Thinking Machines' Tinker, Qwen3-8B only (bench/train_tinker.py)")
    p.add_argument("--tinker-config", default="configs/train-tinker.yaml",
                   help="--on tinker only: what Tinker needs besides config.yaml's train section")
    p.add_argument("--resume", action="store_true",
                   help="--on tinker only: continue an interrupted run from its latest saved state (same plan, "
                        "config, data and step order, or it refuses)")
    p.add_argument("--save-every", type=int, metavar="STEPS",
                   help="--on tinker only: save the run's state on Tinker every STEPS optimizer steps, for --resume "
                        "(0: never; default 100, ~36 min of a full run)")
    p = sub.add_parser("loadtest", help="the loadtest execution: AIPerf replays a run's calls on an engine, one run per concurrency")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--engine", required=True, help="an engine of the router, e.g. slm:qwen3-8b+lora:c3-<sha256[:12]>")
    p.add_argument("--source", required=True, help="the run whose calls.jsonl is replayed: for an SLM engine, its own "
                                                   "arm's execution on calib (B3 for the base, B4 for an adapter)")
    p.add_argument("--as-deployed", action="store_true",
                   help="B4 as deployed: --engine slm:<candidate>, --source B4 on calib, every call to the adapter "
                        "the router chose, all adapters on one server")
    p.add_argument("--on", required=True, choices=("local", "modal", "runpod"),
                   help="where the AIPerf client runs (modal, runpod: beside the server, in the same cloud)")
    p.add_argument("--concurrency", type=int, nargs="+", help="levels (default: loadtest.concurrency)")
    p.add_argument("--tokenizer", help="HF repo of the engine's tokenizer, when the engine is not an SLM candidate")
    p.add_argument("--tokenizer-revision", help="its 40-hex commit")
    p = sub.add_parser("preflight", help="the Day-1 preconditions of SPEC 7.1 and P-4, each with its action")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--parity", metavar="CLUSTER", help="run P-4 on this cluster's adapter against the served candidate")
    p.add_argument("--on", default="modal", choices=("local", "modal", "runpod"), help="where P-4's HF-PEFT reference runs")
    p.add_argument("--base-check", metavar="CLUSTER",
                   help="only the base-identity check (bench/basecheck.py): the pinned base + this cluster's adapter "
                        "scored on the rows of training's last steps, against Tinker's logged losses")
    p.add_argument("--tinker-loss", action="append", metavar="STEP=LOSS",
                   help="with --base-check: a loss Tinker logged for a step (repeatable), e.g. 100=0.1453")
    p.add_argument("--no-restart", action="store_true",
                   help="with --base-check --on runpod: leave the server stopped afterwards (the pod goes down next)")
    p.add_argument("--train-backend", choices=("modal", "tinker"),
                   help="where the adapters are trained, for training_time (default: runpod.train_backend when the "
                        "configuration has a runpod section, else modal)")
    p = sub.add_parser("serve", help="the SLM server on RunPod: setup, download, up, down, status, tunnel "
                                     "(on Modal: modal deploy -m modal_apps.serve_vllm)")
    p.add_argument("action", choices=("setup", "download", "up", "down", "status", "tunnel"))
    p.add_argument("--on", required=True, choices=("runpod",))
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--candidate", help="roles.slm_candidates[].name (download, up, down, tunnel)")
    p.add_argument("--all", action="store_true", help="down: every pod, recorded or listed under runpod.name_prefix")
    p.add_argument("--force", action="store_true", help="download: again, although recorded as done")
    p.add_argument("--hours", type=float, help="up: the pod terminates itself after this long (default "
                                               "runpod.max_pod_hours.serve)")

    f4_commands(sub)
    args = parser.parse_args(argv)
    if getattr(args, "f4", None):
        return args.f4(args)
    try:
        if args.command == "data":
            from bench import data
            from bench.contracts.config import load_config
            print(data.run(load_config(args.config)))
        elif args.command == "preprocess":
            from bench.agent.runner import preprocess
            preprocess(args.config, args.db)
        elif args.command == "run":
            from bench.agent.runner import run_agent
            print(run_agent(args.config, args.arm, args.split, ids=args.ids, limit=args.limit, engine=args.engine,
                            workers=args.workers, batch=args.batch,
                            via_claude_code=args.via_claude_code, resume_from=args.resume_from))
        elif args.command == "replay":
            from bench.agent.replay import replay
            print(replay(args.config, args.source_run_id, engine=args.engine, arm=args.arm, call_sites=args.call_sites,
                         ids=args.ids, workers=args.workers, resume_from=args.resume_from))
        elif args.command == "call-sites":
            from bench.agent.registry import update_call_sites
            print(update_call_sites(args.run_ids))
        elif args.command == "eval":
            from bench.evaluate import evaluate, evaluate_per_call
            print((evaluate_per_call if args.per_call else evaluate)(args.run_id))
        elif args.command == "prereg":
            from pathlib import Path
            from bench.prereg import register
            registered = register(str(Path(args.config).resolve()), replace=args.replace, reason=args.reason)
            if registered["unset"]:
                print(f"bench prereg: registered with null values: {', '.join(registered['unset'])}", file=sys.stderr)
            print(f"{registered['hash']} ({'committed' if registered['new'] else 'already registered'} at "
                  f"{registered['commit'][:12]}; `git push` publishes it)")
        elif args.command == "train" and args.on == "tinker":  # optional: the only import of the Tinker SDK
            from bench import train_tinker
            return train_tinker.cli(args)
        elif args.command == "serve":  # RunPod only: the only import of runpod_apps from the CLI
            from bench import paths
            sys.path.insert(0, str(paths.ROOT))
            from runpod_apps import serve
            return serve.cli(args)
        elif args.command == "train" and (args.resume or args.save_every is not None):
            print("bench train: --resume and --save-every are for --on tinker only", file=sys.stderr)
            return 2
        elif args.command in ("train", "loadtest", "preflight"):  # F3: each reports its own errors
            from bench import loadtest, preflight, train
            if args.command == "preflight" and args.base_check:
                from bench import basecheck
                return basecheck.cli(args)
            return {"train": train.cli, "loadtest": loadtest.cli, "preflight": preflight.cli}[args.command](args)
    except (TestSplitLocked, ConfigError, DataError, FactError, HarnessError) as e:
        print(f"bench {args.command}: {e}", file=sys.stderr)
        return 2
    return 0


# ---------------------------------------------------------------- F4: S2, S3, the judgments, the report

def _pairs(values):
    """`RUN=EVAL` arguments as {run: eval}."""
    from bench.judge.base import JudgmentError
    pairs = {}
    for value in values or []:
        run_id, sep, eval_run_id = value.partition("=")
        if not sep or not run_id or not eval_run_id:
            raise JudgmentError(f"expected RUN=EVAL, got {value!r}")
        pairs[run_id] = eval_run_id
    return pairs


def _f4(args) -> int:
    from bench.contracts.config import load_config
    from bench.judge.base import JudgmentError
    try:
        config = load_config(args.config)
        if args.command == "curate":
            from bench.curate import run_curate
            print(run_curate(args.source, args.config))
        elif args.command == "datasets":
            from bench.curate import write_datasets
            print(write_datasets(args.curated, args.j5, args.config))
        elif args.command == "embed":
            from bench.embed import run_embed
            print(run_embed(args.source, args.config))
        elif args.command == "report":
            from bench import report
            print(report.run(args.plan, config))
        elif args.judgment == "j2":
            from bench.judge import j2
            print(j2.run(args.run, args.replay, args.replay_eval, args.teacher_eval))
        elif args.judgment == "j3":
            from bench.judge import j3
            print(j3.run(args.run, args.eval, args.j8, config))
        elif args.judgment == "j5":
            from bench.judge import j5
            print(*j5.run(args.curated, args.embed, args.calib_embed, config), sep="\n")
        elif args.judgment == "j6":
            from bench.judge import j6
            print(*j6.run(_pairs(args.zeroshot), args.teacher_eval, config), sep="\n")
        elif args.judgment == "j7":
            from bench.judge import j7
            replays = {engine: next(iter(_pairs([value]).items())) for engine, value in
                       (("cheap_alt", args.cheap_alt), ("slm", args.slm))}
            print(*j7.run(args.centroids, args.adapters, replays, args.teacher_eval, args.j8, args.j6, config,
                          teacher_self_replay=args.teacher_self_replay), sep="\n")
        elif args.judgment == "b1k":
            from bench.judge import b1k
            k0, k3 = (next(iter(_pairs([value]).items())) for value in (args.k0, args.k3))
            print(b1k.run(k0, k3, config))
        elif args.judgment == "j8":
            from bench.judge import j8
            print(j8.run(args.loadtest, config, args.sweep, slo_from=args.slo_from))
    except (JudgmentError, FactError, ConfigError, DataError, TestSplitLocked) as e:
        print(f"bench {args.command}: {e}", file=sys.stderr)
        return 2
    return 0


def _verify(args) -> int:
    from bench import verify
    return verify.cli(args)


def f4_commands(sub) -> None:
    p = sub.add_parser("curate", help="S2: curate the teacher's train logs (masking, success filter, dedup)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", action="append", required=True, help="a B0 train execution (repeatable)")
    p.set_defaults(f4=_f4)

    p = sub.add_parser("datasets", help="S2/S3: train/datasets/<cluster>.jsonl from a curate execution and J5")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--curated", required=True, help="the curate execution")
    p.add_argument("--j5", required=True, help="the J5 result that clustered it")
    p.set_defaults(f4=_f4)

    p = sub.add_parser("embed", help="the embed execution: prompt and prompt+action vectors (S3)")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", required=True, help="a curate, agent or replay execution")
    p.set_defaults(f4=_f4)

    p = sub.add_parser("report", help="R: the SPEC section 8 report from the judgments")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--plan", required=True, help="a YAML plan naming the executions and judgments (bench/report.py)")
    p.set_defaults(f4=_f4)

    p = sub.add_parser("verify", help="recompute every stored judgment the report or an arm's fact reads; "
                                      "list the ones that do not come out the same, and fail on any")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--plan", required=True, help="the report's plan (bench/report.py)")
    p.set_defaults(f4=_verify)

    judge = sub.add_parser("judge", help="the judgments J2, J3, J5-J8 (pure functions over executions)")
    judgments = judge.add_subparsers(dest="judgment", required=True)
    p = judgments.add_parser("j2", help="per call site: a replay against its teacher, or one run's format validity")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--replay", help="a replay execution")
    group.add_argument("--run", help="an agent or replay execution: format validity only")
    p.add_argument("--replay-eval", help="the per-call eval of the replay")
    p.add_argument("--teacher-eval", help="the per-call eval of the replay's source")
    p = judgments.add_parser("j3", help="cost of an execution")
    p.add_argument("--run", required=True)
    p.add_argument("--eval", help="its eval execution, for the cost per correct query")
    p.add_argument("--j8", help="the J8 result, when the execution has SLM calls")
    p = judgments.add_parser("j5", help="S3: clusters and the centroids fact")
    p.add_argument("--curated", required=True)
    p.add_argument("--embed", required=True, help="the embed execution of the curated examples")
    p.add_argument("--calib-embed", help="the embed execution of the teacher on calib")
    p = judgments.add_parser("j6", help="S4: the choice fact")
    p.add_argument("--zeroshot", action="append", required=True, metavar="REPLAY=EVAL")
    p.add_argument("--teacher-eval", required=True)
    p = judgments.add_parser("j7", help="S6: the allocation fact")
    p.add_argument("--centroids", required=True)
    p.add_argument("--adapters", required=True)
    p.add_argument("--cheap-alt", required=True, metavar="REPLAY=EVAL")
    p.add_argument("--slm", required=True, metavar="REPLAY=EVAL", help="the calib replay routed as B4")
    p.add_argument("--teacher-eval", required=True)
    p.add_argument("--j8", required=True)
    p.add_argument("--j6", required=True, help="the J6 result that chose the adapters' base")
    p.add_argument("--teacher-self-replay", required=True, metavar="RUN",
                   help="the teacher's calib run replayed on production_llm on the pilot questions: A_tt, the agreement bar's cap")
    p = judgments.add_parser("j8", help="load: SLM cost per request at each utilization")
    p.add_argument("--loadtest", action="append", required=True)
    p.add_argument("--sweep", action="append", help="the sweep to use when an engine has several (repeatable)")
    p.add_argument("--slo-from", required=True, help="the pilot's B0 execution on calib: the SLO is the stricter of "
                                                     "cost.p95_slo_cap_ms and its p95 latency per call")
    p = judgments.add_parser("b1k", help="B1's few-shot k, chosen on the pilot: 3 only if it beats 0 end to end")
    p.add_argument("--k0", required=True, metavar="RUN=EVAL", help="B1's agent execution on the pilot with k = 0, and its end-to-end eval")
    p.add_argument("--k3", required=True, metavar="RUN=EVAL", help="the same with k = 3, and its end-to-end eval")
    for p in judgments.choices.values():
        p.add_argument("--config", default="config.yaml")
    judge.set_defaults(f4=_f4)


if __name__ == "__main__":
    sys.exit(main())
