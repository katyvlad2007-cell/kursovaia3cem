#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

TARGET_KINDS = ["dwh", "s3_parquet", "clickhouse"]

EXTRACT_SEC = (0.2, 1.0)
TRANSFORM_SEC = (0.1, 0.5)
LOAD_SEC = [1, 2, 3]

SHAPE_RULES = {
    "linear3": (1, 1, 1),
    "two_sources": (2, 1, 1),
    "two_transforms": (1, 2, 1),
    "two_targets": (1, 1, 2),
    "three_sources": (3, 1, 1),
}


NAMESPACE = "default"
UNPAUSED_ON_CREATE = True


def asset_uri(table: str) -> str:
    return f"etl://{NAMESPACE}/table/{table}"


def source_uri(kind: str, entity: str) -> str:
    return f"etl://{NAMESPACE}/source/{kind}/{entity}"


def build_spec(rng: random.Random, node: dict, producers: dict[str, str]) -> dict:
    n_in, n_ops, n_out = SHAPE_RULES[node["shape"]]
    assert (len(node["inputs"]), len(node["ops"]), len(node["outputs"])) == (n_in, n_ops, n_out), node["name"]

    tasks: list[dict] = []
    edges: list[tuple[str, str]] = []

    def add(task_id: str, kind: str, **params) -> str:
        tasks.append({"task_id": task_id, "kind": kind, **params})
        return task_id

    extracts = []
    for inp in node["inputs"]:
        latency = round(rng.uniform(*EXTRACT_SEC), 1)
        if inp.startswith("source:"):
            _, kind, entity = inp.split(":")
            extracts.append(add(f"extract_{entity}", "extract", source=kind, entity=entity,
                                rows=rng.randint(50, 400), latency=latency,
                                asset=source_uri(kind, entity)))
        else:
            if inp not in producers:
                raise ValueError(f"{node['name']}: таблицу {inp} не пишет ни один DAG")
            extracts.append(add(f"extract_{inp}", "extract", source="table", entity=inp,
                                rows=rng.randint(50, 400), latency=latency, asset=asset_uri(inp)))

    prev = None
    for op in node["ops"]:
        t = add(op if op not in {x["task_id"] for x in tasks} else f"{op}_2", "transform",
                op=op, duration=round(rng.uniform(*TRANSFORM_SEC), 1))
        edges += [(e, t) for e in extracts] if prev is None else [(prev, t)]
        prev = t

    for table, target in zip(node["outputs"], rng.sample(TARGET_KINDS, n_out)):
        ld = add(f"load_{table}", "load", target=target, table=table,
                 delay=rng.choice(LOAD_SEC), asset=asset_uri(table))
        edges.append((prev, ld))

    srcs = ", ".join(t["entity"] for t in tasks if t["kind"] == "extract")
    dst = ", ".join(f"{t['target']}.{t['table']}" for t in tasks if t["kind"] == "load")
    return {
        "dag_id": f"etl_{NAMESPACE}_{node['name']}",
        "name": node["name"],
        "role": node["role"],
        "shape": node["shape"],
        "description": f"Тестовый ETL ({node['name']}): {srcs} -> {dst}",
        "tasks": tasks,
        "edges": edges,
    }


def task_duration(t: dict) -> float:
    return t.get("latency") or t.get("duration") or t.get("delay") or 0.0


def dag_critical_path(spec: dict) -> float:
    dur = {t["task_id"]: float(task_duration(t)) for t in spec["tasks"]}
    preds: dict[str, list[str]] = {k: [] for k in dur}
    for a, b in spec["edges"]:
        preds[b].append(a)
    memo: dict[str, float] = {}

    def finish(n: str) -> float:
        if n not in memo:
            memo[n] = dur[n] + max((finish(p) for p in preds[n]), default=0.0)
        return memo[n]

    return round(max(finish(n) for n in dur), 2)


def _depth(spec: dict) -> int:
    parents: dict[str, list[str]] = {t["task_id"]: [] for t in spec["tasks"]}
    for a, b in spec["edges"]:
        parents[b].append(a)
    memo: dict[str, int] = {}

    def d(n: str) -> int:
        if n not in memo:
            memo[n] = 1 + max((d(p) for p in parents[n]), default=0)
        return memo[n]

    return max(d(n) for n in parents)


def _max_width(spec: dict) -> int:
    parents: dict[str, list[str]] = {t["task_id"]: [] for t in spec["tasks"]}
    for a, b in spec["edges"]:
        parents[b].append(a)
    level: dict[str, int] = {}

    def lv(n: str) -> int:
        if n not in level:
            level[n] = 1 + max((lv(p) for p in parents[n]), default=0)
        return level[n]

    counts: dict[int, int] = {}
    for n in parents:
        counts[lv(n)] = counts.get(lv(n), 0) + 1
    return max(counts.values())


def build_meta(specs: list[dict]) -> dict:
    by_id = {s["dag_id"]: s for s in specs}
    producer = {t["table"]: s["dag_id"] for s in specs for t in s["tasks"] if t["kind"] == "load"}
    edges = []
    for s in specs:
        for t in s["tasks"]:
            if t["kind"] == "extract" and t["source"] == "table":
                edges.append((producer[t["entity"]], s["dag_id"], t["entity"]))
    up = {d: sorted({a for a, b, _ in edges if b == d}) for d in by_id}
    down = {d: sorted({b for a, b, _ in edges if a == d}) for d in by_id}

    wave: dict[str, int] = {}

    def w(d: str) -> int:
        if d not in wave:
            wave[d] = 1 + max((w(u) for u in up[d]), default=0)
        return wave[d]

    for d in by_id:
        w(d)

    dur = {d: dag_critical_path(by_id[d]) for d in by_id}
    finish: dict[str, float] = {}
    best_prev: dict[str, str | None] = {}
    for d in sorted(by_id, key=lambda x: wave[x]):
        prev = max(up[d], key=lambda u: finish[u], default=None)
        best_prev[d] = prev
        finish[d] = round(dur[d] + (finish[prev] if prev else 0.0), 2)
    last = max(finish, key=finish.get)
    path = [last]
    while best_prev[path[-1]]:
        path.append(best_prev[path[-1]])
    path.reverse()

    n_waves = max(wave.values())
    waves = [sorted(d for d in by_id if wave[d] == i) for i in range(1, n_waves + 1)]
    return {"edges": edges, "upstream": up, "downstream": down, "wave": wave, "waves": waves,
            "dag_duration": dur, "earliest_finish": finish,
            "critical_path": path, "critical_path_sec": finish[last],
            "wave_sum_sec": round(sum(max(dur[d] for d in wv) for wv in waves), 2)}


DAG_HEADER = '''from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG

try:
    from airflow.providers.standard.operators.python import PythonOperator
    from airflow.sdk import Asset
except ImportError:
    from airflow.operators.python import PythonOperator
    from airflow.datasets import Dataset as Asset

OUTPUT_DIR = Path(os.environ.get("ETL_TEST_OUTPUT_DIR", "/tmp/etl_test_output"))
TABLES_DIR = OUTPUT_DIR / "{namespace}" / "tables"


def extract(entity: str, source: str, rows: int, latency: float, **context):
    time.sleep(latency)
    if source == "table":
        path = TABLES_DIR / f"{{entity}}.json"
        if path.exists():
            data = json.loads(path.read_text())
            print(f"[extract] table {{entity}}: {{len(data)}} rows from {{path}}")
            return data
        print(f"[extract] WARNING: таблицы {{entity}} ещё нет (upstream DAG не запускался) — синтетика")
    rnd = random.Random(f"{{entity}}-{{context['run_id']}}")
    data = [
        {{
            "id": i,
            "entity": entity,
            "region": rnd.choice(["EU", "US", "APAC"]),
            "amount": round(rnd.uniform(1, 1000), 2),
            "is_active": rnd.random() > 0.1,
        }}
        for i in range(rows)
    ]
    print(f"[extract] {{source}}://{{entity}}: {{len(data)}} rows")
    return data


def transform(op: str, duration: float, **context):
    ti = context["ti"]
    upstream = sorted(ti.task.upstream_task_ids)
    inputs = [ti.xcom_pull(task_ids=t) or [] for t in upstream]
    rows = [dict(r) for part in inputs for r in part]
    time.sleep(duration)

    if op in ("deduplicate",):
        seen, out = set(), []
        for r in rows:
            key = (r.get("entity"), r.get("id"))
            if key not in seen:
                seen.add(key)
                out.append(r)
        rows = out
    elif op == "filter_active":
        rows = [r for r in rows if r.get("is_active", True)]
    elif op in ("clean", "validate_schema", "cast_types", "normalize"):
        rows = [r for r in rows if r.get("amount") is not None]
        for r in rows:
            r["amount"] = float(r["amount"])
    elif op == "enrich":
        for r in rows:
            r["loaded_at"] = context["ts"]
    elif op in ("aggregate_daily", "aggregate_by_region", "calc_metrics", "build_snapshot"):
        agg: dict = {{}}
        for r in rows:
            k = r.get("region", "ALL")
            a = agg.setdefault(k, {{"region": k, "amount": 0.0, "cnt": 0}})
            a["amount"] += r.get("amount", 0)
            a["cnt"] += r.get("cnt", 1)
        rows = [{{**v, "metric": op}} for v in agg.values()]
    print(f"[transform:{{op}}] inputs={{upstream}} -> {{len(rows)}} rows")
    return rows


def load(target: str, table: str, delay: int, **context):
    ti = context["ti"]
    (upstream,) = ti.task.upstream_task_ids
    rows = ti.xcom_pull(task_ids=upstream) or []
    print(f"[load] waiting {{delay}}s before writing to {{target}}.{{table}}")
    time.sleep(delay)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLES_DIR / f"{{table}}.json"
    tmp = path.with_suffix(f".{{os.getpid()}}.tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False))
    tmp.replace(path)  # атомарно: читатель не увидит недописанный файл
    print(f"[load] wrote {{len(rows)}} rows -> {{target}}.{{table}} ({{path}})")
    return {{"path": str(path), "rows": len(rows)}}


default_args = {{
    "owner": "etl-test",
    "retries": 1,
    "retry_delay": timedelta(seconds=30),
}}

with DAG(
    dag_id="{dag_id}",
    description="{short_description}",
    start_date=datetime(2026, 1, 1),
    schedule={schedule},
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation={unpaused},
    default_args=default_args,
    tags=["generated", "etl-test", "meta-graph", "{namespace}", "{strategy}", "wave_{wave}", "{role}"],
) as dag:
'''


def dag_schedule(spec: dict, meta: dict, strategy: str, starter: str) -> tuple[str, str]:
    d = spec["dag_id"]
    if strategy == "wave":
        return "None", f"волновая — запускается из {starter} в волне {meta['wave'][d]}"
    reads = [t["asset"] for t in spec["tasks"] if t["kind"] == "extract" and t["source"] == "table"]
    if not reads:
        return "None", f"событийная — волна 1, запускается из {starter} (TriggerDagRunOperator)"
    code = "[" + ", ".join(f"Asset({u!r})" for u in reads) + "]"
    return code, ("событийная — стартует сам, когда обновлены ВСЕ входные таблицы: "
                  + ", ".join(t["entity"] for t in spec["tasks"] if t["kind"] == "extract"))


def render_dag(spec: dict, seed: int, meta: dict, strategy: str, starter: str) -> str:
    d = spec["dag_id"]
    schedule, strategy_text = dag_schedule(spec, meta, strategy, starter)
    code = DAG_HEADER.format(
        schedule=schedule,
        strategy_text=strategy_text,
        strategy=strategy,
        namespace=NAMESPACE,
        unpaused=not UNPAUSED_ON_CREATE,
        description=spec["description"],
        short_description=spec["description"].replace('"', "'"),
        seed=seed,
        depth=spec["depth"],
        width=spec["width"],
        dag_id=d,
        wave=meta["wave"][d],
        role=spec["role"],
        shape=spec["shape"],
        upstream=", ".join(meta["upstream"][d]) or "— (читает внешние источники)",
        downstream=", ".join(meta["downstream"][d]) or "— (конец мета-графа)",
    )
    lines = []
    for t in spec["tasks"]:
        var = t["task_id"]
        if t["kind"] == "extract":
            kw = dict(entity=t["entity"], source=t["source"], rows=t["rows"], latency=t["latency"])
            fn, assets = "extract", f"        inlets=[Asset({t['asset']!r})],\n"
        elif t["kind"] == "transform":
            kw, fn, assets = dict(op=t["op"], duration=t["duration"]), "transform", ""
        else:
            kw, fn = dict(target=t["target"], table=t["table"], delay=t["delay"]), "load"
            assets = f"        outlets=[Asset({t['asset']!r})],\n"
        lines.append(
            f"    {var} = PythonOperator(\n"
            f"        task_id={var!r},\n"
            f"        python_callable={fn},\n"
            f"        op_kwargs={kw!r},\n"
            f"{assets}"
            f"    )\n"
        )
    code += "\n".join(lines)
    code += "\n"
    for a, b in spec["edges"]:
        code += f"    {a} >> {b}\n"
    return code


WAVE_CONTROLLER = '''from __future__ import annotations

from datetime import datetime

from airflow import DAG

try:
    from airflow.providers.standard.operators.empty import EmptyOperator
    from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
except ImportError:
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator

WAVES = {waves!r}

POKE_INTERVAL = 2
DEFERRABLE = False

with DAG(
    dag_id="{controller_id}",
    description="Волновая стратегия: запуск мета-графа ETL-DAG'ов волна за волной",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation={paused},
    tags=["generated", "etl-test", "meta-graph", "{namespace}", "wave", "controller"],
) as dag:
    start = EmptyOperator(task_id="start")
    previous_gate = start
    for number, wave in enumerate(WAVES, start=1):
        gate = EmptyOperator(task_id=f"wave_{{number}}_done")
        for dag_id in wave:
            trigger = TriggerDagRunOperator(
                task_id=f"wave_{{number}}__{{dag_id}}",
                trigger_dag_id=dag_id,
                conf={{"strategy": "wave", "wave": number, "controller_run_id": "{{{{ run_id }}}}"}},
                wait_for_completion=True,
                poke_interval=POKE_INTERVAL,
                deferrable=DEFERRABLE,
                allowed_states=["success"],
                failed_states=["failed"],
                retries=0,
            )
            previous_gate >> trigger >> gate
        previous_gate = gate
'''


EVENT_START = '''from __future__ import annotations

from datetime import datetime

from airflow import DAG

try:
    from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
except ImportError:
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator

FIRST_WAVE = {first_wave!r}

with DAG(
    dag_id="{start_id}",
    description="Событийная стратегия: запуск волны 1, дальше DAG'и стартуют по Asset'ам",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation={paused},
    tags=["generated", "etl-test", "meta-graph", "{namespace}", "event", "controller"],
) as dag:
    for dag_id in FIRST_WAVE:
        TriggerDagRunOperator(
            task_id=f"start__{{dag_id}}",
            trigger_dag_id=dag_id,
            conf={{"strategy": "event", "start_run_id": "{{{{ run_id }}}}"}},
            wait_for_completion=False,
            retries=0,
        )
'''


ROLE_STYLE = {
    "ingest": ("#e1f5fe", "#01579b"),
    "transform": ("#fff9c4", "#fbc02d"),
    "load": ("#e8f5e9", "#2e7d32"),
    "notify": ("#f3e5f5", "#7b1fa2"),
}


def render_dot(specs: list[dict], meta: dict) -> str:
    lines = ['digraph meta_graph {', '  rankdir=TB; nodesep=0.4; ranksep=0.55;',
             '  node [shape=box, style="filled", fontname="Helvetica", fontsize=12, penwidth=2];',
             '  edge [color="#9e9aa8", fontname="Helvetica", fontsize=9, fontcolor="#6b6875"];']
    for i, wv in enumerate(meta["waves"], start=1):
        lines.append(f'  subgraph wave_{i} {{ rank=same;')
        for d in wv:
            s = next(x for x in specs if x["dag_id"] == d)
            fill, border = ROLE_STYLE[s["role"]]
            label = f"{d}\\n{s['shape']} · {meta['dag_duration'][d]} с"
            lines.append(f'    "{d}" [label="{label}", fillcolor="{fill}", color="{border}"];')
        lines.append("  }")
    for a, b, table in meta["edges"]:
        lines.append(f'  "{a}" -> "{b}" [label=" {table}"];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def render_mermaid(specs: list[dict], meta: dict) -> str:
    lines = ["flowchart TD"]
    for s in specs:
        lines.append(f'    {s["dag_id"]}["{s["dag_id"]}"]:::{s["role"]}')
    for a, b, table in meta["edges"]:
        lines.append(f"    {a} -- {table} --> {b}")
    for role, (fill, border) in ROLE_STYLE.items():
        lines.append(f"    classDef {role} fill:{fill},stroke:{border},stroke-width:2px")
    return "\n".join(lines) + "\n"


DAG_COUNT = 12
MAX_WIDTH = 3
MIN_THREE_WAY = 1
MAX_READERS = 2

SOURCES = {
    "crm":          ("postgres", "validate",  [["customers"]]),
    "transactions": ("kafka",    "clean",     [["payments"], ["payments", "refunds"]]),
    "logs":         ("s3_csv",   "parse",     [["sessions"], ["sessions", "events"]]),
    "orders":       ("mysql",    "clean",     [["orders"], ["orders", "order_items"]]),
    "inventory":    ("sftp",     "normalize", [["stock"]]),
    "web_events":   ("kafka",    "parse",     [["pageviews"], ["pageviews", "clicks"]]),
    "tickets":      ("rest_api", "validate",  [["tickets"], ["tickets", "replies"]]),
    "campaigns":    ("s3_csv",   "normalize", [["campaigns"]]),
    "shipments":    ("postgres", "clean",     [["shipments"]]),
    "invoices":     ("sftp",     "validate",  [["invoices"]]),
    "products":     ("mysql",    "normalize", [["products"]]),
}
STAGING_OPS = {"validate": "validate_schema", "clean": "clean", "parse": "parse_logs", "normalize": "normalize"}

SCENARIOS = {
    "ecommerce": ["crm", "orders", "transactions", "shipments", "inventory", "products"],
    "web_analytics": ["crm", "logs", "web_events", "campaigns"],
    "support": ["crm", "tickets", "logs", "web_events"],
    "finance": ["crm", "transactions", "invoices", "orders"],
}

KNOWN_JOINS = {
    frozenset({"customers", "orders"}): "customer_orders",
    frozenset({"customers", "payments"}): "customer_payments",
    frozenset({"customers", "orders", "payments"}): "customer_360",
    frozenset({"orders", "payments"}): "sales",
    frozenset({"orders", "refunds"}): "returns",
    frozenset({"orders", "shipments"}): "fulfillment",
    frozenset({"orders", "shipments", "stock"}): "fulfillment",
    frozenset({"orders", "stock"}): "stock_demand",
    frozenset({"shipments", "stock"}): "warehouse_flow",
    frozenset({"order_items", "products"}): "product_sales",
    frozenset({"order_items", "products", "stock"}): "product_performance",
    frozenset({"products", "stock"}): "assortment",
    frozenset({"customers", "order_items", "products"}): "customer_preferences",
    frozenset({"customers", "sessions"}): "user_journey",
    frozenset({"customers", "pageviews"}): "user_journey",
    frozenset({"customers", "sessions", "pageviews"}): "user_journey",
    frozenset({"customers", "events"}): "user_activity",
    frozenset({"sessions", "pageviews"}): "web_activity",
    frozenset({"sessions", "clicks"}): "web_activity",
    frozenset({"events", "clicks"}): "web_activity",
    frozenset({"campaigns", "clicks"}): "campaign_performance",
    frozenset({"campaigns", "sessions"}): "campaign_traffic",
    frozenset({"campaigns", "customers"}): "campaign_audience",
    frozenset({"campaigns", "clicks", "customers"}): "marketing_funnel",
    frozenset({"campaigns", "pageviews", "customers"}): "marketing_funnel",
    frozenset({"campaigns", "sessions", "pageviews"}): "campaign_traffic",
    frozenset({"customers", "tickets"}): "support_quality",
    frozenset({"customers", "replies"}): "support_quality",
    frozenset({"tickets", "sessions"}): "support_sessions",
    frozenset({"tickets", "events"}): "incident_impact",
    frozenset({"tickets", "pageviews"}): "self_service",
    frozenset({"customers", "tickets", "sessions"}): "customer_support_journey",
    frozenset({"customers", "tickets", "events"}): "incident_impact",
    frozenset({"customers", "replies", "pageviews"}): "support_experience",
    frozenset({"payments", "invoices"}): "finance_reconciliation",
    frozenset({"refunds", "invoices"}): "refund_reconciliation",
    frozenset({"customers", "invoices"}): "billing",
    frozenset({"customers", "payments", "invoices"}): "customer_billing",
    frozenset({"orders", "invoices"}): "order_billing",
    frozenset({"orders", "payments", "invoices"}): "finance_reconciliation",
}
CHECKS = [("detect_anomalies", "calc_metrics", "alerts"), ("check_quality", "validate_schema", "dq")]


def _try_graph(rng: random.Random, n: int):
    nodes: list[dict] = []
    readers: dict[str, int] = {}
    producer_of: dict[str, dict] = {}
    names: set[str] = set()

    def node(layer, role, name, inputs, outputs, ops):
        base, i = name, 2
        while name in names:
            name, i = f"{base}_{i}", i + 1
        names.add(name)
        x = dict(name=name, layer=layer, role=role, inputs=inputs, outputs=outputs, ops=ops)
        nodes.append(x)
        for t in inputs:
            if not t.startswith("source:"):
                readers[t] = readers.get(t, 0) + 1
        for t in outputs:
            producer_of[t] = x
        return x

    scenario = rng.choice(list(SCENARIOS))
    n_src = rng.randint(2, MAX_WIDTH)
    staged: list[str] = []
    for src in rng.sample(SCENARIOS[scenario], n_src):
        kind, verb, variants = SOURCES[src]
        node("ingest", "ingest", f"ingest_{src}", [f"source:{kind}:{src}"], [f"raw_{src}"],
             [rng.choice(["normalize", "cast_types"])])
        parts = rng.choice(variants)
        outs = [f"stg_{x}" for x in parts]
        ops = [STAGING_OPS[verb]] + ([rng.choice(["deduplicate", "filter_active"])]
                                      if len(outs) == 1 and rng.random() < 0.5 else [])
        node("staging", "transform", f"{verb}_{src}", [f"raw_{src}"], outs, ops)
        staged += outs

    def src_of(table):
        return producer_of[table]["inputs"][0]

    n_checks = rng.choice([0, 1, 1, 2])
    n_joins = rng.choice([1, 2, 2])
    if n_joins + n_checks > MAX_WIDTH:
        return None
    joins_out = []
    for _ in range(n_joins):
        options = []
        for parts, ent in KNOWN_JOINS.items():
            tables = [f"stg_{x}" for x in parts]
            if not all(t in staged and readers.get(t, 0) < MAX_READERS for t in tables):
                continue
            if len({src_of(t) for t in tables}) != len(tables):
                continue
            if f"int_{ent}" in producer_of:
                continue
            new = sum(readers.get(t, 0) == 0 for t in tables)
            options.append((new, rng.random(), sorted(tables), ent))
        if not options:
            return None
        options.sort(reverse=True)
        top = [o for o in options if o[0] == options[0][0]]
        _, _, pick, ent = rng.choice(top)
        rng.shuffle(pick)
        x = node("integrate", "transform", f"{'merge' if len(pick) == 3 else 'join'}_{ent}",
                 pick, [f"int_{ent}"], ["join"])
        joins_out.append(x["outputs"][0])
    checks_out = []
    for _ in range(n_checks):
        unused = [t for t in staged if readers.get(t, 0) == 0]
        pool = unused or [t for t in staged if readers.get(t, 0) < MAX_READERS]
        if not pool:
            return None
        options = [(t, c) for t in pool for c in CHECKS if f"{c[2]}_{t[4:]}" not in producer_of]
        if not options:
            return None
        t, (verb, op, prefix) = rng.choice(options)
        x = node("check", "transform", f"{verb}_{t[4:]}", [t], [f"{prefix}_{t[4:]}"], [op])
        checks_out.append(x["outputs"][0])
    if any(readers.get(t, 0) == 0 for t in staged):
        return None

    marts = []
    for t in joins_out:
        if rng.random() < 0.6:
            ent = t[4:]
            x = node("mart", "transform", f"aggregate_{ent}_daily", [t], [f"mart_{ent}_daily"],
                     [rng.choice(["aggregate_daily", "aggregate_by_region"])])
            marts.append(x["outputs"][0])
        else:
            marts.append(t)
    if len(marts) >= 2 and rng.random() < 0.5:
        k = min(len(marts), 3)
        x = node("kpi", "transform", "build_kpi_mart", marts[:k], ["mart_kpi"], ["join"])
        marts = [x["outputs"][0]] + marts[k:]

    loads_out = []
    if len(marts) >= 2 and rng.random() < 0.4:
        groups = [[m] for m in marts]
    else:
        groups = [marts]
    for g in groups:
        ent = "kpi" if g == ["mart_kpi"] else ("_".join(m.split("_", 1)[1].removesuffix("_daily") for m in g)
                                               if len(groups) > 1 else "marts")
        x = node("load", "load", "load_to_warehouse" if len(groups) == 1 else f"load_{ent}_to_warehouse",
                 g, [f"dwh_{ent}"], ["join"] if len(g) > 1 else ["build_snapshot"])
        loads_out.append(x["outputs"][0])

    ins = loads_out + checks_out
    if len(ins) > 3:
        return None
    node("notify", "notify", "send_notification", ins, ["notifications_log"],
         ["join"] if len(ins) > 1 else ["build_snapshot"])

    if len(nodes) != n:
        return None
    all_out = [t for x in nodes for t in x["outputs"]]
    if len(all_out) != len(set(all_out)):
        return None
    for x in nodes:
        if len(x["inputs"]) > 3:
            return None
    if sum(len(x["inputs"]) == 3 for x in nodes) < MIN_THREE_WAY:
        return None
    wave: dict[str, int] = {}
    for x in nodes:
        ups = [producer_of[t]["name"] for t in x["inputs"] if t in producer_of]
        wave[x["name"]] = 1 + max((wave[u] for u in ups), default=0)
    counts: dict[int, int] = {}
    for w in wave.values():
        counts[w] = counts.get(w, 0) + 1
    if max(counts.values()) > MAX_WIDTH:
        return None
    nodes[0]["scenario"] = scenario
    return nodes


def random_meta_graph(rng: random.Random, n: int = DAG_COUNT) -> list[dict]:
    for _ in range(50_000):
        nodes = _try_graph(rng, n)
        if nodes:
            break
    else:
        raise RuntimeError(f"Не удалось построить ETL-мета-граф из {n} DAG'ов по правилам "
                           f"(реально 9–14 DAG'ов) — измените --dags или ограничения")
    for x in nodes:
        n_in, n_out = len(x["inputs"]), len(x["outputs"])
        if n_in == 3:
            x["shape"] = "three_sources"
        elif n_in == 2:
            x["shape"] = "two_sources"
        elif n_out == 2:
            x["shape"] = "two_targets"
        else:
            x["shape"] = "two_transforms" if len(x["ops"]) == 2 else "linear3"
        if x["shape"] in ("linear3", "two_targets") and len(x["ops"]) > 1:
            x["ops"] = x["ops"][:1]
    return nodes


def generate_variant(out: Path, seed: int, n_dags: int, strategy: str) -> dict:
    global NAMESPACE
    NAMESPACE = f"s{seed}_{strategy}"
    rng = random.Random(seed)

    graph = random_meta_graph(rng, n_dags)
    scenario = graph[0].pop("scenario", None)
    producers = {t: n["name"] for n in graph for t in n["outputs"]}
    specs = [build_spec(rng, node, producers) for node in graph]
    for spec, node in zip(specs, graph):
        spec["layer"] = node["layer"]
        spec["depth"], spec["width"] = _depth(spec), _max_width(spec)
    meta = build_meta(specs)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    starter = f"etl_{NAMESPACE}_controller" if strategy == "wave" else f"etl_{NAMESPACE}_start"
    for spec in specs:
        (out / f"{spec['dag_id']}.py").write_text(render_dag(spec, seed, meta, strategy, starter), encoding="utf-8")

    paused = not UNPAUSED_ON_CREATE
    if strategy == "wave":
        code = WAVE_CONTROLLER.format(waves=meta["waves"], n_dags=len(specs), n_waves=len(meta["waves"]),
                                      seed=seed, controller_id=starter, namespace=NAMESPACE, paused=paused)
    else:
        last = max(meta["earliest_finish"], key=meta["earliest_finish"].get)
        code = EVENT_START.format(first_wave=meta["waves"][0], n_dags=len(specs), n_waves=len(meta["waves"]),
                                  seed=seed, start_id=starter, namespace=NAMESPACE, paused=paused, last_dag=last)
    (out / f"{starter}.py").write_text(code, encoding="utf-8")

    nodes = []
    for sp in specs:
        d = sp["dag_id"]
        nodes.append({
            "dag_id": d, "role": sp["role"], "layer": sp.get("layer"), "shape": sp["shape"], "wave": meta["wave"][d],
            "schedule": dag_schedule(sp, meta, strategy, starter)[0],
            "upstream": meta["upstream"][d], "downstream": meta["downstream"][d],
            "reads": [{"table": t["entity"], "kind": t["source"], "asset": t["asset"]}
                      for t in sp["tasks"] if t["kind"] == "extract"],
            "writes": [{"table": t["table"], "target": t["target"], "asset": t["asset"]}
                       for t in sp["tasks"] if t["kind"] == "load"],
            "duration_sec": meta["dag_duration"][d],
            "earliest_finish_sec": meta["earliest_finish"][d],
            "tasks": [{"task_id": t["task_id"], "kind": t["kind"], "duration_sec": task_duration(t)}
                      for t in sp["tasks"]],
            "edges": sp["edges"],
        })
    meta_json = {
        "seed": seed,
        "strategy": strategy,
        "namespace": NAMESPACE,
        "start_dag": starter,
        "generator": "generate_random_meta_graph.py",
        "scenario": scenario,
        "dag_count": len(specs),
        "waves": meta["waves"],
        "edges": [{"from": a, "to": b, "table": t, "asset": asset_uri(t)} for a, b, t in meta["edges"]],
        "critical_path": meta["critical_path"],
        "critical_path_sec": meta["critical_path_sec"],
        "wave_sum_sec": meta["wave_sum_sec"],
        "note": "Время без накладных расходов Airflow. critical_path_sec — минимум для мета-графа "
                "(DAG стартует сразу после своих upstream, ориентир для событийной стратегии); "
                "wave_sum_sec — каждая волна ждёт самый долгий DAG предыдущей (ориентир для волновой).",
        "nodes": nodes,
    }
    (out / "meta_graph.json").write_text(json.dumps(meta_json, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "meta_graph.mmd").write_text(render_mermaid(specs, meta), encoding="utf-8")
    (out / "meta_graph.dot").write_text(render_dot(specs, meta), encoding="utf-8")
    if shutil.which("dot"):
        subprocess.run(["dot", "-Tsvg", str(out / "meta_graph.dot"), "-o", str(out / "meta_graph.svg")], check=False)
    return {"specs": specs, "meta": meta, "scenario": scenario, "starter": starter}


def main() -> None:
    p = argparse.ArgumentParser(description="Генератор случайного мета-графа ETL-DAG'ов с волновой и событийной стратегией")
    p.add_argument("--out", default="dags/generated_etl", help="Папка (внутри dags_folder); варианты — в подпапках wave/ и event/")
    p.add_argument("--seed", type=int, default=755773, help="Seed: тот же seed — тот же мета-граф")
    p.add_argument("--dags", type=int, default=DAG_COUNT, help=f"Сколько DAG'ов в мета-графе, 9–14 (по умолчанию {DAG_COUNT})")
    p.add_argument("--strategy", choices=["wave", "event", "both"], default="both",
                   help="Какой вариант создать: волновой, событийный или оба (по умолчанию оба)")
    p.add_argument("--clean", action="store_true", help="Удалить папку --out целиком перед генерацией")
    args = p.parse_args()

    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    out = Path(args.out).expanduser()
    if args.clean and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    strategies = ["wave", "event"] if args.strategy == "both" else [args.strategy]
    results = {st: generate_variant(out / st, seed, args.dags, st) for st in strategies}

    r = next(iter(results.values()))
    specs, meta = r["specs"], r["meta"]
    short = lambda d: d.split("_", 3)[-1]
    shape_of = {sp["dag_id"]: sp["shape"] for sp in specs}
    layer_of = {sp["dag_id"]: sp["layer"] for sp in specs}
    n3 = sum(sp["shape"] == "three_sources" for sp in specs)
    print(f"Мета-граф: {len(specs)} DAG'ов, {len(meta['edges'])} связей, {len(meta['waves'])} волн, "
          f"слияний трёх веток: {n3}, сценарий: {r['scenario']} (seed={seed})")
    for i, wv in enumerate(meta["waves"], start=1):
        print(f"  волна {i}: " + ", ".join(f"{short(d)} [{layer_of[d]}, {shape_of[d]}, {meta['dag_duration'][d]} с]"
                                           for d in wv))
    print("Связи (через таблицы):")
    for a, b, t in meta["edges"]:
        print(f"  {short(a)} --[{t}]--> {short(b)}")
    print(f"Ориентир без накладных Airflow: волновая ≈ {meta['wave_sum_sec']} с (сумма волн), "
          f"событийная ≥ {meta['critical_path_sec']} с (критический путь)")
    print()
    for st, res in results.items():
        title = "Волновая" if st == "wave" else "Событийная"
        print(f"{title:<10} -> {out / st}   запустить: {res['starter']}")


if __name__ == "__main__":
    main()
