import argparse
import heapq
import json
from collections import deque
from dataclasses import dataclass
from decimal import Decimal


EXAMPLE = """
{
  "external_datasets": ["orders_source", "customers_source", "stock_source", "payments_source"],
  "processes": [
    {"id": "extract_orders", "name": "Извлечение заказов", "duration": 10, "inputs": ["orders_source"], "outputs": ["orders_raw"]},
    {"id": "clean_orders", "name": "Очистка заказов", "duration": 14, "inputs": ["orders_raw"], "outputs": ["orders_clean"]},
    {"id": "validate_orders", "name": "Проверка заказов", "duration": 6, "inputs": ["orders_clean"], "outputs": ["orders_valid", "orders_check"]},
    {"id": "prepare_orders", "name": "Подготовка позиций заказов", "duration": 8, "inputs": ["orders_valid"], "outputs": ["order_items"]},
    {"id": "extract_customers", "name": "Извлечение клиентов", "duration": 7, "inputs": ["customers_source"], "outputs": ["customers_raw"]},
    {"id": "clean_customers", "name": "Очистка клиентов", "duration": 9, "inputs": ["customers_raw"], "outputs": ["customers_clean"]},
    {"id": "deduplicate_customers", "name": "Удаление дубликатов клиентов", "duration": 8, "inputs": ["customers_clean"], "outputs": ["customers_unique"]},
    {"id": "prepare_customers", "name": "Подготовка справочника клиентов", "duration": 5, "inputs": ["customers_unique"], "outputs": ["customers_dim"]},
    {"id": "extract_stock", "name": "Извлечение остатков", "duration": 9, "inputs": ["stock_source"], "outputs": ["stock_raw"]},
    {"id": "clean_stock", "name": "Очистка остатков", "duration": 8, "inputs": ["stock_raw"], "outputs": ["stock_clean"]},
    {"id": "validate_stock", "name": "Проверка остатков", "duration": 6, "inputs": ["stock_clean"], "outputs": ["stock_valid", "stock_check"]},
    {"id": "aggregate_stock", "name": "Агрегация остатков", "duration": 9, "inputs": ["stock_valid"], "outputs": ["stock_daily"]},
    {"id": "extract_payments", "name": "Извлечение платежей", "duration": 11, "inputs": ["payments_source"], "outputs": ["payments_raw"]},
    {"id": "clean_payments", "name": "Очистка платежей", "duration": 12, "inputs": ["payments_raw"], "outputs": ["payments_clean"]},
    {"id": "validate_payments", "name": "Проверка платежей", "duration": 7, "inputs": ["payments_clean"], "outputs": ["payments_valid", "payments_check"]},
    {"id": "aggregate_payments", "name": "Агрегация платежей", "duration": 8, "inputs": ["payments_valid"], "outputs": ["payments_by_order"]},
    {"id": "join_sales", "name": "Объединение заказов и клиентов", "duration": 12, "inputs": ["order_items", "customers_dim"], "outputs": ["sales"]},
    {"id": "join_payments", "name": "Сопоставление заказов и платежей", "duration": 10, "inputs": ["order_items", "payments_by_order"], "outputs": ["paid_orders"]},
    {"id": "join_stock", "name": "Объединение продаж и остатков", "duration": 9, "inputs": ["sales", "stock_daily"], "outputs": ["sales_with_stock"]},
    {"id": "reconcile_sales", "name": "Сверка продаж и оплат", "duration": 8, "inputs": ["sales", "paid_orders"], "outputs": ["reconciled_sales"]},
    {"id": "build_sales_mart", "name": "Построение витрины продаж", "duration": 13, "inputs": ["sales_with_stock", "reconciled_sales"], "outputs": ["sales_mart"]},
    {"id": "build_quality_report", "name": "Формирование отчёта о качестве", "duration": 6, "inputs": ["orders_check", "stock_check", "payments_check", "reconciled_sales"], "outputs": ["quality_report"]},
    {"id": "publish_sales_mart", "name": "Публикация витрины", "duration": 7, "inputs": ["sales_mart"], "outputs": ["published_sales_mart"]},
    {"id": "publish_quality_report", "name": "Публикация отчёта о качестве", "duration": 4, "inputs": ["quality_report"], "outputs": ["published_quality_report"]},
    {"id": "notify", "name": "Отправка уведомления", "duration": 2, "inputs": ["published_sales_mart", "published_quality_report"], "outputs": ["notification"]}
  ],
  "required_edges": [
    ["validate_orders", "aggregate_stock"],
    ["deduplicate_customers", "join_payments"],
    ["validate_stock", "join_sales"],
    ["validate_payments", "join_stock"],
    ["join_stock", "publish_quality_report"],
    ["build_quality_report", "publish_sales_mart"]
  ]
}
"""


@dataclass(frozen=True)
class Process:
    duration: Decimal
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class Execution:
    process: str
    worker: int
    start: Decimal
    finish: Decimal


def name_list(value, field):
    if not isinstance(value, list) or any(
        not isinstance(name, str) or not name.strip() for name in value
    ):
        raise ValueError(f"{field}: ожидается список непустых строк")
    return tuple(dict.fromkeys(value))


def load_input():
    data = json.loads(EXAMPLE, parse_float=Decimal)
    if not isinstance(data, dict):
        raise ValueError("Входной JSON должен быть объектом")

    external = set(name_list(data.get("external_datasets", []), "external_datasets"))
    rows = data.get("processes")
    if not isinstance(rows, list) or not rows:
        raise ValueError("processes: укажите хотя бы один процесс")

    processes = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Каждый процесс должен быть объектом")
        name = row.get("id")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("У каждого процесса должен быть непустой id")
        if name in processes:
            raise ValueError(f"Повторяющийся id процесса: {name}")
        duration = row.get("duration")
        if type(duration) not in (int, Decimal):
            raise ValueError(f"{name}: duration должна быть числом секунд")
        duration = Decimal(duration)
        if not duration.is_finite() or duration < 0:
            raise ValueError(f"{name}: duration должна быть конечной и неотрицательной")
        processes[name] = Process(
            duration,
            name_list(row.get("inputs", []), f"{name}.inputs"),
            name_list(row.get("outputs", []), f"{name}.outputs"),
        )

    required = data.get("required_edges", [])
    if not isinstance(required, list):
        raise ValueError("required_edges: ожидается список пар")
    for edge in required:
        if not isinstance(edge, list) or len(edge) != 2 or any(
            not isinstance(name, str) or name not in processes for name in edge
        ):
            raise ValueError(f"Обязательная связь должна содержать два известных id: {edge!r}")
    return processes, external, required


def build_graph(processes, external, required):
    producers = {}
    for name, process in processes.items():
        for dataset in process.outputs:
            producers.setdefault(dataset, []).append(name)

    successors = {name: {} for name in processes}
    for consumer, process in processes.items():
        for dataset in process.inputs:
            if dataset in external:
                continue
            sources = producers.get(dataset, [])
            if not sources:
                raise ValueError(f"{consumer}: нет производителя набора {dataset!r}")
            if len(sources) != 1:
                raise ValueError(
                    f"{consumer}: несколько производителей набора {dataset!r}: "
                    + ", ".join(sources)
                )
            successors[sources[0]][consumer] = None

    for parent, child in required:
        successors[parent][child] = None

    indegree = dict.fromkeys(processes, 0)
    for children in successors.values():
        for child in children:
            indegree[child] += 1

    remaining = indegree.copy()
    queue = deque(name for name in processes if remaining[name] == 0)
    order = []
    while queue:
        name = queue.popleft()
        order.append(name)
        for child in successors[name]:
            remaining[child] -= 1
            if remaining[child] == 0:
                queue.append(child)
    if len(order) != len(processes):
        raise ValueError("В мета-графе обнаружен цикл зависимостей")
    return successors, indegree, order


def critical_priorities(processes, successors, order):
    priorities = {}
    for name in reversed(order):
        tail = max((priorities[child] for child in successors[name]), default=0)
        priorities[name] = processes[name].duration + tail
    return priorities


def simulate(processes, successors, indegree, priorities, workers):
    remaining = indegree.copy()
    input_order = {name: index for index, name in enumerate(processes)}
    ready = []
    running = []
    free_workers = list(range(1, min(workers, len(processes)) + 1))
    schedule = []
    now = Decimal(0)

    def enqueue(name):
        heapq.heappush(ready, (-priorities[name], input_order[name], name))

    for name in processes:
        if remaining[name] == 0:
            enqueue(name)

    while ready or running:
        while ready and free_workers:
            _, _, name = heapq.heappop(ready)
            worker = heapq.heappop(free_workers)
            finish = now + processes[name].duration
            schedule.append(Execution(name, worker, now, finish))
            heapq.heappush(running, (finish, worker, name))
            if finish == now:
                break

        now = running[0][0]
        while running and running[0][0] == now:
            _, worker, name = heapq.heappop(running)
            heapq.heappush(free_workers, worker)
            for child in successors[name]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    enqueue(child)

    return schedule, now


def main():
    parser = argparse.ArgumentParser(
        description="Построение ETL-мета-графа и моделирование событийного расписания."
    )
    parser.add_argument("--workers", type=int, default=3, help="Число исполнителей (по умолчанию 3)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers должно быть положительным целым числом")

    try:
        processes, external, required = load_input()
        successors, indegree, order = build_graph(processes, external, required)
    except ValueError as error:
        parser.error(str(error))

    priorities = critical_priorities(processes, successors, order)
    schedule, makespan = simulate(processes, successors, indegree, priorities, args.workers)
    sequential = sum(process.duration for process in processes.values())
    print("Рёбра перестроенного мета-графа:")
    edges = [f"{parent} -> {child}" for parent in successors for child in successors[parent]]
    print("\n".join(edges) or "Рёбер нет")
    print("\nСобытийное расписание:")
    for item in schedule:
        print(
            f"{item.process}: исполнитель {item.worker}, "
            f"старт {item.start:f} с, завершение {item.finish:f} с, "
            f"приоритет {priorities[item.process]:f} с"
        )
    print(f"Последовательное выполнение: {sequential:f} с")
    print(f"Длительность критического пути: {max(priorities.values()):f} с")
    print(f"Событийное выполнение ({args.workers} исп.): {makespan:f} с")
    if sequential:
        gain = (sequential - makespan) / sequential * 100
        print(f"Сокращение времени: {gain:.2f} %")


if __name__ == "__main__":
    main()
