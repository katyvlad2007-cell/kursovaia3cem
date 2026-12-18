
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from typing import Dict, Tuple

@dataclass(frozen=True)
class Task:
    name: str
    duration: int
    predecessors: Tuple[str, ...] = ()

POLICIES = ("FIFO", "SJF", "LPT", "Critical Path Priority")
WORKER_COUNTS = (2, 3, 4)

def build_graphs() -> Dict[str, Dict[str, Task]]:

    g1 = {
        "E1": Task("Извлечение CRM", 7),
        "E2": Task("Извлечение ERP", 9),
        "E3": Task("Извлечение веб-событий", 6),
        "E4": Task("Извлечение платёжных данных", 11),
        "E5": Task("Извлечение каталога товаров", 5),
        "E6": Task("Извлечение данных доставки", 8),

        "C1": Task("Очистка CRM", 5, ("E1",)),
        "C2": Task("Очистка ERP", 7, ("E2",)),
        "C3": Task("Очистка веб-событий", 8, ("E3",)),
        "C4": Task("Очистка платежей", 4, ("E4",)),
        "C5": Task("Нормализация каталога", 6, ("E5",)),
        "C6": Task("Нормализация доставки", 5, ("E6",)),

        "A1": Task("Агрегация клиентских данных", 6, ("C1", "C2")),
        "A2": Task("Агрегация поведения пользователей", 7, ("C3",)),
        "A3": Task("Агрегация финансов", 8, ("C4", "C5")),
        "A4": Task("Агрегация логистики", 5, ("C6",)),

        "J1": Task("Объединение клиентского и поведенческого блоков", 6, ("A1", "A2")),
        "J2": Task("Объединение финансового и логистического блоков", 7, ("A3", "A4")),
        "M1": Task("Формирование общей модели данных", 8, ("J1", "J2")),
        "Q1": Task("Проверка качества данных", 4, ("M1",)),
        "P1": Task("Публикация витрины", 3, ("Q1",)),
    }

    g2 = {
        "S1": Task("Источник: заказы", 8),
        "S2": Task("Источник: клиенты", 6),
        "S3": Task("Источник: товары", 5),
        "S4": Task("Источник: платежи", 10),
        "S5": Task("Источник: возвраты", 7),
        "S6": Task("Источник: склад", 9),
        "S7": Task("Источник: доставка", 6),
        "S8": Task("Источник: маркетинг", 4),

        "T1": Task("Преобразование заказов", 7, ("S1", "S2")),
        "T2": Task("Преобразование клиентских профилей", 6, ("S2", "S8")),
        "T3": Task("Преобразование товарных данных", 8, ("S3", "S6")),
        "T4": Task("Расчёт платежей и возвратов", 9, ("S4", "S5")),
        "T5": Task("Расчёт складских остатков", 5, ("S3", "S6")),
        "T6": Task("Расчёт доставки", 6, ("S1", "S7")),

        "D1": Task("Витрина продаж", 8, ("T1", "T3")),
        "D2": Task("Витрина клиентов", 5, ("T2",)),
        "D3": Task("Витрина финансов", 7, ("T4",)),
        "D4": Task("Витрина логистики", 6, ("T5", "T6")),

        "U1": Task("Объединение предметных витрин", 8, ("D1", "D2", "D3", "D4")),
        "U2": Task("Расчёт сводных показателей", 6, ("U1",)),
        "Q1": Task("Контроль полноты и качества", 4, ("U2",)),
        "P1": Task("Загрузка итоговой витрины", 3, ("Q1",)),
    }

    g3 = {
        "E1": Task("Извлечение заказов", 9),
        "E2": Task("Извлечение клиентов", 6),
        "E3": Task("Извлечение товаров", 8),

        "N1": Task("Очистка заказов", 6, ("E1",)),
        "N2": Task("Нормализация клиентов", 5, ("E2",)),
        "N3": Task("Нормализация каталога", 7, ("E3",)),

        "P1": Task("Расчёт выручки", 8, ("N1",)),
        "P2": Task("Проверка возвратов", 5, ("N1",)),
        "P3": Task("Сегментация клиентов", 9, ("N2",)),
        "P4": Task("Расчёт активности клиентов", 6, ("N2",)),
        "P5": Task("Категоризация товаров", 7, ("N3",)),
        "P6": Task("Анализ остатков", 5, ("N3",)),
        "P7": Task("Обогащение заказов клиентами", 10, ("N1", "N2")),
        "P8": Task("Обогащение заказов товарами", 8, ("N1", "N3")),

        "A1": Task("Витрина продаж", 7, ("P1", "P2")),
        "A2": Task("Витрина клиентов", 6, ("P3", "P4")),
        "A3": Task("Витрина товаров", 8, ("P5", "P6")),
        "A4": Task("Витрина обогащённых заказов", 9, ("P7", "P8")),

        "M1": Task("Объединение аналитических витрин", 8,
                   ("A1", "A2", "A3", "A4")),
        "Q1": Task("Контроль качества итоговых данных", 4, ("M1",)),
        "F1": Task("Публикация итоговой витрины", 3, ("Q1",)),
    }

    return {
        "Граф 1 — шесть источников и четыре агрегации": g1,
        "Граф 2 — восемь источников и четыре витрины": g2,
        "Граф 3 — расширение до восьми параллельных задач в середине": g3,
    }

def graph_info(tasks: Dict[str, Task]):
    successors = {task_id: [] for task_id in tasks}
    indegree = {task_id: len(task.predecessors) for task_id, task in tasks.items()}

    for task_id, task in tasks.items():
        for parent in task.predecessors:
            if parent not in tasks:
                raise ValueError(f"Неизвестная зависимость: {parent} -> {task_id}")
            successors[parent].append(task_id)

    remaining = indegree.copy()
    queue = deque(task_id for task_id in tasks if remaining[task_id] == 0)
    topo = []
    while queue:
        current = queue.popleft()
        topo.append(current)
        for child in successors[current]:
            remaining[child] -= 1
            if remaining[child] == 0:
                queue.append(child)

    if len(topo) != len(tasks):
        raise ValueError("В графе обнаружен цикл")

    level = {}
    for task_id in topo:
        level[task_id] = max(
            (level[parent] + 1 for parent in tasks[task_id].predecessors),
            default=0
        )
    layer_counts = {}
    for value in level.values():
        layer_counts[value] = layer_counts.get(value, 0) + 1
    max_layer_width = max(layer_counts.values())

    return successors, indegree, topo, layer_counts, max_layer_width

def critical_priorities(tasks, successors, topo):
    priority = {}
    for task_id in reversed(topo):
        priority[task_id] = tasks[task_id].duration + max(
            (priority[child] for child in successors[task_id]),
            default=0
        )
    return priority

def simulate(tasks: Dict[str, Task], workers: int, policy: str):
    successors, indegree, topo, _, _ = graph_info(tasks)
    priorities = critical_priorities(tasks, successors, topo)
    original_order = {task_id: i for i, task_id in enumerate(tasks)}

    ready = []
    running = []
    free_workers = list(range(1, workers + 1))
    heapq.heapify(free_workers)

    completed = set()
    current_time = 0
    arrival = 0

    def enqueue(task_id):
        nonlocal arrival
        arrival += 1
        if policy == "FIFO":
            key = (arrival,)
        elif policy == "SJF":
            key = (tasks[task_id].duration, arrival)
        elif policy == "LPT":
            key = (-tasks[task_id].duration, arrival)
        elif policy == "Critical Path Priority":
            key = (-priorities[task_id], arrival)
        else:
            raise ValueError(policy)
        heapq.heappush(ready, (key, original_order[task_id], task_id))

    for task_id in topo:
        if indegree[task_id] == 0:
            enqueue(task_id)

    while len(completed) < len(tasks):
        while ready and free_workers:
            _, _, task_id = heapq.heappop(ready)
            worker = heapq.heappop(free_workers)
            finish = current_time + tasks[task_id].duration
            heapq.heappush(running, (finish, worker, task_id))

        if not running:
            raise RuntimeError("Планирование остановилось: проверьте граф")

        current_time = running[0][0]
        just_finished = []
        while running and running[0][0] == current_time:
            finish, worker, task_id = heapq.heappop(running)
            completed.add(task_id)
            heapq.heappush(free_workers, worker)
            just_finished.append(task_id)

        newly_ready = []
        for task_id in just_finished:
            for child in successors[task_id]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    newly_ready.append(child)

        for task_id in sorted(newly_ready, key=original_order.get):
            enqueue(task_id)

    return current_time

def print_graph(name, tasks):
    successors, indegree, topo, layers, max_width = graph_info(tasks)
    print("\n" + "=" * 84)
    print(name)
    print(f"Число задач: {len(tasks)}")
    print(f"Максимальное число задач на одном топологическом уровне: {max_width}")
    print("Слои графа:", " | ".join(
        f"уровень {level}: {count} задач"
        for level, count in sorted(layers.items())
    ))
    print("=" * 84)

def print_comparison(graphs):
    print(f"{'Граф':<9} {'Исп.':>5} {'FIFO':>8} {'SJF':>8} {'LPT':>8} "
          f"{'Critical Path':>16}  {'Лучший алгоритм'}")
    print("-" * 102)

    for index, (_, tasks) in enumerate(graphs.items(), start=1):
        for workers in WORKER_COUNTS:
            times = {policy: simulate(tasks, workers, policy) for policy in POLICIES}
            best_time = min(times.values())
            winners = ", ".join(policy for policy in POLICIES
                                if times[policy] == best_time)
            print(f"№{index:<8} {workers:>5} {times['FIFO']:>8} "
                  f"{times['SJF']:>8} {times['LPT']:>8} "
                  f"{times['Critical Path Priority']:>16}  {winners}")
        print("-" * 102)

def main():
    graphs = build_graphs()
    print_comparison(graphs)

if __name__ == "__main__":
    main()
