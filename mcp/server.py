"""MCP-сервер помощника по оценке AI-систем.

Инструменты считают метрики детерминированно, кодом, а не рассуждением модели.
Главное правило сервера: агрегат никогда не возвращается без разбора ошибок по
типам и без идентификаторов примеров, попавших в каждую корзину. Получить одну
цифру без возможности провалиться в данные под ней здесь нельзя.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

from mcp.server import MCPServer

mcp = MCPServer(
    "ai-eval-qa",
    instructions=(
        "Расчёт метрик качества AI-систем, аудит датасетов, запуск и калибровка "
        "судьи, выгрузка трейсов. Каждый агрегат возвращается вместе с разбором "
        "по типам ошибок и списком идентификаторов примеров."
    ),
)


class InputError(ValueError):
    """Ошибка во входных данных, которую должен починить вызывающий."""


def _check_lengths(**named: Sequence[Any]) -> int:
    """Проверяет, что все переданные последовательности одной длины.

    Расхождение длин — самая дешёвая и самая частая ошибка в расчёте метрик:
    списки съезжают на один элемент, и метрика считается, но врёт. Поэтому
    проверка стоит до любого расчёта и прекращает работу, а не предупреждает.
    """
    lengths = {name: len(seq) for name, seq in named.items()}
    unique = set(lengths.values())
    if len(unique) > 1:
        parts = ", ".join(f"{n}={l}" for n, l in lengths.items())
        raise InputError(f"длины не совпадают: {parts}")
    size = unique.pop() if unique else 0
    if size == 0:
        raise InputError("переданы пустые данные: считать нечего")
    return size


def _resolve_ids(ids: list[str] | None, size: int) -> list[str]:
    if ids is None:
        return [str(i) for i in range(size)]
    if len(ids) != size:
        raise InputError(f"длины не совпадают: ids={len(ids)}, предсказаний={size}")
    return [str(i) for i in ids]


@mcp.tool(
    name="metrics_classification",
    description=(
        "Считает метрики классификации и обязательный разбор ошибок по типам. "
        "Возвращает accuracy, precision, recall, F1 (по классам и усреднённые), "
        "матрицу ошибок и списки идентификаторов примеров в каждой корзине. "
        "Применять, когда есть предсказания модели и эталонные метки."
    ),
)
def metrics_classification(
    predictions: list[str | int],
    true_labels: list[str | int],
    ids: list[str] | None = None,
    positive_label: str | int | None = None,
) -> dict[str, Any]:
    """Метрики классификации вместе с разбором ошибок.

    Args:
        predictions: что предсказала система, по одному значению на пример.
        true_labels: эталонные метки той же длины и в том же порядке.
        ids: идентификаторы примеров. Если не переданы, используются индексы.
        positive_label: какой класс считать положительным в бинарной задаче.
            Для бинарной задачи без явного значения берётся 1, затем "1",
            затем True, если такой класс присутствует.

    Returns:
        Словарь с полями ``summary``, ``per_class``, ``confusion`` и ``errors``.
        Поле ``errors`` всегда заполнено: агрегат без разбора не возвращается.
    """
    size = _check_lengths(predictions=predictions, true_labels=true_labels)
    example_ids = _resolve_ids(ids, size)

    classes = sorted({str(x) for x in predictions} | {str(x) for x in true_labels})
    pred = [str(x) for x in predictions]
    true = [str(x) for x in true_labels]

    correct_ids = [example_ids[i] for i in range(size) if pred[i] == true[i]]
    wrong_ids = [example_ids[i] for i in range(size) if pred[i] != true[i]]
    accuracy = len(correct_ids) / size

    confusion: dict[str, dict[str, int]] = {
        t: {p: 0 for p in classes} for t in classes
    }
    for i in range(size):
        confusion[true[i]][pred[i]] += 1

    per_class: dict[str, dict[str, Any]] = {}
    for cls in classes:
        tp = sum(1 for i in range(size) if pred[i] == cls and true[i] == cls)
        fp = sum(1 for i in range(size) if pred[i] == cls and true[i] != cls)
        fn = sum(1 for i in range(size) if pred[i] != cls and true[i] == cls)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        if precision is None or recall is None or precision + recall == 0:
            f1 = None
        else:
            f1 = 2 * precision * recall / (precision + recall)
        per_class[cls] = {
            "support": sum(1 for i in range(size) if true[i] == cls),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fp_ids": [example_ids[i] for i in range(size) if pred[i] == cls and true[i] != cls],
            "fn_ids": [example_ids[i] for i in range(size) if pred[i] != cls and true[i] == cls],
        }

    measurable = [c for c in classes if per_class[c]["f1"] is not None]
    macro_f1 = (
        sum(per_class[c]["f1"] for c in measurable) / len(measurable)
        if measurable
        else None
    )

    summary: dict[str, Any] = {
        "total": size,
        "correct": len(correct_ids),
        "wrong": len(wrong_ids),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "classes": classes,
    }

    binary = len(classes) == 2
    if binary:
        pos = str(positive_label) if positive_label is not None else None
        if pos is None:
            for candidate in ("1", "True", "true", "spam", "positive"):
                if candidate in classes:
                    pos = candidate
                    break
        if pos is None:
            pos = classes[-1]
        neg = [c for c in classes if c != pos][0]
        summary["positive_label"] = pos
        summary["precision"] = per_class[pos]["precision"]
        summary["recall"] = per_class[pos]["recall"]
        summary["f1"] = per_class[pos]["f1"]
        errors = {
            "false_positive": {
                "meaning": f"предсказано «{pos}», на самом деле «{neg}» — ложное срабатывание",
                "count": per_class[pos]["fp"],
                "ids": per_class[pos]["fp_ids"],
            },
            "false_negative": {
                "meaning": f"предсказано «{neg}», на самом деле «{pos}» — пропуск цели",
                "count": per_class[pos]["fn"],
                "ids": per_class[pos]["fn_ids"],
            },
        }
    else:
        pairs = Counter(
            (true[i], pred[i]) for i in range(size) if pred[i] != true[i]
        )
        errors = {
            f"{t}->{p}": {
                "meaning": f"эталон «{t}», предсказано «{p}»",
                "count": n,
                "ids": [
                    example_ids[i]
                    for i in range(size)
                    if true[i] == t and pred[i] == p
                ],
            }
            for (t, p), n in pairs.most_common()
        }

    notes: list[str] = []
    if size < 30:
        notes.append(
            f"примеров всего {size}: агрегат неустойчив, доверять одной цифре нельзя"
        )
    support = {c: per_class[c]["support"] for c in classes}
    if support and min(support.values()) == 0:
        empty = [c for c, s in support.items() if s == 0]
        notes.append(
            "классы встречаются только в предсказаниях, но не в эталоне: "
            + ", ".join(empty)
        )
    elif support and max(support.values()) > 0:
        ratio = min(support.values()) / max(support.values())
        if ratio < 0.2:
            notes.append(
                "классы сильно несбалансированы: accuracy вводит в заблуждение, "
                "смотреть на precision и recall по редкому классу"
            )

    return {
        "summary": summary,
        "per_class": per_class,
        "confusion": confusion,
        "errors": errors,
        "correct_ids": correct_ids,
        "wrong_ids": wrong_ids,
        "notes": notes,
    }


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
