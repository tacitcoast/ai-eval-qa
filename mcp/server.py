"""MCP-сервер помощника по оценке AI-систем.

Инструменты считают метрики детерминированно, кодом, а не рассуждением модели.
Главное правило сервера: агрегат никогда не возвращается без разбора ошибок по
типам и без идентификаторов примеров, попавших в каждую корзину. Получить одну
цифру без возможности провалиться в данные под ней здесь нельзя.
"""

from __future__ import annotations

import base64
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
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


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Линейно интерполированный перцентиль по уже отсортированному списку."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    k = p * (n - 1)
    lo = int(k)
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (k - lo) * (sorted_vals[hi] - sorted_vals[lo])


@mcp.tool(
    name="metrics_regression",
    description=(
        "Считает метрики регрессии и обязательный разбор остатков. Возвращает "
        "MAE, RMSE, R², распределение остатков по квартилям, примеры с наибольшей "
        "абсолютной ошибкой и разделение на завышения и занижения с "
        "идентификаторами. Применять, когда предсказание и эталон — числа."
    ),
)
def metrics_regression(
    predictions: list[float],
    true_values: list[float],
    ids: list[str] | None = None,
    tolerance: float | None = None,
) -> dict[str, Any]:
    """Метрики регрессии вместе с разбором остатков.

    Args:
        predictions: предсказанные числовые величины.
        true_values: эталонные величины той же длины и порядка.
        ids: идентификаторы примеров; по умолчанию индексы.
        tolerance: допуск абсолютной ошибки. Если задан, примеры с ошибкой выше
            него выносятся отдельной корзиной с идентификаторами.

    Returns:
        Поля ``summary``, ``residual_distribution``, ``worst_examples``,
        ``errors`` (завышения, занижения, при допуске — выход за него) и
        ``notes``. Агрегат без разбора по примерам не возвращается.
    """
    size = _check_lengths(predictions=predictions, true_values=true_values)
    example_ids = _resolve_ids(ids, size)
    try:
        pred = [float(x) for x in predictions]
        true = [float(x) for x in true_values]
    except (TypeError, ValueError) as exc:
        raise InputError(f"нечисловое значение в данных: {exc}")

    residuals = [pred[i] - true[i] for i in range(size)]
    abs_err = [abs(r) for r in residuals]
    mae = sum(abs_err) / size
    rmse = (sum(r * r for r in residuals) / size) ** 0.5
    mean_true = sum(true) / size
    ss_tot = sum((t - mean_true) ** 2 for t in true)
    ss_res = sum(r * r for r in residuals)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else None

    per_example = [
        {
            "id": example_ids[i],
            "pred": pred[i],
            "true": true[i],
            "residual": residuals[i],
            "abs_error": abs_err[i],
        }
        for i in range(size)
    ]
    order = sorted(range(size), key=lambda i: -abs_err[i])
    worst = [per_example[i] for i in order[: min(10, size)]]

    over = [example_ids[i] for i in range(size) if residuals[i] > 0]
    under = [example_ids[i] for i in range(size) if residuals[i] < 0]
    exact = [example_ids[i] for i in range(size) if residuals[i] == 0]
    errors: dict[str, Any] = {
        "over_prediction": {
            "meaning": "предсказано больше эталона",
            "count": len(over),
            "ids": over,
        },
        "under_prediction": {
            "meaning": "предсказано меньше эталона",
            "count": len(under),
            "ids": under,
        },
    }
    if tolerance is not None:
        out = [example_ids[i] for i in range(size) if abs_err[i] > tolerance]
        errors["out_of_tolerance"] = {
            "meaning": f"абсолютная ошибка больше допуска {tolerance}",
            "count": len(out),
            "ids": out,
        }

    sorted_res = sorted(residuals)
    residual_distribution = {
        "min": sorted_res[0],
        "p25": _percentile(sorted_res, 0.25),
        "median": _percentile(sorted_res, 0.5),
        "p75": _percentile(sorted_res, 0.75),
        "max": sorted_res[-1],
        "mean": sum(residuals) / size,
    }

    notes: list[str] = []
    if size < 30:
        notes.append(f"примеров всего {size}: агрегат неустойчив, доверять одной цифре нельзя")
    if r2 is None:
        notes.append("эталон постоянен: R² не определён, дисперсия эталона нулевая")

    return {
        "summary": {
            "total": size,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "exact": len(exact),
        },
        "residual_distribution": residual_distribution,
        "worst_examples": worst,
        "errors": errors,
        "notes": notes,
    }


def _norm_text(s: Any) -> str:
    return " ".join(str(s).lower().split())


def _lcs_len(a: list[str], b: list[str]) -> int:
    """Длина наибольшей общей подпоследовательности токенов."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def _bleu(cand: list[str], ref: list[str], max_n: int = 4) -> float:
    """Упрощённый BLEU: среднее геометрическое modified precision до 4-грамм со
    штрафом за краткость. Без сглаживания — как исходный BLEU на одной паре, при
    нулевой точности по какому-то n итог 0."""
    if not cand or not ref:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        if len(cand) < n:
            break
        cand_ng = Counter(tuple(cand[i : i + n]) for i in range(len(cand) - n + 1))
        ref_ng = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
        overlap = sum(min(c, ref_ng[g]) for g, c in cand_ng.items())
        total = sum(cand_ng.values())
        precisions.append(overlap / total if total else 0.0)
    if not precisions or min(precisions) == 0:
        geo = 0.0
    else:
        geo = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    bp = 1.0 if len(cand) >= len(ref) else math.exp(1 - len(ref) / len(cand))
    return bp * geo


@mcp.tool(
    name="metrics_text",
    description=(
        "Считает лексические метрики сходства текста с эталоном и обязательный "
        "разбор по примерам. Возвращает exact match, пословную F1, ROUGE-L и BLEU "
        "по каждому примеру, средние по набору, разбивку на точные, частичные и "
        "непересекающиеся ответы с идентификаторами и худшие примеры. Эмбеддинговое "
        "сходство требует модели и в этот инструмент не входит."
    ),
)
def metrics_text(
    predictions: list[str],
    references: list[str],
    ids: list[str] | None = None,
) -> dict[str, Any]:
    """Лексические метрики текста вместе с разбором по примерам.

    Args:
        predictions: ответы системы.
        references: эталонные ответы той же длины и порядка.
        ids: идентификаторы примеров; по умолчанию индексы.

    Returns:
        Поля ``summary`` (средние), ``per_example``, ``buckets`` (точные,
        частичные, непересекающиеся — с идентификаторами), ``worst_examples`` и
        ``notes``.
    """
    size = _check_lengths(predictions=predictions, references=references)
    example_ids = _resolve_ids(ids, size)

    per_example: list[dict[str, Any]] = []
    for i in range(size):
        pred_n = _norm_text(predictions[i])
        ref_n = _norm_text(references[i])
        pt = pred_n.split()
        rt = ref_n.split()
        exact = 1.0 if pred_n == ref_n else 0.0
        common = sum((Counter(pt) & Counter(rt)).values())
        precision = common / len(pt) if pt else 0.0
        recall = common / len(rt) if rt else 0.0
        token_f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        lcs = _lcs_len(pt, rt)
        rl_p = lcs / len(pt) if pt else 0.0
        rl_r = lcs / len(rt) if rt else 0.0
        rouge_l = 2 * rl_p * rl_r / (rl_p + rl_r) if rl_p + rl_r else 0.0
        bleu = _bleu(pt, rt)
        per_example.append(
            {
                "id": example_ids[i],
                "exact_match": exact,
                "token_f1": token_f1,
                "rouge_l": rouge_l,
                "bleu": bleu,
            }
        )

    def mean(key: str) -> float:
        return sum(e[key] for e in per_example) / size

    exact_ids = [e["id"] for e in per_example if e["exact_match"] == 1.0]
    zero_ids = [e["id"] for e in per_example if e["token_f1"] == 0.0]
    partial_ids = [
        e["id"]
        for e in per_example
        if e["exact_match"] == 0.0 and e["token_f1"] > 0.0
    ]
    worst = sorted(per_example, key=lambda e: e["token_f1"])[: min(10, size)]

    notes: list[str] = []
    if size < 30:
        notes.append(f"примеров всего {size}: средним по набору доверять рано")
    empty_ref = [example_ids[i] for i in range(size) if not _norm_text(references[i])]
    if empty_ref:
        notes.append("пустой эталон в примерах: " + ", ".join(empty_ref[:10]))

    return {
        "summary": {
            "total": size,
            "exact_match": mean("exact_match"),
            "token_f1": mean("token_f1"),
            "rouge_l": mean("rouge_l"),
            "bleu": mean("bleu"),
        },
        "buckets": {
            "exact": {"count": len(exact_ids), "ids": exact_ids},
            "partial": {"count": len(partial_ids), "ids": partial_ids},
            "no_overlap": {"count": len(zero_ids), "ids": zero_ids},
        },
        "per_example": per_example,
        "worst_examples": worst,
        "notes": notes,
    }


@mcp.tool(
    name="dataset_audit",
    description=(
        "Проверяет набор данных для оценки до прогона. Возвращает размер, точные "
        "дубликаты входов, пустые поля, распределение и перекос меток, "
        "распределение длин входа — всё с идентификаторами затронутых примеров — и "
        "предупреждения о нехватке негативных случаев. Применять перед прогоном, "
        "чтобы не мерить на кривом наборе."
    ),
)
def dataset_audit(
    inputs: list[str],
    references: list[str] | None = None,
    labels: list[str] | None = None,
    ids: list[str] | None = None,
) -> dict[str, Any]:
    """Аудит набора данных.

    Args:
        inputs: входы примеров (запросы).
        references: эталонные ответы, если есть; проверяются на пустоту.
        labels: метки классов, если есть; проверяется баланс.
        ids: идентификаторы примеров; по умолчанию индексы.

    Returns:
        Поля ``summary``, ``duplicates``, ``empty``, ``labels``,
        ``input_length`` и ``notes``. Каждая проблема сопровождается
        идентификаторами примеров.
    """
    size = _check_lengths(inputs=inputs)
    example_ids = _resolve_ids(ids, size)
    if references is not None and len(references) != size:
        raise InputError(f"длины не совпадают: references={len(references)}, inputs={size}")
    if labels is not None and len(labels) != size:
        raise InputError(f"длины не совпадают: labels={len(labels)}, inputs={size}")

    groups: dict[str, list[str]] = {}
    for i in range(size):
        groups.setdefault(_norm_text(inputs[i]), []).append(example_ids[i])
    duplicate_groups = [g for g in groups.values() if len(g) > 1]
    duplicated_ids = [i for g in duplicate_groups for i in g]

    empty_inputs = [example_ids[i] for i in range(size) if not _norm_text(inputs[i])]
    empty_refs = (
        [example_ids[i] for i in range(size) if not _norm_text(references[i])]
        if references is not None
        else []
    )

    label_block: dict[str, Any] = {}
    notes: list[str] = []
    if labels is not None:
        counts = Counter(str(x) for x in labels)
        by_label = {
            lbl: [example_ids[i] for i in range(size) if str(labels[i]) == lbl]
            for lbl in counts
        }
        ratio = min(counts.values()) / max(counts.values()) if counts else None
        label_block = {
            "distribution": dict(counts),
            "ids_by_label": by_label,
            "balance_ratio": ratio,
        }
        if ratio is not None and ratio < 0.2:
            label_block["imbalanced"] = True
            notes.append(
                "метки сильно несбалансированы: редкий класс недопроверен, "
                "accuracy по такому набору вводит в заблуждение"
            )
        if len(counts) == 1:
            notes.append(
                "в наборе один класс: негативные случаи отсутствуют, устойчивость "
                "и отказ системы не проверяются"
            )

    lengths = sorted(float(len(_norm_text(inputs[i]).split())) for i in range(size))
    input_length = {
        "min": lengths[0],
        "median": _percentile(lengths, 0.5),
        "max": lengths[-1],
    }

    if duplicated_ids:
        notes.append(
            f"точные дубликаты входа в {len(duplicate_groups)} группах: оценка по ним "
            "повторно считает один и тот же случай"
        )
    if empty_inputs:
        notes.append("пустой вход в примерах: " + ", ".join(empty_inputs[:10]))
    if size < 100:
        notes.append(
            f"в наборе {size} примеров: для содержательной проверки нужны сотни"
        )

    return {
        "summary": {
            "total": size,
            "unique_inputs": len(groups),
            "duplicate_groups": len(duplicate_groups),
            "has_labels": labels is not None,
            "has_references": references is not None,
        },
        "duplicates": {"groups": duplicate_groups, "ids": duplicated_ids},
        "empty": {"inputs": empty_inputs, "references": empty_refs},
        "labels": label_block,
        "input_length": input_length,
        "notes": notes,
    }


def _rank(values: list[float]) -> list[float]:
    """Средние ранги значений для корреляции Спирмена, с учётом совпадений."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _pearson(a: list[float], b: list[float]) -> float | None:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    va = sum((a[i] - ma) ** 2 for i in range(n))
    vb = sum((b[i] - mb) ** 2 for i in range(n))
    if va == 0 or vb == 0:
        return None
    return cov / (va * vb) ** 0.5


@mcp.tool(
    name="judge_calibrate",
    description=(
        "Сверяет оценки судьи на языковой модели с ручной разметкой и возвращает "
        "обязательный разбор расхождений. Для числовых оценок — долю точных "
        "совпадений, долю в пределах допуска, корреляции Пирсона и Спирмена, MAE; "
        "для категориальных — долю совпадений и каппу Коэна; и в обоих случаях "
        "худшие расхождения с идентификаторами. Применять, чтобы проверить, можно "
        "ли доверять судье."
    ),
)
def judge_calibrate(
    judge_scores: list[Any],
    human_scores: list[Any],
    ids: list[str] | None = None,
    tolerance: float | None = None,
) -> dict[str, Any]:
    """Калибровка судьи: согласие его оценок с ручной разметкой.

    Args:
        judge_scores: оценки судьи, по одной на пример.
        human_scores: ручная разметка той же длины и порядка — эталон сверки.
        ids: идентификаторы примеров; по умолчанию индексы.
        tolerance: для числовых оценок допуск, в пределах которого оценки
            считаются согласными.

    Returns:
        Поля ``summary`` (метрики согласия), ``disagreements`` (худшие
        расхождения с идентификаторами), ``per_example`` и ``notes``. Доля
        совпадений без списка расхождений не возвращается.
    """
    size = _check_lengths(judge_scores=judge_scores, human_scores=human_scores)
    example_ids = _resolve_ids(ids, size)

    try:
        jf = [float(x) for x in judge_scores]
        hf = [float(x) for x in human_scores]
        numeric = True
    except (TypeError, ValueError):
        numeric = False

    js = [str(x) for x in judge_scores]
    hs = [str(x) for x in human_scores]
    exact_match = [js[i] == hs[i] for i in range(size)]
    exact_agreement = sum(exact_match) / size

    summary: dict[str, Any] = {
        "total": size,
        "exact_agreement": exact_agreement,
        "mode": "numeric" if numeric else "categorical",
    }
    per_example: list[dict[str, Any]] = []

    if numeric:
        abs_diff = [abs(jf[i] - hf[i]) for i in range(size)]
        summary["mae"] = sum(abs_diff) / size
        summary["pearson"] = _pearson(jf, hf)
        summary["spearman"] = _pearson(_rank(jf), _rank(hf))
        if tolerance is not None:
            summary["within_tolerance"] = sum(1 for d in abs_diff if d <= tolerance) / size
            summary["tolerance"] = tolerance
        for i in range(size):
            per_example.append(
                {
                    "id": example_ids[i],
                    "judge": jf[i],
                    "human": hf[i],
                    "abs_diff": abs_diff[i],
                }
            )
        disagree_count = sum(1 for d in abs_diff if d > 0)
        worst = sorted(
            (e for e in per_example if e["abs_diff"] > 0),
            key=lambda e: -e["abs_diff"],
        )[: min(10, size)]
    else:
        classes = sorted(set(js) | set(hs))
        po = exact_agreement
        pj = Counter(js)
        ph = Counter(hs)
        pe = sum((pj[c] / size) * (ph[c] / size) for c in classes)
        summary["cohen_kappa"] = (po - pe) / (1 - pe) if pe != 1 else None
        for i in range(size):
            per_example.append(
                {
                    "id": example_ids[i],
                    "judge": js[i],
                    "human": hs[i],
                    "agree": exact_match[i],
                }
            )
        disagree_count = size - sum(exact_match)
        worst = [e for e in per_example if not e["agree"]][: min(50, size)]

    notes: list[str] = []
    if size < 30:
        notes.append(f"примеров всего {size}: показателю согласия доверять рано")
    if not numeric and summary.get("cohen_kappa") is None:
        notes.append("каппа не определена: разметка вырождена в один класс")

    return {
        "summary": summary,
        "disagreements": {"count": disagree_count, "worst": worst},
        "per_example": per_example,
        "notes": notes,
    }


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else None


def _http_json(
    url: str,
    data: dict | None = None,
    headers: dict | None = None,
    timeout: float = 60.0,
) -> dict:
    """HTTP-запрос с разбором ответа как JSON. POST, если передан `data`, иначе
    GET. Секреты вызывающий кладёт в `headers` из окружения; в аргументы
    инструментов они не попадают."""
    body = json.dumps(data).encode("utf-8") if data is not None else None
    method = "POST" if data is not None else "GET"
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:200].decode("utf-8", "replace")
        raise InputError(f"сервис ответил {exc.code}: {detail}")
    except urllib.error.URLError as exc:
        raise InputError(f"сервис недоступен: {exc.reason}")


def _parse_judge(content: str, required_keys: list[str]) -> tuple[dict | None, str | None]:
    text = content.strip()
    if text.startswith("```"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            text = text[start : end + 1]
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"ответ судьи не JSON: {exc}"
    if not isinstance(data, dict):
        return None, "ответ судьи не объект JSON"
    missing = [k for k in required_keys if k not in data]
    if missing:
        return None, f"в ответе судьи нет полей {missing}"
    return data, None


@mcp.tool(
    name="judge_run",
    description=(
        "Запускает судью на языковой модели по строгой JSON-схеме. Берёт список "
        "примеров (id и готовый промпт судьи) и перечень обязательных полей ответа, "
        "возвращает разобранные вердикты по примерам, список примеров, где ответ "
        "оказался не по схеме (с причиной — не молчаливый пропуск), и счётчик "
        "токенов. Адрес и ключ модели читаются из окружения (JUDGE_BASE_URL, "
        "JUDGE_API_KEY, JUDGE_MODEL), заданного в userConfig плагина, а не из "
        "аргументов."
    ),
)
def judge_run(
    items: list[dict[str, Any]],
    required_keys: list[str],
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Прогон судьи по списку примеров.

    Args:
        items: список словарей ``{"id": ..., "prompt": "<готовый промпт судьи>"}``.
            Промпт уже собран вызывающим (шаблон подставлен); инструмент его не
            формирует.
        required_keys: поля, которые ответ судьи обязан содержать (например
            ``["verdict", "score", "reason"]``). Ответ без них — ошибка примера.
        temperature: температура судьи; по умолчанию 0.

    Returns:
        Поля ``results`` (по примеру: id и разобранный ответ судьи), ``errors``
        (id и причина, где ответ не по схеме), ``usage`` (токены и число вызовов),
        ``model`` и ``notes``.
    """
    base = _env("JUDGE_BASE_URL")
    key = _env("JUDGE_API_KEY")
    model = _env("JUDGE_MODEL") or "gpt-4o-mini"
    if not base or not key:
        raise InputError(
            "нет настроек судьи: задать JUDGE_BASE_URL и JUDGE_API_KEY в userConfig плагина"
        )
    if not items:
        raise InputError("переданы пустые данные: судить нечего")

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
    for i, item in enumerate(items):
        ex_id = str(item.get("id", i))
        prompt = item.get("prompt")
        if not prompt:
            errors.append({"id": ex_id, "error": "нет поля prompt"})
            continue
        try:
            body = _http_json(
                base.rstrip("/") + "/chat/completions",
                data={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "response_format": {"type": "json_object"},
                },
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            )
        except InputError as exc:
            errors.append({"id": ex_id, "error": str(exc)})
            continue
        u = body.get("usage", {})
        usage["input_tokens"] += u.get("prompt_tokens", 0)
        usage["output_tokens"] += u.get("completion_tokens", 0)
        usage["calls"] += 1
        content = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
        parsed, perr = _parse_judge(content, required_keys)
        if perr:
            errors.append({"id": ex_id, "error": perr, "raw": content[:300]})
        else:
            results.append({"id": ex_id, **parsed})

    notes: list[str] = []
    if errors:
        notes.append(
            f"{len(errors)} примеров судья вернул не по схеме или не ответил — см. errors, "
            "это зафиксированные ошибки, а не молчаливый пропуск"
        )
    return {
        "results": results,
        "errors": errors,
        "usage": usage,
        "model": model,
        "notes": notes,
    }


@mcp.tool(
    name="traces_fetch",
    description=(
        "Выгружает трейсы и их оценки из системы наблюдаемости в единую форму. "
        "Реализовано для Langfuse: берёт наблюдения через её публичный API и "
        "нормализует их (id, имя, тип, уровень, задержка, время). Адрес и ключи "
        "читаются из окружения (TRACING_BASE_URL, TRACING_PUBLIC_KEY, "
        "TRACING_SECRET_KEY) из userConfig плагина, а не из аргументов. Списочная "
        "форма не отдаёт вход и выход наблюдения — об этом возвращается нота."
    ),
)
def traces_fetch(
    limit: int = 50,
    user_id: str | None = None,
    system: str = "langfuse",
) -> dict[str, Any]:
    """Выгрузка трейсов из системы наблюдаемости.

    Args:
        limit: сколько наблюдений запросить.
        user_id: фильтр по идентификатору пользователя; при общей учётной записи
            отбирает свои трейсы.
        system: система наблюдаемости; реализована ``langfuse``.

    Returns:
        Поля ``system``, ``count``, ``results`` (нормализованные наблюдения),
        ``error_ids`` (наблюдения с уровнем ERROR) и ``notes``.
    """
    if system != "langfuse":
        raise InputError(
            f"выгрузка реализована для langfuse; система «{system}» не поддержана"
        )
    base = _env("TRACING_BASE_URL")
    pub = _env("TRACING_PUBLIC_KEY")
    sec = _env("TRACING_SECRET_KEY")
    if not base or not pub or not sec:
        raise InputError(
            "нет настроек трассировки: задать TRACING_BASE_URL, TRACING_PUBLIC_KEY "
            "и TRACING_SECRET_KEY в userConfig плагина"
        )
    auth = base64.b64encode(f"{pub}:{sec}".encode("utf-8")).decode("ascii")
    url = base.rstrip("/") + f"/api/public/v2/observations?limit={int(limit)}"
    if user_id:
        url += "&userId=" + urllib.parse.quote(str(user_id))
    body = _http_json(url, headers={"Authorization": "Basic " + auth})
    raw = body.get("data") or body.get("observations") or []
    results = [
        {
            "id": o.get("id"),
            "name": o.get("name"),
            "type": o.get("type"),
            "level": o.get("level"),
            "latency_ms": o.get("latency"),
            "start": o.get("startTime"),
        }
        for o in raw
    ]
    error_ids = [r["id"] for r in results if r.get("level") == "ERROR"]
    notes = [
        "списочная форма наблюдений не отдаёт вход и выход (в ней они пустые); "
        "сверка с конкретными запросами — через интерфейс системы или локальный дамп прогона"
    ]
    if error_ids:
        notes.append(f"наблюдений с уровнем ERROR: {len(error_ids)} — {error_ids[:10]}")
    return {
        "system": system,
        "count": len(results),
        "results": results,
        "error_ids": error_ids,
        "notes": notes,
    }


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
