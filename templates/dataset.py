"""Загрузка набора данных для оценки.

Строка набора — не всегда пара вопрос-ответ: обязателен только вход. Эталон
(`expected`) и метка (`label`) заполняются, когда они есть; метрики, которым они
нужны, сами проверяют их наличие.

Формат по расширению: CSV или JSONL. У каждой строки есть идентификатор — либо из
колонки `id`, либо индекс. Идентификатор нужен, чтобы агрегат можно было
развернуть обратно в конкретные примеры.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Example:
    id: str
    input: str
    expected: str | None = None
    label: str | None = None
    extra: dict = field(default_factory=dict)  # прочие колонки, напр. контекст RAG


def load(path: str | Path) -> list[Example]:
    path = Path(path)
    rows = _read_jsonl(path) if path.suffix == ".jsonl" else _read_csv(path)
    out: list[Example] = []
    for i, row in enumerate(rows):
        value = _first(row, "input", "question", "query", "prompt")
        if value is None:
            raise ValueError(
                f"строка {i}: нет поля входа (input/question/query/prompt): {row}"
            )
        known = {"id", "input", "question", "query", "prompt", "expected",
                 "expected_response", "reference", "label", "class"}
        out.append(
            Example(
                id=str(row.get("id", i)),
                input=str(value),
                expected=_opt(_first(row, "expected", "expected_response", "reference")),
                label=_opt(_first(row, "label", "class")),
                extra={k: v for k, v in row.items() if k not in known},
            )
        )
    _warn_duplicates(out)
    return out


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _first(row: dict, *names: str):
    for n in names:
        if n in row and row[n] not in (None, ""):
            return row[n]
    return None


def _opt(value):
    return None if value in (None, "") else str(value)


def _warn_duplicates(examples: list[Example]) -> None:
    """Дубликаты входа не удаляются, но о них сообщается: оценка по ним повторно
    считает один и тот же случай. Решение, что с ними делать, остаётся за тем,
    кто строит оценку."""
    seen: dict[str, int] = {}
    for e in examples:
        seen[e.input] = seen.get(e.input, 0) + 1
    dups = sum(1 for n in seen.values() if n > 1)
    if dups:
        print(f"[dataset] предупреждение: {dups} групп дубликатов входа")


if __name__ == "__main__":
    import sys

    for ex in load(sys.argv[1]):
        print(ex.id, "|", ex.input[:60])
