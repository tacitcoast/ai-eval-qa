#!/usr/bin/env python3
"""Таймкод для записи о происхождении — из самой расшифровки, а не по памяти.

Расшифровка записи — строки вида `[   123.4] текст`. Скрипт печатает
таймкоды строк, подходящих под образец, в формате минуты:секунды, пригодном
для поля `loc` в reference/sources.jsonl.

Закрывает FM-21: таймкод, проставленный по памяти, выглядит правдоподобно и
ведёт в другое место записи.

Использование:
  cite.py <путь-к-расшифровке> <образец> [<образец> ...]

Образец — регулярное выражение без учёта регистра. Несколько образцов
печатаются по очереди: распознавание портит латиницу, и один и тот же термин
встречается в нескольких написаниях.

Коды возврата: 0 — хотя бы один образец найден, 1 — не найден ни один.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

LINE = re.compile(r"^\[\s*([0-9.]+)\]\s*(.*)$")


def stamp(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def find(path: Path, pattern: str) -> list[tuple[str, str]]:
    rx = re.compile(pattern, re.I)
    hits = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        m = LINE.match(raw)
        if not m:
            continue
        if rx.search(m.group(2)):
            hits.append((stamp(float(m.group(1))), m.group(2)))
    return hits


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 1
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"нет файла: {path}", file=sys.stderr)
        return 1

    found = False
    for pattern in sys.argv[2:]:
        hits = find(path, pattern)
        print(f"образец «{pattern}»: совпадений {len(hits)}")
        for tc, text in hits:
            print(f"  {tc}  {text[:100]}")
        found = found or bool(hits)
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
