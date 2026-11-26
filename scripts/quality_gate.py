#!/usr/bin/env python3
"""Единый гейт контура качества.

Режимы:
  --session   сводка протокола и текущего долга (хук SessionStart)
  --remind    одна строка о долге, если он есть (хук UserPromptSubmit)
  --stop      блокирует завершение при незакрытом долге (хук Stop)
  --commit    блокирует git commit при незакрытом долге и при следах
              происхождения в любом публикуемом файле (хук PreToolUse)

Долг — файлы материала, изменённые и не прошедшие ревью. Ведётся в
.review-pending, который пишет check_material.py при каждой записи файла.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_material import origin_patterns  # noqa: E402

PROTOCOL = """Контур качества базы знаний и скиллов:
  1. Факт вносится в reference/ вместе с записью в reference/sources.jsonl.
  2. Скилл выводим из базы: собственного предметного знания не несёт.
  3. После правки материала — агент material-reviewer, отчёт в quality/reviews/.
  4. Каждая находка уходит в хук, в quality/failure-modes.md или помечается разовой.
  5. Снятая формулировка записывается в reference/retracted.jsonl.
Отметку о ревью снимает scripts/mark_reviewed.py после появления отчёта."""


def root() -> Path | None:
    raw = os.environ.get("CLAUDE_PLUGIN_ROOT", "")
    if raw and Path(raw).exists():
        return Path(raw).resolve()
    here = Path(__file__).resolve().parent.parent
    return here if (here / ".claude-plugin").exists() else None


def read_payload() -> dict:
    """Полезная нагрузка хука со stdin. Пустая, если запущено вручную."""
    if sys.stdin.isatty():
        return {}
    try:
        return json.load(sys.stdin) or {}
    except (json.JSONDecodeError, ValueError):
        return {}


def is_commit(payload: dict) -> bool:
    """Гейт коммита трогает только git commit, остальные команды пропускает."""
    command = (payload.get("tool_input") or {}).get("command", "")
    return bool(re.search(r"\bgit\b[^|;&]*\bcommit\b", command))


def debt(base: Path) -> list[str]:
    pending = base / ".review-pending"
    if not pending.exists():
        return []
    return [f for f in pending.read_text(encoding="utf-8").split() if f]


def published(base: Path) -> list[str]:
    """Файлы, которые уйдут в публичный репозиторий: под версионным контролем."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=base, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [f for f in out.split("\n") if f.strip()]


def origin_traces(base: Path) -> list[str]:
    """FM-19: след происхождения в любом публикуемом файле, не только в материале.

    FM-11 закрывает reference/ и skills/. Публикуется весь репозиторий:
    отчёты ревью, реестр режимов отказа, код проверок. Словарь локальный,
    без него проверка пропускается.
    """
    patterns = origin_patterns(base)
    if not patterns:
        return []
    hits: list[str] = []
    for rel in published(base):
        path = base / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for num, line in enumerate(text.splitlines(), 1):
            low = line.lower()
            for pattern in patterns:
                if re.search(pattern, low):
                    hits.append(f"{rel}:{num}  {pattern}")
                    break
    return hits


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--stop"
    base = root()
    if base is None:
        return 0
    outstanding = debt(base)

    if mode == "--session":
        text = PROTOCOL
        if outstanding:
            text += "\n\nНе прошло ревью с прошлой сессии:\n" + "\n".join(
                f"  {f}" for f in outstanding
            )
        print(text)
        return 0

    if mode == "--remind":
        if outstanding:
            print(f"Долг по ревью: {', '.join(outstanding)}")
        return 0

    if mode == "--commit":
        if not is_commit(read_payload()):
            return 0
        traces = origin_traces(base)
        if traces:
            sys.stderr.write(
                "Нельзя выполнить коммит: след происхождения в публикуемом файле "
                "(FM-19).\n\n"
                + "\n".join(f"  {h}" for h in traces)
                + "\n\nПереформулировать либо исключить файл из поставки.\n"
            )
            return 2

    if not outstanding:
        return 0

    what = "завершить работу" if mode == "--stop" else "выполнить коммит"
    sys.stderr.write(
        f"Нельзя {what}: материал изменён, ревью не пройдено.\n\n"
        + "\n".join(f"  {f}" for f in outstanding)
        + "\n\nЗапустить material-reviewer, положить отчёт в quality/reviews/,\n"
          "разобрать находки, затем: python3 scripts/mark_reviewed.py --all\n"
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
