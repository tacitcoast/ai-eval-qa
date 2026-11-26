#!/usr/bin/env python3
"""Механическая проверка материала базы знаний и скиллов.

Запускается хуком после записи файла. Срабатывает только на файлах внутри
корня плагина: в чужих проектах ничего не проверяет и ничего не печатает.

Закрывает режимы отказа FM-04, FM-05, FM-08 (частично), FM-11, FM-12, FM-13
из quality/failure-modes.md. Остальные ловятся только чтением против
источника и остаются за агентом material-reviewer.

Коды возврата: 0 — чисто, 2 — есть нарушения (текст уходит в stderr).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

CONNECTIVES = [
    "отсюда следует", "таким образом", "поэтому важно", "стоит отметить",
    "как мы видим", "не забывайте", "следует отметить", "важно понимать",
    "давайте", "рассмотрим",
]

PERSON = [
    r"\bмы\b", r"\bнам\b", r"\bнас\b", r"\bнаш\w*\b",
    r"\bвы\b", r"\bвам\b", r"\bвас\b", r"\bваш\w*\b",
]

def origin_patterns(root: Path | None) -> list[str]:
    """Словарь следов происхождения.

    Хранится локально и в репозиторий не попадает: перечень сам по себе
    сообщает, из какого материала собрана база. Без словаря проверка
    пропускается, остальные остаются в силе.
    """
    if root is None:
        return []
    config = root / "quality" / "style-rules.local.json"
    if not config.exists():
        return []
    try:
        return json.loads(config.read_text(encoding="utf-8")).get("origin_traces", [])
    except (json.JSONDecodeError, ValueError):
        return []

ABSOLUTES = [
    "единственный способ", "только при", "никогда не",
    "во всех случаях", "в любом случае",
]

# Числа, которые встречаются как нумерация и единицы измерения, а не как порог.
NEUTRAL_NUMBERS = {"0", "1", "2", "3", "4", "5", "100"}


def scan(text: str, patterns: list[str], as_regex: bool) -> list[tuple[int, str]]:
    hits = []
    for num, line in enumerate(text.splitlines(), 1):
        low = line.lower()
        for pattern in patterns:
            if re.search(pattern, low) if as_regex else pattern in low:
                hits.append((num, pattern))
    return hits


def numbers_in(text: str) -> set[str]:
    """Пороги и количества из текста. Строки заголовков не учитываются."""
    body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    raw = re.findall(r"\d+(?:[.,]\d+)?", body)
    return {x.replace(",", ".").rstrip(".") for x in raw}


def numbers_in_sources(records: list[dict], filename: str) -> set[str]:
    mine = [r for r in records if r.get("file") == filename]
    blob = " ".join(
        f"{r.get('claim', '')} {r.get('loc', '')} {r.get('note', '')}" for r in mine
    )
    return {x.replace(",", ".").rstrip(".") for x in re.findall(r"\d+(?:[.,]\d+)?", blob)}


def registered_tools(root: Path) -> set[str]:
    server = root / "mcp" / "server.py"
    if not server.exists():
        return set()
    return set(re.findall(r'name\s*=\s*"([a-z_][a-z0-9_]*)"', server.read_text(encoding="utf-8")))


def tools_mentioned(text: str) -> set[str]:
    """Имена вида metrics.classification или metrics_classification в обратных кавычках."""
    found = set()
    for chunk in re.findall(r"`([^`]+)`", text):
        chunk = chunk.strip()
        if re.fullmatch(r"[a-z][a-z0-9_]*[._][a-z0-9_.]+", chunk):
            found.add(chunk)
    return found


def retracted_phrases(root: Path | None) -> list[dict]:
    """Формулировки, снятые предыдущими ревью. Возврат любой из них — регрессия."""
    if root is None:
        return []
    path = root / "reference" / "retracted.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:]
    return text


def is_material(path: Path, root: Path | None) -> bool:
    if path.suffix != ".md" or not path.exists():
        return False
    if root is not None and root not in path.parents:
        return False
    return "reference" in path.parts or "skills" in path.parts


def paths_from_stdin() -> list[str]:
    """Хук передаёт полезную нагрузку JSON на stdin; путь лежит в tool_input."""
    if sys.stdin.isatty():
        return []
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return []
    tool_input = payload.get("tool_input") or {}
    found = [tool_input.get("file_path")]
    for edit in tool_input.get("edits") or []:
        found.append(edit.get("file_path"))
    return [p for p in found if p]


def main() -> int:
    raw_root = os.environ.get("CLAUDE_PLUGIN_ROOT", "")
    root: Path | None = Path(raw_root).resolve() if raw_root and Path(raw_root).exists() else None

    problems: list[str] = []
    touched: set[str] = set()
    base_root: Path | None = root
    targets = sys.argv[1:] or paths_from_stdin()

    for arg in targets:
        path = Path(arg).resolve()
        if not is_material(path, root):
            continue

        base = root if root is not None else _guess_root(path)
        label = str(path.relative_to(base)) if base and base in path.parents else path.name
        body = strip_frontmatter(path.read_text(encoding="utf-8"))
        touched.add(label)
        if base_root is None:
            base_root = base

        for num, pattern in scan(body, CONNECTIVES, as_regex=False):
            problems.append(f"{label}:{num}  FM-12 пояснительная связка: «{pattern}»")
        for num, pattern in scan(body, PERSON, as_regex=True):
            problems.append(f"{label}:{num}  FM-12 первое или второе лицо: {pattern}")
        for num, pattern in scan(body, origin_patterns(base), as_regex=True):
            problems.append(f"{label}:{num}  FM-11 след происхождения: {pattern}")
        for num, pattern in scan(body, ABSOLUTES, as_regex=False):
            problems.append(
                f"{label}:{num}  FM-08 категоричный оборот «{pattern}» — проверить основание"
            )

        known_tools = registered_tools(base) if base else set()
        if known_tools:
            for tool in sorted(tools_mentioned(body)):
                if tool in known_tools:
                    continue
                if tool.replace(".", "_") in known_tools:
                    problems.append(
                        f"{label}  FM-04 имя `{tool}` записано через точку; "
                        f"в mcp/server.py зарегистрировано `{tool.replace('.', '_')}`"
                    )
                else:
                    problems.append(
                        f"{label}  FM-04 инструмент `{tool}` не зарегистрирован в mcp/server.py"
                    )

        # FM-14: возврат формулировки, снятой предыдущим ревью
        low = body.lower()
        for item in retracted_phrases(base):
            phrase = item.get("phrase", "").lower()
            if phrase and phrase in low:
                for num, line in enumerate(body.splitlines(), 1):
                    if phrase in line.lower():
                        problems.append(
                            f"{label}:{num}  FM-14 возврат снятой формулировки «{phrase}»: "
                            f"{item.get('why', 'снята предыдущим ревью')}"
                        )
                        break

        if path.parent.name == "reference":
            sources = path.parent / "sources.jsonl"
            if not sources.exists():
                problems.append(f"{label}  FM-13 отсутствует reference/sources.jsonl")
            else:
                records = [
                    json.loads(line)
                    for line in sources.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                known = numbers_in_sources(records, path.name)
                for value in sorted(numbers_in(body) - known - NEUTRAL_NUMBERS):
                    problems.append(
                        f"{label}  FM-05 число {value} не упомянуто ни в одной записи происхождения"
                    )

    if touched and base_root is not None:
        pending = base_root / ".review-pending"
        known = set(pending.read_text(encoding="utf-8").split()) if pending.exists() else set()
        pending.write_text("\n".join(sorted(known | touched)) + "\n", encoding="utf-8")

    if problems:
        sys.stderr.write(
            "Проверка материала не пройдена. Исправить либо обосновать:\n\n"
            + "\n".join(f"  {p}" for p in problems)
            + "\n\nОписание режимов отказа: quality/failure-modes.md\n"
        )
        return 2
    return 0


def _guess_root(path: Path) -> Path | None:
    for parent in path.parents:
        if (parent / ".claude-plugin" / "plugin.json").exists():
            return parent
    return None


if __name__ == "__main__":
    sys.exit(main())
