#!/usr/bin/env python3
"""Снимает отметку о необходимости ревью — только при доказательстве, что оно было.

Доказательством считается отчёт в quality/reviews/, который новее
проверяемого файла и в котором каждая находка получила исход. Без отчёта
отметка не снимается: иначе гейт обходится одной командой.

Использование:
  mark_reviewed.py <файл> ...   снять отметку с перечисленных
  mark_reviewed.py --all        снять со всех, у которых есть разобранный отчёт
  mark_reviewed.py --status     показать долг и состояние отчётов
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

FINDING = re.compile(
    r"^\s*\[(?:выдумано|искажено|потеряно|без источника|противоречие"
    r"|ложная уверенность|устарело)\]",
    re.M,
)
OUTCOME = re.compile(r"^\s*(?:ИСХОД|Исход):", re.M)


def root() -> Path:
    raw = os.environ.get("CLAUDE_PLUGIN_ROOT", "")
    if raw and Path(raw).exists():
        return Path(raw).resolve()
    return Path(__file__).resolve().parent.parent


def report_for(base: Path, rel: str) -> Path | None:
    """Самый свежий отчёт ревью по файлу материала."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", rel).strip("-").lower()
    reviews = base / "quality" / "reviews"
    if not reviews.exists():
        return None
    matches = sorted(reviews.glob(f"{slug}*.md"), key=lambda p: p.stat().st_mtime)
    return matches[-1] if matches else None


def triage_complete(report: Path) -> tuple[bool, str]:
    """Отчёт разобран, когда у каждой находки записан исход."""
    text = report.read_text(encoding="utf-8")
    findings = len(FINDING.findall(text))
    outcomes = len(OUTCOME.findall(text))
    if findings == 0:
        return True, "находок нет"
    if outcomes < findings:
        return False, f"находок {findings}, разобрано {outcomes}"
    return True, f"находок {findings}, все разобраны"


def check(base: Path, rel: str) -> tuple[bool, str]:
    report = report_for(base, rel)
    if report is None:
        return False, "отчёта ревью нет"
    material = base / rel
    if material.exists() and report.stat().st_mtime < material.stat().st_mtime:
        return False, f"отчёт {report.name} старше файла: материал правился после ревью"
    return triage_complete(report)


def main() -> int:
    base = root()
    pending = base / ".review-pending"
    args = sys.argv[1:]

    if not pending.exists():
        print("долга по ревью нет")
        return 0
    files = [f for f in pending.read_text(encoding="utf-8").split() if f]

    if "--status" in args:
        for rel in files:
            ok, note = check(base, rel)
            print(f"  {'готов  ' if ok else 'НЕ ГОТОВ'}  {rel} — {note}")
        return 0

    targets = files if "--all" in args else [a for a in args if a in files]
    if not targets:
        print("нечего снимать: укажите файл из долга либо --all")
        return 1

    cleared: list[tuple[str, str]] = []
    blocked: list[tuple[str, str]] = []
    for rel in targets:
        ok, note = check(base, rel)
        (cleared if ok else blocked).append((rel, note))

    for rel, _ in cleared:
        files.remove(rel)
    if files:
        pending.write_text("\n".join(files) + "\n", encoding="utf-8")
    elif pending.exists():
        pending.unlink()

    for rel, note in cleared:
        print(f"  снято   {rel} — {note}")
    for rel, note in blocked:
        print(f"  ОТКАЗ   {rel} — {note}", file=sys.stderr)

    return 2 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
