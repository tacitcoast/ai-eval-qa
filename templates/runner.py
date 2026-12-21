"""Двухстадийный прогон оценки.

Две стадии разделены и состояние ведётся на элемент, а не единым циклом:

1. Сбор — запрос к системе через коннектор, сырой ответ пишется в состояние.
2. Оценка — чтение состояния, расчёт метрик по собранным ответам.

Разделение нужно, чтобы падение на середине не теряло собранное: повторный
запуск продолжает с того места, где остановился (у кого уже есть ответ —
пропускается). У каждой стадии свои параметры (число параллельных задач, таймаут,
предел повторов) и своё состояние на пример (что посчитано, что упало, сколько
раз повторялось).

Лимиты стадий независимы и защищают зависимость, а не наоборот: число
параллельных задач стадии ограничивает нагрузку на то, к чему стадия ходит
(оцениваемая система, ASR, судья), и подбирается под запас этой зависимости, а не
под мощность стенда. Предел повторов стадии (`max_attempts`) — это другое, чем
низкоуровневые HTTP-повторы внутри коннектора: они перемножаются, и под нагрузкой
`таймаут × повторы` усиливает отказы, поэтому задаются порознь.

Сбой стенда (StandError) повторяется до `max_attempts` и, пока не исчерпан,
исключается из расчёта с пометкой. Отказ самой системы — это результат, он входит
в оценку.

Агрегат не возвращается без разбора: детерминированные метрики считаются
MCP-инструментами сервера `ai-eval-qa`, которые отдают метрику вместе с
идентификаторами примеров в каждой корзине. Порог берётся из `metrics.yaml` и
фиксируется до прогона.

Прогон недетерминированной системы повторяется: сравнение с порогом ведётся по
результату нескольких прогонов, а не одного.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from connector import Connector, StandError
from dataset import Example, load


class State:
    """Состояние на пример в JSONL: одна строка — один пример, перезапись на месте.
    Хранит, что собрано, что оценено, что упало и сколько раз повторялось."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.rows: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rows[r["id"]] = r

    def get(self, ex_id: str) -> dict:
        return self.rows.setdefault(ex_id, {"id": ex_id})

    def flush(self) -> None:
        with self.path.open("w", encoding="utf-8") as f:
            for r in self.rows.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pending(examples: list[Example], state: State, max_attempts: int = 3) -> list[Example]:
    """Что ещё предстоит собрать: нет ответа и не исчерпан предел попыток.
    Возврат пустого списка означает, что стадия сбора завершена."""
    todo = []
    for ex in examples:
        row = state.get(ex.id)
        if row.get("answer") is not None:
            continue
        if row.get("attempts", 0) >= max_attempts:
            continue
        todo.append(ex)
    return todo


def collect(
    examples: list[Example],
    conn: Connector,
    state: State,
    max_attempts: int = 3,
) -> None:
    """Стадия 1. Пропускает примеры с собранным ответом и исчерпавшие попытки.

    `max_attempts` — предел попыток стадии на пример (копится между запусками в
    поле `attempts`), отдельно от HTTP-повторов коннектора. Пример, исчерпавший
    попытки, остаётся исключённым по сбою стенда и больше не берётся.

    Для параллельного сбора обернуть тело цикла семафором с лимитом под запас
    оцениваемой системы (здесь цикл последовательный, чтобы заготовка не тянула
    зависимостей)."""
    for ex in pending(examples, state, max_attempts):
        row = state.get(ex.id)
        row["attempts"] = row.get("attempts", 0) + 1
        try:
            resp = conn.query(ex.input, session_id=str(uuid.uuid4()))
            row.update(
                input=ex.input,
                expected=ex.expected,
                label=ex.label,
                answer=resp.answer,
                contexts=resp.contexts,
                tools_used=resp.tools_used,
                latency_s=resp.latency_s,
                stand_error=None,
            )
        except StandError as exc:
            # Сбой стенда: помечается, из расчёта исключается. Повтор — на
            # следующем запуске, пока не исчерпан max_attempts (пример просто
            # не получает поле answer).
            row["stand_error"] = str(exc)
        state.flush()


def score(state: State, metrics_cfg: dict) -> dict:
    """Стадия 2. Готовит материал для метрик и зовёт расчёт.

    Детерминированные метрики здесь делегируются MCP-инструментам сервера
    `ai-eval-qa` (их вызывает помощник), смысловые — судье из `judge.py`.
    Функция собирает выровненные списки и список исключённых примеров.
    """
    scored = [r for r in state.rows.values() if r.get("answer") is not None]
    excluded = [r["id"] for r in state.rows.values() if r.get("stand_error")]

    ids = [r["id"] for r in scored]
    answers = [r["answer"] for r in scored]
    expected = [r.get("expected") for r in scored]

    material = {
        "ids": ids,
        "answers": answers,
        "expected": expected,
        "excluded_stand_errors": excluded,
        "metrics": metrics_cfg.get("metrics", []),
        "thresholds": metrics_cfg.get("thresholds", {}),
    }
    if excluded:
        print(f"[runner] исключено по сбою стенда: {len(excluded)} примеров {excluded}")
    return material


def load_metrics(path: str | Path = "metrics.yaml") -> dict:
    """Минимальный разбор YAML-конфига без внешней зависимости для простых файлов.
    Для вложенных конфигов подключить PyYAML."""
    try:
        import yaml  # type: ignore

        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except ModuleNotFoundError:
        raise SystemExit("нужен PyYAML: pip install pyyaml (или задать metrics_cfg вручную)")


if __name__ == "__main__":
    import sys

    data = load(sys.argv[1])
    conn = Connector(base_url=sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000")
    st = State("run_state.jsonl")
    collect(data, conn, st)
    material = score(st, load_metrics())
    print(json.dumps(material, ensure_ascii=False, indent=1)[:2000])
