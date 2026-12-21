"""Диалог → единицы оценки: разбор плоского списка сообщений на уровни.

Один диалог оценивается на трёх уровнях, и у каждого своя единица:

- macro — диалог целиком (исход, удовлетворённость, тональность, тема). Единица
  здесь — весь список сообщений, отдельная функция не нужна.
- meso — отдельная реплика (релевантность ответа, фактическая корректность,
  обоснованность документами RAG). Единица — `turns()`.
- micro — отдельный шаг агента (вызов инструмента, его аргументы, траектория).
  Единица — `steps()`.

Метрики уровней считаются по разным единицам, а не по одному списку, поэтому
разбор вынесен сюда: метрика получает готовую реплику или шаг, а не разбирает
сырой диалог сама. Функции чистые и без зависимостей.

Форма сообщения — словарь с `role` и `content`; у шагов агента дополнительно
`tool_calls` (список вызовов) или роль `tool` (результат вызова). Системные
сообщения на входе метрик обычно не нужны — отфильтровать вызывающим кодом.
"""

from __future__ import annotations

from typing import Any


Message = dict[str, Any]


def turns(messages: list[Message]) -> list[dict]:
    """meso: реплики. Реплика — ход пользователя и ответы системы до следующего
    хода пользователя. Возвращает записи с индексом, сообщениями реплики и
    выделенными текстами пользователя и последнего ответа ассистента."""
    result: list[dict] = []
    current: list[Message] = []

    def _flush() -> None:
        if not current:
            return
        user = next((m for m in current if _role(m) == "user"), None)
        assistant = next((m for m in reversed(current) if _role(m) == "assistant"), None)
        result.append(
            {
                "turn_index": len(result),
                "messages": list(current),
                "user": (user or {}).get("content"),
                "assistant": (assistant or {}).get("content"),
            }
        )

    for m in messages:
        if _role(m) == "user" and current:
            _flush()
            current = []
        current.append(m)
    _flush()
    return result


def steps(messages: list[Message]) -> list[dict]:
    """micro: шаги агента. Шаг — один вызов инструмента (из `tool_calls`
    ассистента) либо один результат инструмента (роль `tool`). Реплики без
    действий шагов не дают. Индекс шага сквозной по диалогу."""
    result: list[dict] = []
    for pos, m in enumerate(messages):
        role = _role(m)
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or call
            result.append(
                {
                    "step_index": len(result),
                    "message_pos": pos,
                    "kind": "call",
                    "tool": fn.get("name"),
                    "arguments": fn.get("arguments"),
                }
            )
        if role == "tool":
            result.append(
                {
                    "step_index": len(result),
                    "message_pos": pos,
                    "kind": "result",
                    "tool": m.get("name"),
                    "content": m.get("content"),
                }
            )
    return result


def _role(m: Message) -> str:
    return (m.get("role") or "").lower()


if __name__ == "__main__":
    demo = [
        {"role": "system", "content": "ты помощник"},
        {"role": "user", "content": "какая погода в городе?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "weather", "arguments": '{"city": "—"}'}}
        ]},
        {"role": "tool", "name": "weather", "content": "+1"},
        {"role": "assistant", "content": "сейчас около +1"},
        {"role": "user", "content": "спасибо"},
        {"role": "assistant", "content": "пожалуйста"},
    ]
    body = [m for m in demo if _role(m) != "system"]
    print("реплик (meso):", len(turns(body)))
    print("шагов (micro):", len(steps(body)))
