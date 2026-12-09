"""Коннектор к системе под оценкой.

Единственное место, которое знает протокол конкретной системы. Нормализует ответ
в общую форму `Response`, чтобы остальной прогон не зависел от формата системы.

Отделяет сбой стенда от отказа системы — это разные вещи при расчёте метрик:

- `StandError` — сеть, таймаут, 5xx шлюза, исчерпанная квота ключа. Относится к
  стенду оценки, подлежит повтору и исключается из расчёта с пометкой.
- штатный ответ с ошибкой самой системы (например, система вернула отказ или
  пустой ответ) — это результат, он входит в оценку и повтору не подлежит.

Правка под свою систему: метод `_call` и разбор ответа в `query`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx


class StandError(RuntimeError):
    """Сбой стенда оценки, а не системы. Подлежит повтору, в расчёт не входит."""


@dataclass
class Response:
    answer: str
    contexts: list[str] = field(default_factory=list)  # документы RAG, если есть
    tools_used: list[str] = field(default_factory=list)  # шаги агента, если есть
    raw: dict = field(default_factory=dict)  # полный ответ для разбора трейса
    latency_s: float = 0.0


class Connector:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_attempts: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts  # повтор только для StandError

    def query(self, text: str, session_id: str | None = None, **extra) -> Response:
        started = time.monotonic()
        data = self._call_with_retry(text, session_id, extra)
        # Разбор под свою систему. Ниже — типовая форма: ответ плюс, если есть,
        # извлечённые контексты и список вызванных инструментов.
        return Response(
            answer=str(data.get("answer") or data.get("output") or ""),
            contexts=list(data.get("contexts") or []),
            tools_used=list(data.get("tools_used") or data.get("tools_called") or []),
            raw=data,
            latency_s=time.monotonic() - started,
        )

    def _call_with_retry(self, text: str, session_id: str | None, extra: dict) -> dict:
        last: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self._call(text, session_id, extra)
            except StandError as exc:
                last = exc
                if attempt < self.max_attempts:
                    time.sleep(min(2 ** attempt, 10))
        raise StandError(f"стенд не ответил за {self.max_attempts} попыток: {last}")

    def _call(self, text: str, session_id: str | None, extra: dict) -> dict:
        headers = {}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        if session_id:
            headers["X-Session-Id"] = session_id
        try:
            resp = httpx.post(
                f"{self.base_url}/ask",
                json={"input": text, **extra},
                headers=headers,
                timeout=self.timeout_s,
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise StandError(f"сеть/таймаут: {exc}") from exc
        if resp.status_code >= 500 or resp.status_code in (401, 403, 429):
            raise StandError(f"ответ стенда {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        return resp.json()
