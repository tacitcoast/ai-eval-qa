"""Судья на языковой модели со строгим JSON по схеме.

Правила, которые заготовка держит с самого начала:

- Промпт — данные, а не код: берётся из файла в `prompts/`, подстановка через
  `str.format`. Набор критериев меняется правкой файла, а не кода.
- Ответ судьи — строгий JSON по схеме, не свободный текст. «7/10, потому что…»
  строкой непарсибельно и не агрегируется. Ответ не по схеме — ошибка примера с
  понятным сообщением, а не молчаливый пропуск и не оценка по умолчанию.
- Pointwise и pairwise — разные вызовы с разными промптами: оценка одного ответа
  по шкале и сравнение двух ответов не взаимозаменяемы.
- Токены и стоимость считаются с первого прогона: судья на каждом примере — это
  деньги.
- Голосование судьи (`n_votes`) снижает дисперсию самого судьи, отдельно от
  повторов оцениваемой системы: несколько прогонов одного промпта при
  температуре выше нуля, затем агрегация (большинство для категориальных полей,
  среднее для числовых) и доля согласия голосов. При температуре ноль прогоны
  совпадают — голосование смысла не имеет.

Модель вызывается через OpenAI-совместимый прокси. Версия модели фиксируется в
отчёте: поставщик обновляет модель без согласования, и оценка смещается.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import httpx


class JudgeError(RuntimeError):
    """Ответ судьи не по схеме. Чинится промптом или схемой, не игнорируется."""


# Ориентир цены за 1К токенов; выставить под свою модель и прокси. У рассуждающих
# моделей скрытые токены рассуждения часто тарифицируются отдельно — отдельная
# ставка `reasoning`.
PRICE_PER_1K = {"input": 0.0, "output": 0.0, "reasoning": 0.0}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    calls: int = 0

    @property
    def cost(self) -> float:
        return (
            self.input_tokens / 1000 * PRICE_PER_1K["input"]
            + self.output_tokens / 1000 * PRICE_PER_1K["output"]
            + self.reasoning_tokens / 1000 * PRICE_PER_1K["reasoning"]
        )


@dataclass
class Judge:
    base_url: str
    api_key: str
    model: str
    prompts_dir: str = "prompts"
    temperature: float = 0.0
    usage: Usage = field(default_factory=Usage)

    def score(
        self,
        prompt_name: str,
        required_keys: list[str],
        *,
        n_votes: int = 1,
        temperature: float | None = None,
        **fields,
    ) -> dict:
        """Pointwise: оценка одного ответа. `required_keys` — поля, которые ответ
        судьи обязан содержать (напр. `verdict`, `score`, `reason`).

        `n_votes > 1` прогоняет промпт несколько раз и агрегирует: результат под
        теми же ключами плюс `_n_votes` и `_agreement` (доля согласия на поле).
        Для разброса голосов нужна температура выше нуля."""
        template = self._load(prompt_name)
        prompt = template.format(**fields)
        votes = [
            self._parse(self._complete(prompt, temperature), required_keys)
            for _ in range(max(1, n_votes))
        ]
        if len(votes) == 1:
            return votes[0]
        return self._aggregate(votes, required_keys)

    def compare(
        self,
        prompt_name: str,
        required_keys: list[str],
        *,
        n_votes: int = 1,
        temperature: float | None = None,
        **fields,
    ) -> dict:
        """Pairwise: сравнение двух ответов (`answer_a`, `answer_b`). Отдельный
        промпт и отдельная агрегация — «стало лучше или хуже» надёжнее pairwise."""
        return self.score(
            prompt_name, required_keys, n_votes=n_votes, temperature=temperature, **fields
        )

    @staticmethod
    def _aggregate(votes: list[dict], required_keys: list[str]) -> dict:
        """Сводит голоса: число — среднее, прочее — большинство. На каждое поле —
        доля согласия (для числовых — доля голосов, совпавших с модой значения)."""
        from collections import Counter
        from statistics import mean

        out: dict = {}
        agreement: dict = {}
        n = len(votes)
        for key in required_keys:
            values = [v.get(key) for v in votes]
            numeric = [x for x in values if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if len(numeric) == n and n:
                out[key] = mean(numeric)
                top = Counter(numeric).most_common(1)[0][1]
                agreement[key] = top / n
            else:
                counts = Counter(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in values)
                winner, top = counts.most_common(1)[0]
                out[key] = json.loads(winner)
                agreement[key] = top / n
        out["_n_votes"] = n
        out["_agreement"] = agreement
        return out

    def _load(self, name: str) -> str:
        path = Path(self.prompts_dir) / name
        if not path.exists() and not name.endswith((".md", ".txt", ".j2")):
            path = Path(self.prompts_dir) / f"{name}.md"
        return path.read_text(encoding="utf-8")

    def _complete(self, prompt: str, temperature: float | None = None) -> str:
        temp = self.temperature if temperature is None else temperature
        try:
            resp = httpx.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temp,
                    "response_format": {"type": "json_object"},
                },
                timeout=60.0,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise JudgeError(f"судья недоступен: {exc}") from exc
        body = resp.json()
        usage = body.get("usage", {})
        prompt = usage.get("prompt_tokens", 0)
        completion = usage.get("completion_tokens", 0)
        total = usage.get("total_tokens", 0)
        # Токены рассуждения: если поставщик отдаёт их явно — берём оттуда; иначе
        # считаем как остаток (total − prompt − completion), который у рассуждающих
        # моделей положителен. Если провайдер уже включил рассуждение в completion,
        # остаток равен нулю — двойного счёта нет.
        details = usage.get("completion_tokens_details") or {}
        reasoning = details.get("reasoning_tokens")
        if reasoning is None:
            reasoning = max(0, total - prompt - completion) if total else 0
        self.usage.input_tokens += prompt
        self.usage.output_tokens += completion
        self.usage.reasoning_tokens += reasoning
        self.usage.calls += 1
        return body["choices"][0]["message"]["content"]

    @staticmethod
    def _parse(content: str, required_keys: list[str]) -> dict:
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            raise JudgeError(f"ответ судьи не JSON: {exc}: {content[:200]}") from exc
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise JudgeError(f"в ответе судьи нет полей {missing}: {data}")
        return data
