#!/usr/bin/env python3
"""Привязка записей о происхождении к местам в источнике — механически.

Дополняет scripts/cite.py: cite.py отвечает на вопрос «где сказано вот это»
по образцу, этот скрипт проходит по всем записям reference/sources.jsonl для
одного файла материала и для каждой печатает место в источнике.

Оценка окна строк источника — сумма IDF совпавших значимых слов утверждения,
нормированная на вес слов утверждения. Неоднозначность снимается соседними
записями того же источника: из близких по оценке кандидатов выбирается
ближайший к медиане соседей. Остаток печатается как требующий решения —
такие записи привязываются вручную через cite.py.

Закрывает FM-24: таймкод-диапазон, у которого из источника взято только
начало, а конец домыслен. Место записывается одной точкой входа, не отрезком.

Использование:
  anchor.py <sources.jsonl> <каталог-источников> <имя-файла-материала> <куда-писать>

Источники в каталоге: расшифровки со строками вида `[   123.4] текст` и
постраничная выгрузка презентации со строками вида `[p07] текст`.
"""
import json, math, re, sys, unicodedata
from pathlib import Path
from statistics import median

LINE = re.compile(r"^\[\s*([0-9.]+)\]\s*(.*)$")
PAGE = re.compile(r"^\[p(\d+)\]\s*(.*)$")
STOP = set("""этот такой который когда если чтобы потому через после перед между
более менее очень просто только также либо есть быть была были было будет может
можно нужно надо даже пока уже чаще часто всего всех себя своих свою свой
назван названо названы называется источник источника источники оговоркой
данные данных система системы системе""".split())

def toks(t):
    t = unicodedata.normalize("NFKD", t.lower())
    return [w[:5] for w in re.findall(r"[а-яёa-z0-9]+", t) if len(w) >= 4 and w not in STOP]

def load(p):
    out = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        m = LINE.match(raw)
        if m:
            s = float(m.group(1)); out.append((int(s), f"{int(s)//60}:{int(s)%60:02d}", m.group(2))); continue
        m = PAGE.match(raw)
        if m:
            n = int(m.group(1)); out.append((n * 60, f"слайд {n}", m.group(2)))
    return out

class Source:
    def __init__(self, path):
        self.lines = load(path)
        df = {}
        for _, _, txt in self.lines:
            for w in set(toks(txt)):
                df[w] = df.get(w, 0) + 1
        n = max(len(self.lines), 1)
        self.idf = {w: math.log(n / c) for w, c in df.items()}
        self.default = math.log(n)

    def rank(self, claim, window=4):
        want = set(toks(claim))
        total = sum(self.idf.get(w, self.default) for w in want) or 1.0
        res = []
        for i in range(len(self.lines)):
            have = set()
            for j in range(i, min(i + window, len(self.lines))):
                have |= set(toks(self.lines[j][2]))
            hit = sum(self.idf.get(w, 0.0) for w in (want & have))
            res.append((hit / total, self.lines[i][0], self.lines[i][1]))
        res.sort(key=lambda x: -x[0])
        return res

SLIDES = re.compile(r"lecture(\d+)\.pdf$", re.I)


def source_name(src: str) -> str:
    """Имя файла в каталоге источников для значения поля src.

    Презентация лежит в каталоге постраничной выгрузкой, её имя выводится из
    имени PDF, а не задаётся списком: иначе каждая новая тема требует правки
    скрипта.
    """
    base = src.split("/")[-1]
    m = SLIDES.match(base)
    return f"lecture{int(m.group(1))}_slides_paged.txt" if m else base

def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__, file=sys.stderr)
        return 1
    records, srcdir, target = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    sources, items = {}, []
    for raw in records.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        r = json.loads(raw)
        if r.get("file") != target or r.get("src") == "собственное":
            continue
        name = source_name(r["src"])
        if name not in sources:
            sources[name] = Source(srcdir / name)
        items.append((r, name, sources[name].rank(r["claim"])))

    # первый проход: лучший кандидат
    pos = [res[0][1] for _, _, res in items]
    final = []
    for k, (r, name, res) in enumerate(items):
        same = [pos[j] for j in range(max(0, k - 3), min(len(items), k + 4))
                if j != k and items[j][1] == name]
        near = [x for x in res if x[0] > res[0][0] - 0.10]
        if same and len(near) > 1:
            m = median(same)
            near.sort(key=lambda x: (abs(x[1] - m), -x[0]))
        best = near[0]
        rival = next((x for x in res if abs(x[1] - best[1]) > 90 and x[0] > best[0] - 0.05), None)
        final.append({"claim": r["claim"], "src": r["src"], "was": r["loc"], "now": best[2],
                      "conf": round(best[0], 2), "rival": rival[2] if rival else None,
                      "top3": [f"{x[2]} ({x[0]:.2f})" for x in res[:3]]})
    out = Path(sys.argv[4])
    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final) + "\n", encoding="utf-8")
    flagged = [x for x in final if x["conf"] < 0.30 or x["rival"]]
    print("записей:", len(final), "| требует решения:", len(flagged))
    return 0

if __name__ == "__main__":
    sys.exit(main())
