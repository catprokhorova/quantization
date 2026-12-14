# Практикум, часть 2: калибровка и оценка деградации качества

- посчитать перплексию F16 и квантов при одинаковых условиях и вычислить деградацию в процентах;
- построить таблицу и график «размер файла и качество»;
- построить матрицу важности (imatrix) и сравнить кванты с калибровкой и без неё;
- познакомиться с KL-дивергенцией как более чувствительной метрикой;
- сделать вывод, какой квант выбрать под свою задачу.

---

## Что нужно из части 1

Проверьте, что всё на месте (команды выполняются из `~/quant-lab`):

```bash
ls gguf/*.gguf
ls llama.cpp/build/bin | grep -E "llama-(perplexity|quantize|imatrix|cli|completion)"
source .venv/bin/activate        # окружение с datasets, matplotlib, pandas
```

Должны быть:

- `gguf/qwen2.5-1.5b-f16.gguf` (эталон) и кванты `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `Q4_0`, `Q3_K_M`, `Q2_K`;
- бинарники `llama-perplexity`, `llama-quantize`, `llama-imatrix`, `llama-completion`;
- каталоги `data/` и `results/`.

Если чего-то не хватает, вернитесь к [части 1](practice_1_quantization_llamacpp.md).

---

## Шаг 1: тексты для теста и калибровки

Нам нужны **два разных** набора текста.

| Набор | Для чего | Правило |
|---|---|---|
| **Тестовый** | считаем перплексию | фиксированный, один и тот же для всех квантов |
| **Калибровочный** | строим матрицу важности (imatrix) | **не должен пересекаться с тестовым** |

### 1.1 Тестовый набор: WikiText-2

Стандартный выбор в llama.cpp. Из каталога `llama.cpp`:

```bash
cd llama.cpp
./scripts/get-wikitext-2.sh
cd ..
mv llama.cpp/wikitext-2-raw data/
ls data/wikitext-2-raw        # wiki.test.raw  wiki.train.raw  wiki.valid.raw
```

Если скрипт недоступен, получим те же данные через `datasets`:

```bash
python - <<'EOF'
from datasets import load_dataset
from pathlib import Path

out = Path("data/wikitext-2-raw"); out.mkdir(parents=True, exist_ok=True)
for split, name in [("test", "wiki.test.raw"), ("train", "wiki.train.raw")]:
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    (out / name).write_text("".join(ds["text"]), encoding="utf-8")
    print(name, "готов")
EOF
```

### 1.2 Калибровочный набор

Для демонстрации возьмём **train**-часть WikiText-2 (не test!). Для реальной задачи берите тексты, похожие на ваши запросы.

```bash
head -c 2000000 data/wikitext-2-raw/wiki.train.raw > data/calib.txt
wc -c data/calib.txt
```

> **Русский язык и другие домены.** Если модель будет работать с русскими текстами или с кодом, добавьте их в калибровочный набор. Матрица важности, построенная только на английской википедии, оптимизирует кванты именно под неё. Сам перплексионный тест при этом лучше оставлять тем же, чтобы цифры были сопоставимы.

---

## Шаг 2: измерение перплексии

### 2.1 Эталон: F16

```bash
./llama.cpp/build/bin/llama-perplexity \
    -m gguf/qwen2.5-1.5b-f16.gguf \
    -f data/wikitext-2-raw/wiki.test.raw \
    -c 512 #--chunks 50
```

Основные параметры:

| Параметр | Значение |
|---|---|
| `-m` | модель GGUF |
| `-f` | текстовый файл для оценки |
| `-c 512` | длина контекстного окна; **одинаковая для всех замеров** |
| `-ngl 99` | выгрузить слои на GPU (сильно ускоряет) |
| `--chunks N` | посчитать только первые N блоков (быстрый прогон) |
| `-t N` | число потоков CPU |

Во время работы печатается бегущая оценка по блокам, а в конце:

```
Final estimate: PPL = 9.1234 +/- 0.0567
```

Это и есть искомое число (значение здесь для примера). Число после `+/-` показывает погрешность оценки.

> **Быстрый прогон.** Полный тест WikiText-2 на CPU может занять десятки минут. Для отладки добавьте `--chunks 50`. Помните: **все модели нужно сравнивать при одинаковых `-c` и `--chunks`**.

### 2.2 Все кванты вручную

```bash
for T in f16 Q8_0 Q6_K Q5_K_M Q4_K_M Q4_0 Q3_K_M Q2_K; do
  echo "=== $T ==="
  ./llama.cpp/build/bin/llama-perplexity \
      -m gguf/qwen2.5-1.5b-$T.gguf \
      -f data/wikitext-2-raw/wiki.test.raw \
      -c 512 --chunks 50 2>&1 | tee results/ppl-$T.log | grep "Final estimate"
done
```

### 2.3 Автоматический прогон: Python-скрипт

Ручной цикл неудобен, если нужна таблица, дельты и график. Сохраните скрипт как `sweep.py` в каталоге `~/quant-lab`:

```python
#!/usr/bin/env python3
"""
Сравнение квантов GGUF по перплексии.

Для каждого типа кванта: квантует F16 (если файла ещё нет), считает perplexity,
вычисляет рост PPL относительно F16 и размер файла. Результат: CSV + график.

Пример:
    python sweep.py --types Q8_0 Q6_K Q5_K_M Q4_K_M Q3_K_M Q2_K --ngl 99
    python sweep.py --types Q4_K_M IQ3_M IQ2_XS --imatrix gguf/imatrix.gguf
"""
import argparse
import csv
import re
import subprocess
from pathlib import Path

# Типы, которые llama-quantize не принимает без матрицы важности
REQUIRE_IMATRIX = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "Q2_K_S"}

PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")


def run(cmd, log_path=None):
    """Запускает команду, возвращает объединённый вывод; при ошибке завершает скрипт."""
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    if log_path:
        Path(log_path).write_text(out, encoding="utf-8")
    if proc.returncode != 0:
        raise SystemExit(f"Команда завершилась с ошибкой ({proc.returncode}):\n{out[-3000:]}")
    return out


def measure_ppl(bin_dir, model, text, ctx, ngl, chunks, log_path):
    cmd = [bin_dir / "llama-perplexity", "-m", model, "-f", text, "-c", ctx]
    if ngl:
        cmd += ["-ngl", ngl]
    if chunks:
        cmd += ["--chunks", chunks]
    out = run(cmd, log_path)
    m = PPL_RE.search(out)
    if not m:
        raise SystemExit(f"Не нашёл 'Final estimate' в выводе, смотрите лог: {log_path}")
    return float(m.group(1)), float(m.group(2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-dir", default="llama.cpp", help="каталог с llama.cpp (внутри build/bin)")
    ap.add_argument("--f16", default="gguf/qwen2.5-1.5b-f16.gguf", help="эталонный GGUF в F16")
    ap.add_argument("--text", default="data/wikitext-2-raw/wiki.test.raw", help="тестовый текст")
    ap.add_argument("--types", nargs="+", default=["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"])
    ap.add_argument("--imatrix", default=None, help="файл матрицы важности (если задан, кванты строятся с ним)")
    ap.add_argument("--ctx", type=int, default=512, help="длина контекста для perplexity")
    ap.add_argument("--ngl", type=int, default=0, help="число слоёв на GPU (0 = CPU)")
    ap.add_argument("--chunks", type=int, default=0, help="ограничить число блоков (0 = весь текст)")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    bin_dir = Path(args.llama_dir) / "build" / "bin"
    f16 = Path(args.f16)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    stem = f16.name.replace("-f16.gguf", "")
    suffix = "-imx" if args.imatrix else ""

    rows = []

    # 1. эталон F16
    ppl, err = measure_ppl(bin_dir, f16, args.text, args.ctx, args.ngl, args.chunks, out_dir / "ppl-F16.log")
    base_ppl = ppl
    rows.append({"type": "F16", "size_gib": f16.stat().st_size / 2**30, "ppl": ppl, "err": err, "delta_pct": 0.0})
    print(f"F16: PPL = {ppl:.4f} ± {err:.4f}")

    # 2. кванты
    for t in args.types:
        if t in REQUIRE_IMATRIX and not args.imatrix:
            print(f"[пропуск] {t}: этому типу нужна матрица важности (--imatrix)")
            continue
        qfile = f16.parent / f"{stem}-{t}{suffix}.gguf"
        if not qfile.exists():
            cmd = [bin_dir / "llama-quantize"]
            if args.imatrix:
                cmd += ["--imatrix", args.imatrix]
            cmd += [f16, qfile, t]
            run(cmd, out_dir / f"quantize-{t}{suffix}.log")
        ppl, err = measure_ppl(bin_dir, qfile, args.text, args.ctx, args.ngl, args.chunks,
                               out_dir / f"ppl-{t}{suffix}.log")
        rows.append({
            "type": t + suffix,
            "size_gib": qfile.stat().st_size / 2**30,
            "ppl": ppl,
            "err": err,
            "delta_pct": (ppl / base_ppl - 1) * 100,
        })
        print(f"{t}{suffix}: PPL = {ppl:.4f} ± {err:.4f} (+{rows[-1]['delta_pct']:.2f}%)")

    # 3. CSV
    csv_path = out_dir / f"ppl_results{suffix}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["type", "size_gib", "ppl", "err", "delta_pct"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nТаблица сохранена: {csv_path}")

    # 4. сводка в консоль
    print(f"\n{'Тип':<14}{'Размер, ГиБ':>12}{'PPL':>10}{'±':>8}{'Δ к F16, %':>12}")
    for r in rows:
        print(f"{r['type']:<14}{r['size_gib']:>12.2f}{r['ppl']:>10.4f}{r['err']:>8.4f}{r['delta_pct']:>12.2f}")

    # 5. график
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        q = [r for r in rows if r["type"] != "F16"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].bar([r["type"] for r in q], [r["delta_pct"] for r in q], color="#3F299A")
        ax[0].set_title("Рост перплексии относительно F16, %")
        ax[0].tick_params(axis="x", rotation=45)
        ax[1].scatter([r["size_gib"] for r in rows], [r["ppl"] for r in rows], color="#3F299A")
        for r in rows:
            ax[1].annotate(r["type"], (r["size_gib"], r["ppl"]), textcoords="offset points", xytext=(5, 5))
        ax[1].set_xlabel("Размер файла, ГиБ")
        ax[1].set_ylabel("PPL")
        ax[1].set_title("Размер и качество")
        fig.tight_layout()
        png = out_dir / f"ppl_plot{suffix}.png"
        fig.savefig(png, dpi=150)
        print(f"График сохранён: {png}")
    except ImportError:
        print("matplotlib не установлен, график пропущен")


if __name__ == "__main__":
    main()
```

Запуск (для GPU добавьте `--ngl 99`; для быстрой проверки `--chunks 50`):

```bash
python sweep.py --types Q8_0 Q6_K Q5_K_M Q4_K_M Q4_0 Q3_K_M Q2_K
```

На выходе: `results/ppl_results.csv`, `results/ppl_plot.png` и логи каждого прогона.

### 2.4 Как читать результат

Таблица будет иметь такой вид (числа показывают формат, у вас они будут другими):

| Тип | Размер, ГиБ | PPL | Δ к F16, % |
|---|---|---|---|
| F16 | … | … | 0 |
| Q8_0 | … | … | ≈ 0 |
| Q4_K_M | … | … | < 1–2 |
| Q2_K | … | … | заметный рост |

Ориентиры:

- **Q8_0, Q6_K** практически совпадают с F16;
- **Q5_K_M, Q4_K_M**: потери малы, обычно это лучший баланс размера и качества;
- **Q4_0** хуже `Q4_K_M` при сопоставимом размере: сравните сами;
- **Q3 и особенно Q2** дают быстро растущую деградацию;
- чем **меньше модель**, тем сильнее она страдает от квантования (у 1,5B падение заметнее, чем у 8B или 70B).

Обратите внимание на колонку `±`: если разница между двумя квантами меньше погрешности, различия статистически неразличимы.

---

## Шаг 3: калибровка (importance matrix) для низких разрядностей

На 4-bit калибровка почти не нужна. На 3-bit и ниже она заметно помогает, а для типов `IQ1_*`, `IQ2_*` и `Q2_K_S` **обязательна**.

### 3.1 Считаем матрицу важности

Прогоняем калибровочный текст через **F16-модель** и собираем статистику по активациям:

```bash
./llama.cpp/build/bin/llama-imatrix \
    -m gguf/qwen2.5-1.5b-f16.gguf \
    -f data/calib.txt \
    -o gguf/imatrix.gguf \
    -ngl 99
```

- Без GPU уберите `-ngl 99`; расчёт займёт заметно больше времени.
- Для быстрого эксперимента ограничьте объём: `--chunks 100`.
- В старых сборках llama.cpp матрица сохранялась в `.dat`, а в новых по умолчанию `.gguf`. Используйте то расширение, которое поддерживает ваша версия.

### 3.2 Квантуем с imatrix

```bash
Q=./llama.cpp/build/bin/llama-quantize
F16=gguf/qwen2.5-1.5b-f16.gguf

$Q --imatrix gguf/imatrix.gguf $F16 gguf/qwen2.5-1.5b-Q4_K_M-imx.gguf Q4_K_M
$Q --imatrix gguf/imatrix.gguf $F16 gguf/qwen2.5-1.5b-Q3_K_M-imx.gguf Q3_K_M
$Q --imatrix gguf/imatrix.gguf $F16 gguf/qwen2.5-1.5b-Q2_K-imx.gguf   Q2_K
$Q --imatrix gguf/imatrix.gguf $F16 gguf/qwen2.5-1.5b-IQ3_M-imx.gguf  IQ3_M
$Q --imatrix gguf/imatrix.gguf $F16 gguf/qwen2.5-1.5b-IQ2_XS-imx.gguf IQ2_XS
```

Без `--imatrix` типы вроде `IQ2_XS` просто не запустятся, и llama-quantize напишет, что для них нужна матрица важности.

### 3.3 Замеряем и сравниваем «до» и «после»

Тот же скрипт, но с матрицей. Файлы получат суффикс `-imx`, результаты лягут в отдельный CSV:

```bash
python sweep.py --types Q4_K_M Q3_K_M Q2_K IQ3_M IQ2_XS --imatrix gguf/imatrix.gguf
```

Сравните `results/ppl_results.csv` (без imatrix) и `results/ppl_results-imx.csv` (с imatrix) для одинаковых типов. Что ожидать:

- у 4-bit разница небольшая;
- у `Q3_K_M` и `Q2_K` imatrix заметно снижает потерю качества;
- `IQ*`-типы при низком битрейте существенно лучше обычных `Q2_K` того же размера, но только вместе с калибровкой.

---

## Шаг 4 (расширенный): KL-дивергенция

Перплексия показывает качество «в среднем» и не всегда ловит различия между двумя близкими квантами. KL-дивергенция сравнивает **распределения вероятностей** квантованной модели и F16 токен за токеном.

### 4.1 Записываем эталонные логиты F16

```bash
./llama.cpp/build/bin/llama-perplexity \
    -m gguf/qwen2.5-1.5b-f16.gguf \
    -f data/wikitext-2-raw/wiki.test.raw \
    -c 512 --chunks 20 \
    --kl-divergence-base results/f16.kld
```

> **Осторожно с местом на диске.** Файл логитов очень большой: он растёт с числом токенов и размером словаря (у моделей с большим словарём, как у Qwen, он тяжелее, чем у Llama 2). Поэтому здесь мы ограничиваем прогон `--chunks 20` и проверяем `df -h` перед запуском. Для 7–8B моделей на полном тесте файл исчисляется десятками гигабайт.

### 4.2 Сравниваем квант с эталоном

```bash
./llama.cpp/build/bin/llama-perplexity \
    -m gguf/qwen2.5-1.5b-Q4_K_M.gguf \
    -f data/wikitext-2-raw/wiki.test.raw \
    -c 512 --chunks 20 \
    --kl-divergence-base results/f16.kld \
    --kl-divergence
```

В выводе будут:

| Метрика | Смысл |
|---|---|
| `Mean KLD` | средняя KL-дивергенция; 0 = распределения идентичны |
| `Mean ΔPPL` / `PPL ratio` | разница и отношение перплексий квантованной и базовой модели |
| `Mean Δp` | среднее изменение вероятности «правильного» токена |
| `RMS Δp` | «шум» квантования в вероятностях токенов |
| `Same top p` | доля токенов, где квант и F16 выбирают один и тот же лучший токен |

Повторите для 2–3 квантов (например, `Q8_0`, `Q4_K_M`, `Q2_K`) и сравните порядок: он должен совпасть с порядком по PPL, но разницу между близкими квантами KLD часто показывает чётче.

---

## Шаг 5: проверка «на глаз»

Цифры хороши, но полезно увидеть, как деградация проявляется в тексте. Задайте один и тот же промпт всем версиям:

```bash
for T in f16 Q8_0 Q4_K_M Q3_K_M Q2_K; do
  echo "=================== $T ==================="
  ./llama.cpp/build/bin/llama-completion \
      -m gguf/qwen2.5-1.5b-$T.gguf \
      -no-cnv --temp 0 --seed 42 \
      -p "Объясни простыми словами, что такое квантование нейронных сетей." \
      -n 120 2>/dev/null
done
```

`--temp 0` и фиксированный `--seed` делают сравнение честным. Обычно на Q2_K первыми появляются повторы, потеря связности и фактические ошибки.

---

## Частые проблемы

| Симптом | Причина и решение |
|---|---|
| `llama-quantize` отказывается квантовать `IQ2_XS`, `IQ1_S`, `Q2_K_S` | нужна матрица важности: добавьте `--imatrix` |
| `llama-perplexity` работает очень долго | используйте GPU (`-ngl 99`) или ограничьте прогон `--chunks 50` |
| PPL «взлетела» до сотен | перепутан токенайзер или файл (поломанная конвертация), либо замер идёт на повторно квантованной модели |
| Цифры не совпадают с публичными таблицами | PPL зависит от модели, текста, `-c` и версии реализации: сравнивайте только свои замеры между собой |
| `No space left on device` при KL-дивергенции | файл логитов огромный; уменьшите `--chunks` |
| Незнакомая опция | флаги меняются между версиями: сверяйтесь с `--help` вашей сборки |

---

## Чек-лист части 2

- [ ] Подготовлены тестовый (WikiText-2) и отдельный калибровочный тексты
- [ ] Посчитана PPL для F16 и для всех квантов при одинаковых параметрах
- [ ] Построены таблица и график деградации
- [ ] Построена матрица важности и получены кванты с imatrix
- [ ] Сравнены результаты «до» и «после» калибровки
- [ ] Сформулирован вывод: какой квант вы выберете для своей задачи и почему

**Практическое правило:** начинайте с `Q4_K_M`, затем смотрите вверх (Q5_K_M, Q6_K), если важно качество, и вниз (Q3_K_M, IQ3_M), если не хватает памяти. Любое снижение ниже 4 бит проверяйте на своих данных и по возможности с калибровкой.
