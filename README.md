# Wzajemny fine-tuning LLM-ów (projekt NLP)

Dwa modele (A: Qwen2.5-0.5B-Instruct, B: SmolLM2-360M-Instruct) odpowiadają na te same zadania
GSM8K. Sędzia ocenia odpowiedzi, z ocen powstają pary preferencji, a oba modele są dostrajane
metodą DPO + LoRA. Proces powtarzamy przez T rund.

## Struktura

```
configs/config.yaml      wszystkie parametry eksperymentu (zero parametrów w kodzie)
configs/smoke.yaml       nakładka do szybkiego testu end-to-end
configs/literature.yaml  wyniki z literatury do porównania z baseline'em
src/common.py            config (YAML + CLI), zapis atomowy, ładowanie modeli
src/metrics.py           wyciąganie odpowiedzi GSM8K, distinct-n, długość (bez torcha)
src/data.py              GSM8K, podział pula/walidacja, losowanie promptów rundy
src/generate.py          krok 3: generowanie odpowiedzi obu modeli
src/judge.py             krok 4: sędzia-reguła, pary dla wariantów 1 / 2 / spin
src/train.py             krok 5: DPO + LoRA (TRL), merge_and_unload, zapis modelu
src/evaluate.py          krok 2/7: lm-eval (GSM8K, MMLU) + metryki walidacyjne
src/loop.py              krok 6: pętla rund ze wznawianiem
src/report.py            krok 7: tabele LaTeX, CSV, wykresy PNG
notebooks/colab.ipynb    montowanie Dysku, clone, pip install, wywołanie skryptów
tests/test_judge.py      testy sędziego i metryk (bez GPU)
data/sample_pairs.jsonl  8 ręcznie przygotowanych par do testu DPO
```

## Instalacja

```bash
git clone <URL> mutual-ft && cd mutual-ft
pip install -r requirements.txt          # torch: preinstalowany na Colabie
python -m unittest discover -s tests -t . # testy bez GPU
```

## Konfiguracja

Każdy skrypt przyjmuje `--config` (jeden lub kilka plików YAML, łączonych po kolei) oraz nadpisania:

```bash
--set train.beta=0.2 --set generation.k=4     # dowolne pole
--rounds 3 --prompts 200 --variant 2 --k 4 --seed 1 --output_dir results/run_v2   # skróty
```

Warianty (`loop.variant`): `1` zwycięzca uczy obu, `2` uczenie od partnera, `spin` samodzielny SPIN
(chosen = rozwiązanie wzorcowe GSM8K, rejected = własna odpowiedź).

## Uruchomienie

```bash
# krok 2: baseline (osobno; pętla też to robi jako runda 0)
python -m src.evaluate --config configs/config.yaml --model A --out results/run_v1/round_0/A
python -m src.evaluate --config configs/config.yaml --model B --out results/run_v1/round_0/B

# krok 3-4: generowanie + sędzia na 64 promptach, pomiar przepustowości
python -m src.generate --config configs/config.yaml --n 64 --out results/gen_test
python -m src.judge    --config configs/config.yaml --round_dir results/gen_test

# krok 5: DPO na ręcznych parach
python -m src.train --config configs/config.yaml --model B --pairs data/sample_pairs.jsonl --out results/train_test/B

# krok 6: test end-to-end, potem właściwa seria
python -m src.loop --config configs/config.yaml configs/smoke.yaml
python -m src.loop --config configs/config.yaml --rounds 3 --variant 1   # 300 promptów, k=4

# krok 7: tabele i wykresy
python -m src.report --config configs/config.yaml --runs results/run_v1
```

Czas rundy: `src.generate --n 64` wypisuje szacunek czasu generowania w pełnej rundzie. Gdy runda nie mieści się
w sesji Colaba, w rundach pośrednich liczcie GSM8K na podzbiorze: `--set eval.limit_intermediate.gsm8k=500`
(runda 0 i ostatnia zawsze pełne). Uwaga: przy early stoppingu ostatnia wykonana runda jest liczona z limitem.

Wznawianie: uruchom tę samą komendę ponownie. Pętla czyta `state.json` (ukończone rundy) i znaczniki
`round_t/_done/*.json` (ukończone kroki przerwanej rundy).

## Pliki wynikowe (`<output_dir>`)

| plik | zawartość |
|---|---|
| `round_0/{A,B}/eval.json` | metryki modeli wyjściowych |
| `round_t/generations.jsonl` | prompty, wzorzec, k odpowiedzi każdego modelu (bez chat template) |
| `round_t/generations_meta.json` | czas generowania, prompty/min, tokeny/s |
| `round_t/judge_stats.json` | porównania krzyżowe k×k: A dobrze/B źle, B dobrze/A źle, oba dobrze, oba źle; odrzucone przez filtry, odcięte limitem na prompt, liczba par |
| `round_t/pairs_{A,B}.jsonl` | pary DPO (format konwersacyjny TRL) |
| `round_t/{A,B}/train_log.json` | log DPO (loss, rewards/margins, rewards/accuracies) |
| `round_t/{A,B}/train_summary.json` | liczba kroków optymalizacji, loss / margins / reward acc na początku i na końcu |
| `round_t/{A,B}/model/` | model scalony po rundzie = start i referencja następnej rundy |
| `round_t/{A,B}/eval.json` | GSM8K, MMLU (+ stderr), dokładność walidacyjna, długość, distinct-n, odsetek pustych odpowiedzi/bez liczby |
| `round_t/{A,B}/val_generations.jsonl` | odpowiedzi na walidacji - przejrzyjcie po 1. przebiegu (fp16 a Qwen) |
| `round_t/timings.json` | czas każdego kroku rundy |

## Wersje bibliotek

Po pierwszym udanym przebiegu na Colabie: `pip freeze > requirements.lock.txt` i wpiszcie tu wersje
`torch`, `transformers`, `trl`, `peft`, `datasets`, `lm_eval` (API TRL zmienia się szybko).
