# Full Dataset Skill Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `main.py` to process the full 141k-row dataset with CSV+JSON output, checkpoint-based resume, and optional async parallelisation — all gated by a single `DRY_RUN` flag.

**Architecture:** A single `main.py` rewrite. State is persisted to `checkpoint.json` (rows processed so far + running token counts). On every run the script loads the checkpoint, skips already-processed rows, calls the Mistral API (sequentially in dry-run mode, async-parallel in full mode), appends results to `results.csv` and `results.json`, then saves an updated checkpoint. The CSV is built by enriching the original dataset row-by-row in Python — no LLM involvement in CSV construction.

**Tech Stack:** Python 3.14, `mistralai` v2 (`mistralai.client.Mistral`, `mistral.chat.complete_async`), `datasets` (HuggingFace), `asyncio`, `aiohttp` (already pulled in by mistralai), `csv` (stdlib), `json` (stdlib), `tqdm` for progress bars.

---

## File Structure

| File | Role |
|---|---|
| `main.py` | Rewritten entry point — config flags, orchestration, checkpoint I/O, CSV/JSON output |
| `checkpoint.json` | Runtime state: `processed_ids` set, token totals (auto-created, never committed) |
| `results.csv` | All original dataset columns + `skills` list column (JSON-encoded string per cell) |
| `results.json` | Existing format preserved: `[{"index": N, "skills": [...]}]` |
| `dataset/` | Local HuggingFace cache (unchanged) |

---

### Task 1: Install `tqdm` and lock dependencies

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add tqdm to requirements**

Open `requirements.txt` and make it read:

```
python-dotenv
mistralai
datasets
tqdm
```

- [ ] **Step 2: Install**

```bash
pip3 install tqdm -q
```

Expected: installs without error.

- [ ] **Step 3: Verify import**

```bash
python3 -c "from tqdm import tqdm; print('ok')"
```

Expected: `ok`

- [ ] **Step 4: Commit**

```bash
git init  # only if repo not already initialised
git add requirements.txt
git commit -m "chore: add tqdm dependency"
```

---

### Task 2: Checkpoint helpers

**Files:**
- Modify: `main.py` (add two functions before `if __name__ == "__main__":`)

The checkpoint file looks like:
```json
{
  "processed_ids": [0, 1, 5, 7],
  "prompt_tokens": 3400,
  "completion_tokens": 560
}
```

`processed_ids` contains the dataset row's `__index_level_0__` integer (the stable original index), so rows stay skippable even if you re-shuffle.

- [ ] **Step 1: Add checkpoint path constant and helpers after `get_dataset()`**

```python
CHECKPOINT_PATH = "checkpoint.json"
SAVE_EVERY = 50  # persist checkpoint every N completions


def load_checkpoint() -> tuple[set[int], int, int]:
    """Return (processed_ids, prompt_tokens, completion_tokens)."""
    if not os.path.exists(CHECKPOINT_PATH):
        return set(), 0, 0
    with open(CHECKPOINT_PATH) as f:
        data = json.load(f)
    return set(data["processed_ids"]), data["prompt_tokens"], data["completion_tokens"]


def save_checkpoint(processed_ids: set[int], prompt_tokens: int, completion_tokens: int) -> None:
    with open(CHECKPOINT_PATH, "w") as f:
        json.dump(
            {
                "processed_ids": list(processed_ids),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            f,
        )
```

- [ ] **Step 2: Smoke-test the helpers manually**

```bash
python3 -c "
import json, os
os.chdir('/home/max/Documents/csh_project')
# Simulate a checkpoint write/read round-trip
from main import save_checkpoint, load_checkpoint
save_checkpoint({1, 2, 3}, 1000, 200)
ids, p, c = load_checkpoint()
assert ids == {1, 2, 3}, ids
assert p == 1000
assert c == 200
os.remove('checkpoint.json')
print('checkpoint helpers ok')
"
```

Expected: `checkpoint helpers ok`

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add checkpoint load/save helpers"
```

---

### Task 3: CSV output helper

**Files:**
- Modify: `main.py` (add one function)

The CSV contains every column from the original dataset row plus a `skills` column that holds a JSON-encoded list string, e.g. `'["Python", "Docker"]'`. This lets the CSV stay valid (no commas inside cells) while preserving the full list for later parsing.

- [ ] **Step 1: Add CSV append helper after `save_checkpoint`**

```python
import csv

CSV_PATH = "results.csv"
DATASET_COLUMNS = [
    "Position", "Long Description", "Company Name", "Exp Years",
    "Primary Keyword", "English Level", "Published",
    "Long Description_lang", "id", "__index_level_0__",
]


def append_to_csv(row: dict, skills: list[str]) -> None:
    """Append one result row to results.csv, writing header on first call."""
    file_exists = os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DATASET_COLUMNS + ["skills"])
        if not file_exists:
            writer.writeheader()
        writer.writerow({**{col: row.get(col, "") for col in DATASET_COLUMNS},
                         "skills": json.dumps(skills)})
```

- [ ] **Step 2: Smoke-test append_to_csv**

```bash
python3 -c "
import os
os.chdir('/home/max/Documents/csh_project')
from main import append_to_csv
fake_row = {
    'Position': 'Dev', 'Long Description': 'Write code', 'Company Name': 'ACME',
    'Exp Years': '3', 'Primary Keyword': 'Python', 'English Level': 'B2',
    'Published': '2024-01-01', 'Long Description_lang': 'en', 'id': '1',
    '__index_level_0__': 1,
}
append_to_csv(fake_row, ['Python', 'Docker'])
import csv
rows = list(csv.DictReader(open('results.csv')))
assert rows[0]['skills'] == '[\"Python\", \"Docker\"]', rows[0]['skills']
assert rows[0]['Position'] == 'Dev'
os.remove('results.csv')
print('append_to_csv ok')
"
```

Expected: `append_to_csv ok`

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add CSV append helper"
```

---

### Task 4: Rewrite `__main__` — sequential mode (DRY_RUN=True)

**Files:**
- Modify: `main.py` — replace the entire `if __name__ == "__main__":` block

This task wires together everything built so far for the single-threaded path. `DRY_RUN = True` means: shuffle with seed 42, take 100 rows, run sequentially (no async). This is the safe path for free-tier API keys.

- [ ] **Step 1: Add config flags at the top of the file (just after `load_dotenv()`)**

```python
# ── Run configuration ──────────────────────────────────────────────
DRY_RUN = True        # True → 100 rows, sequential. False → full dataset, parallel.
MAX_WORKERS = 10      # Concurrent requests used only when DRY_RUN=False.
# ───────────────────────────────────────────────────────────────────
```

- [ ] **Step 2: Replace the `if __name__ == "__main__":` block**

```python
if __name__ == "__main__":
    ds = get_dataset()

    if DRY_RUN:
        ds = ds.shuffle(seed=42).select(range(100))

    processed_ids, total_prompt_tokens, total_completion_tokens = load_checkpoint()
    pending = [row for row in ds if row["__index_level_0__"] not in processed_ids]
    print(f"Rows to process: {len(pending)}  (already done: {len(processed_ids)})")

    results_json: list[dict] = []
    completed_this_run = 0

    with Mistral(api_key=os.environ["MISTRAL_API_KEY"]) as client:
        from tqdm import tqdm
        for row in tqdm(pending, desc="Extracting skills"):
            job_ad = row["Long Description"]
            row_id = row["__index_level_0__"]
            if not job_ad or not job_ad.strip():
                processed_ids.add(row_id)
                continue
            try:
                skills_dict, prompt_tok, completion_tok = extract_skills(client, job_ad)
                skills = skills_dict["skills"]
                total_prompt_tokens += prompt_tok
                total_completion_tokens += completion_tok
                processed_ids.add(row_id)
                results_json.append({"id": row_id, "skills": skills})
                append_to_csv(row, skills)
                completed_this_run += 1
                if completed_this_run % SAVE_EVERY == 0:
                    save_checkpoint(processed_ids, total_prompt_tokens, total_completion_tokens)
                    with open("results.json", "w") as f:
                        json.dump(results_json, f, indent=2)
            except Exception as e:
                tqdm.write(f"Error on id={row_id}: {e}")

    save_checkpoint(processed_ids, total_prompt_tokens, total_completion_tokens)
    with open("results.json", "w") as f:
        json.dump(results_json, f, indent=2)

    print("\n=== Summary ===")
    print(f"Processed this run: {completed_this_run}")
    print(f"Total processed:    {len(processed_ids)}")
    print(f"Prompt tokens:      {total_prompt_tokens:,}")
    print(f"Completion tokens:  {total_completion_tokens:,}")
    print(f"Total tokens:       {total_prompt_tokens + total_completion_tokens:,}")
    print("Results saved to results.json and results.csv")
```

- [ ] **Step 3: Run the dry-run**

```bash
python3 main.py
```

Expected: tqdm progress bar reaches 100/100, summary prints, `results.csv` and `results.json` created, `checkpoint.json` written.

- [ ] **Step 4: Verify resume works — delete last 10 entries from checkpoint and rerun**

```bash
python3 -c "
import json
data = json.load(open('checkpoint.json'))
data['processed_ids'] = data['processed_ids'][:-10]
json.dump(data, open('checkpoint.json', 'w'))
print('Removed last 10 from checkpoint')
"
python3 main.py
```

Expected: `Rows to process: 10  (already done: 90)` — only 10 rows run, CSV and JSON append correctly.

- [ ] **Step 5: Commit**

```bash
git add main.py
git commit -m "feat: sequential extraction with checkpoint and CSV/JSON output"
```

---

### Task 5: Async parallel mode (DRY_RUN=False)

**Files:**
- Modify: `main.py` — add `extract_skills_async`, add async worker pool path to `__main__`

The async path uses `client.chat.complete_async` (the async variant in mistralai v2) with `asyncio.Semaphore` to cap concurrency at `MAX_WORKERS`. Results are written to CSV/JSON from the main thread after each batch to avoid race conditions on file I/O.

- [ ] **Step 1: Add `extract_skills_async` directly below `extract_skills`**

```python
async def extract_skills_async(client: Mistral, job_ad: str) -> tuple[dict, int, int]:
    """Async version of extract_skills. Returns (result_dict, prompt_tokens, completion_tokens)."""
    response = await client.chat.complete_async(
        model="mistral-small-latest",
        messages=[
            {"role": "user", "content": PROMPT_TEMPLATE.format(job_ad=job_ad)},
        ],
    )
    content = response.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.split("```", 2)[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()
    usage = response.usage
    try:
        return json.loads(content), usage.prompt_tokens, usage.completion_tokens
    except json.JSONDecodeError as e:
        raise ValueError(f"Bad JSON from model: {repr(content[:200])}") from e
```

- [ ] **Step 2: Add `run_parallel` coroutine after `extract_skills_async`**

```python
import asyncio

async def run_parallel(
    client: Mistral,
    pending: list[dict],
    processed_ids: set[int],
    total_prompt_tokens: int,
    total_completion_tokens: int,
) -> tuple[list[dict], int, int]:
    """Process pending rows with MAX_WORKERS concurrency. Returns (results_json, prompt_tok, completion_tok)."""
    semaphore = asyncio.Semaphore(MAX_WORKERS)
    results_json: list[dict] = []
    completed = 0

    from tqdm.asyncio import tqdm as atqdm

    async def process_one(row: dict):
        nonlocal total_prompt_tokens, total_completion_tokens, completed
        job_ad = row["Long Description"]
        row_id = row["__index_level_0__"]
        if not job_ad or not job_ad.strip():
            processed_ids.add(row_id)
            return
        async with semaphore:
            try:
                skills_dict, prompt_tok, completion_tok = await extract_skills_async(client, job_ad)
                skills = skills_dict["skills"]
                total_prompt_tokens += prompt_tok
                total_completion_tokens += completion_tok
                processed_ids.add(row_id)
                results_json.append({"id": row_id, "skills": skills})
                append_to_csv(row, skills)
                completed += 1
                if completed % SAVE_EVERY == 0:
                    save_checkpoint(processed_ids, total_prompt_tokens, total_completion_tokens)
                    with open("results.json", "w") as f:
                        json.dump(results_json, f, indent=2)
            except Exception as e:
                print(f"Error on id={row_id}: {e}")

    await atqdm.gather(*[process_one(row) for row in pending], desc="Extracting skills")
    return results_json, total_prompt_tokens, total_completion_tokens
```

- [ ] **Step 3: Add the parallel branch to `__main__`**

Replace the `with Mistral(...) as client:` block (and everything below it through the print statements) with:

```python
    with Mistral(api_key=os.environ["MISTRAL_API_KEY"]) as client:
        if DRY_RUN:
            # Sequential path
            from tqdm import tqdm
            results_json: list[dict] = []
            completed_this_run = 0
            for row in tqdm(pending, desc="Extracting skills"):
                job_ad = row["Long Description"]
                row_id = row["__index_level_0__"]
                if not job_ad or not job_ad.strip():
                    processed_ids.add(row_id)
                    continue
                try:
                    skills_dict, prompt_tok, completion_tok = extract_skills(client, job_ad)
                    skills = skills_dict["skills"]
                    total_prompt_tokens += prompt_tok
                    total_completion_tokens += completion_tok
                    processed_ids.add(row_id)
                    results_json.append({"id": row_id, "skills": skills})
                    append_to_csv(row, skills)
                    completed_this_run += 1
                    if completed_this_run % SAVE_EVERY == 0:
                        save_checkpoint(processed_ids, total_prompt_tokens, total_completion_tokens)
                        with open("results.json", "w") as f:
                            json.dump(results_json, f, indent=2)
                except Exception as e:
                    tqdm.write(f"Error on id={row_id}: {e}")
        else:
            # Async parallel path
            results_json, total_prompt_tokens, total_completion_tokens = asyncio.run(
                run_parallel(client, pending, processed_ids, total_prompt_tokens, total_completion_tokens)
            )
            completed_this_run = len(results_json)

    save_checkpoint(processed_ids, total_prompt_tokens, total_completion_tokens)
    with open("results.json", "w") as f:
        json.dump(results_json, f, indent=2)

    print("\n=== Summary ===")
    print(f"Processed this run: {completed_this_run}")
    print(f"Total processed:    {len(processed_ids)}")
    print(f"Prompt tokens:      {total_prompt_tokens:,}")
    print(f"Completion tokens:  {total_completion_tokens:,}")
    print(f"Total tokens:       {total_prompt_tokens + total_completion_tokens:,}")
    print("Results saved to results.json and results.csv")
```

- [ ] **Step 4: Verify DRY_RUN=True still works after the refactor**

```bash
# Clean state
rm -f checkpoint.json results.json results.csv
python3 main.py   # DRY_RUN=True must be set
```

Expected: 100 rows processed, same output as before.

- [ ] **Step 5: Commit**

```bash
git add main.py
git commit -m "feat: async parallel extraction mode gated by DRY_RUN flag"
```

---

## Self-Review

**Spec coverage:**
| Requirement | Task |
|---|---|
| CSV output with original columns + skills list | Task 3 (`append_to_csv`), Task 4 (wired in) |
| JSON output preserved | Task 4 & 5 (`results.json` write) |
| Skills list built in Python, not LLM | Task 3 — `json.dumps(skills)` where `skills` comes from parsed API response |
| Progress tracking + periodic save | Task 2 (checkpoint), Task 4 (`SAVE_EVERY`) |
| Resume on interruption | Task 4 (Step 4 verifies this explicitly) |
| Parallelisation | Task 5 (`run_parallel` with `asyncio.Semaphore`) |
| `DRY_RUN` flag for 100-row sequential run | Task 4 (flag added), Task 5 (branching) |

**Placeholder scan:** None found — all steps contain complete code.

**Type consistency:** `extract_skills` and `extract_skills_async` share identical signatures and return types. `append_to_csv` takes `row: dict` and `skills: list[str]` — both match call sites in Task 4 and 5. `save_checkpoint` / `load_checkpoint` use `set[int]` consistently.
