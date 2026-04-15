import os
import json
import csv
import asyncio
from tqdm import tqdm
from tqdm.asyncio import tqdm as atqdm
from dotenv import load_dotenv
from mistralai.client import Mistral
from datasets import load_dataset

load_dotenv()

# ── Run configuration ──────────────────────────────────────────────
DRY_RUN = True        # True → 100 rows, sequential. False → full dataset, parallel.
MAX_WORKERS = 10      # Concurrent requests used only when DRY_RUN=False.
# ───────────────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """You are a skill extractor for job advertisements.

Extract skills explicitly mentioned in the job ad. Return strictly valid JSON, no prose.

Rules:
- Preserve source wording as closely as possible.
- Include multi-word skills ("Spring Boot", "unit testing", "Access Control System").
- Include: languages, frameworks, tools, platforms, cloud services, methodologies, domain knowledge, and soft/social skills that name a concrete context or obligation.
- Include language proficiency ("upper-intermediate English", "business-level German").
- For non-tech roles, extract domain methodologies and tools ("full hiring pipeline", "candidate sourcing", "ATS").
- Exclude: generic phrases any job could claim without substance ("team player", "good communication", "motivated", "proactive", "interpersonal skills").
- Use canonical names where possible (e.g., "JavaScript" not "JS", "Node.js" not "nodejs", "C#" not "c sharp")
- If an item is mentioned by multiple names, list it once in canonical form

For example: The line: "excellent communication skills" → exclude. "Communicate technical trade-offs to C-level stakeholders" → include.

---
Ad: "We need a Senior Backend Developer. Must have 5+ years with Java, Spring Boot, and PostgreSQL. Experience with Kubernetes and Docker is a plus. Strong communication skills required."
Output: {{"skills": ["Java", "Spring Boot", "PostgreSQL", "Kubernetes", "Docker"]}}

---
Ad: "Tech Recruiter for fast-growing startup. You will manage the full hiring pipeline, source candidates via LinkedIn Recruiter, conduct technical screens, and maintain our ATS (Greenhouse). You'll present hiring reports to the VP of Engineering monthly. Upper-intermediate English required."
Output: {{"skills": ["full hiring pipeline", "LinkedIn Recruiter", "technical screens", "ATS (Greenhouse)", "presenting hiring reports to VP-level stakeholders", "upper-intermediate English"]}}

---
Ad: {job_ad}
Output:"""


def extract_skills(client: Mistral, job_ad: str) -> tuple[dict, int, int]:
    """Extract skills from a job advertisement using Mistral.

    Returns (result_dict, prompt_tokens, completion_tokens).
    """
    response = client.chat.complete(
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


async def run_parallel(
    client: Mistral,
    pending: list[dict],
    processed_ids: set[int],
    results_json: list[dict],
    total_prompt_tokens: int,
    total_completion_tokens: int,
) -> tuple[list[dict], int, int]:
    """Process pending rows with MAX_WORKERS concurrency.
    Returns (results_json, total_prompt_tokens, total_completion_tokens).
    """
    semaphore = asyncio.Semaphore(MAX_WORKERS)
    completed = 0

    async def process_one(row: dict) -> tuple[int, int]:
        """Returns (prompt_tokens_used, completion_tokens_used) for this row."""
        job_ad = row["Long Description"]
        row_id = row["__index_level_0__"]
        if not job_ad or not job_ad.strip():
            processed_ids.add(row_id)
            return 0, 0
        async with semaphore:
            try:
                skills_dict, prompt_tok, completion_tok = await extract_skills_async(client, job_ad)
                skills = skills_dict["skills"]
                processed_ids.add(row_id)
                results_json.append({"id": row_id, "skills": skills})
                append_to_csv(row, skills)
                return prompt_tok, completion_tok
            except Exception as e:
                print(f"Error on id={row_id}: {e}")
                return 0, 0

    token_pairs = await atqdm.gather(*[process_one(row) for row in pending], desc="Extracting skills")
    for prompt_tok, completion_tok in token_pairs:
        total_prompt_tokens += prompt_tok
        total_completion_tokens += completion_tok
        if prompt_tok > 0:  # only count actual completions
            completed += 1
            if completed % SAVE_EVERY == 0:
                save_checkpoint(processed_ids, total_prompt_tokens, total_completion_tokens)
                with open("results.json", "w") as f:
                    json.dump(results_json, f, indent=2)

    return results_json, total_prompt_tokens, total_completion_tokens


DATASET_LOCAL_PATH = "dataset"

def get_dataset():
    if os.path.exists(DATASET_LOCAL_PATH):
        from datasets import load_from_disk
        print("Loading dataset from local cache...")
        return load_from_disk(DATASET_LOCAL_PATH)
    print("Downloading dataset...")
    ds = load_dataset("lang-uk/recruitment-dataset-job-descriptions-english", split="train")
    ds.save_to_disk(DATASET_LOCAL_PATH)
    print(f"Dataset saved to '{DATASET_LOCAL_PATH}/'")
    return ds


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


if __name__ == "__main__":
    ds = get_dataset()

    if DRY_RUN:
        ds = ds.shuffle(seed=42).select(range(100))

    processed_ids, total_prompt_tokens, total_completion_tokens = load_checkpoint()
    pending = [row for row in ds if row["__index_level_0__"] not in processed_ids]
    print(f"Rows to process: {len(pending)}  (already done: {len(processed_ids)})")

    if os.path.exists("results.json"):
        with open("results.json") as f:
            results_json: list[dict] = json.load(f)
    else:
        results_json: list[dict] = []
    completed_this_run = 0

    with Mistral(api_key=os.environ["MISTRAL_API_KEY"]) as client:
        if DRY_RUN:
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
            results_json, total_prompt_tokens, total_completion_tokens = asyncio.run(
                run_parallel(client, pending, processed_ids, results_json, total_prompt_tokens, total_completion_tokens)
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
