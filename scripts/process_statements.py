import os
import time
import json
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.api_core import exceptions

from data.configs.processing_config import (
    PROCESSED_DIR,
    TEMP_DIR,
    TOPIC_PROMPT,
    TOPIC_COLUMN,
    EMOTION_PROMPT,
    EMOTION_COLUMN,
    MODEL_NAME,
    INPUT_FILE,
    CHUNK_SIZE,
    OUTPUT_FILE,
)

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY)

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

task = "topic"

if task == "topic":
    PROMPT = TOPIC_PROMPT
    RESULT_COLUMN_NAME = TOPIC_COLUMN
elif task == "emotion":
    PROMPT = EMOTION_PROMPT
    RESULT_COLUMN_NAME = EMOTION_COLUMN


def cleanup_active_jobs():
    print("Sprawdzanie aktywnych zadań...")
    jobs = client.batches.list()

    for job in jobs:
        if job.state.name in (
            "JOB_STATE_ACTIVE",
            "JOB_STATE_QUEUED",
            "JOB_STATE_IN_PROGRESS",
        ):
            print(f"Znaleziono aktywne zadanie: {job.name}. Anulowanie...")
            try:
                client.batches.cancel(name=job.name)
                print(f"Zadanie {job.name} anulowane.")
            except exceptions.ResourceExhausted:
                print("Nie udało się anulować (limit requestów), czekam 10s...")
                time.sleep(10)
            except Exception as e:
                print(f"Błąd przy anulowaniu: {e}")


def create_jsonl_file(df_chunk: pd.DataFrame, file_path: str) -> int:
    with open(file_path, "w", encoding="utf-8") as f:
        count = 0
        for index, row in df_chunk.iterrows():
            text = str(row["statement_text"])
            if len(text.strip()) < 5:
                continue

            request_id = f"row_{index}"
            request_body = {
                "key": request_id,
                "request": {
                    "contents": [{"parts": [{"text": PROMPT.format(text=text)}]}],
                    "generation_config": {
                        "response_mime_type": "text/plain",
                        "temperature": 0.0,
                    },
                },
            }
            f.write(json.dumps(request_body) + "\n")
            count += 1
    return count


def run_batch_process(chunk_index: int, df_chunk: pd.DataFrame) -> pd.DataFrame:
    jsonl_filename = f"{TEMP_DIR}batch_chunk_{chunk_index}.jsonl"
    req_count = create_jsonl_file(df_chunk, jsonl_filename)

    if req_count == 0:
        return pd.DataFrame()

    print(f"--- Przetwarzanie części {chunk_index} ({req_count} zapytań) ---")

    batch_file = client.files.upload(
        file=jsonl_filename,
        config=genai.types.UploadFileConfig(
            display_name=f"chunk_{chunk_index}", mime_type="jsonl"
        ),
    )

    job_name = None
    retries = 0
    while not job_name and retries < 5:
        try:
            job = client.batches.create(
                model=MODEL_NAME,
                src=batch_file.name,
                config={"display_name": f"sejm_emo_{chunk_index}"},
            )
            job_name = job.name
            print(f"Zadanie uruchomione: {job_name}")
        except exceptions.ResourceExhausted:
            print(
                "Resource Exhausted przy tworzeniu zadania. Czekam 60s przed ponowieniem..."
            )
            time.sleep(60)
            cleanup_active_jobs()
            retries += 1

    if not job_name:
        raise Exception("Nie udało się utworzyć zadania po 5 próbach.")

    while True:
        job = client.batches.get(name=job_name)
        if job.state.name in (
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
        ):
            break
        print(f"Status: {job.state.name}. Czekam 30s...")
        time.sleep(30)

    if job.state.name != "JOB_STATE_SUCCEEDED":
        print(f"Zadanie zakończyło się błędem: {job.state.name}")
        if job.error:
            print(job.error)
        return pd.DataFrame()

    output_file_name = job.dest.file_name
    content = client.files.download(file=output_file_name).decode("utf-8")

    results_map = {}
    for line in content.strip().split("\n"):
        if not line:
            continue
        try:
            data = json.loads(line)
            key = int(data.get("key").split("_")[1])
            text = data["response"]["candidates"][0]["content"]["parts"][0]["text"]
            results_map[key] = text.strip().lower()
        except Exception:
            pass

    df_chunk_result = df_chunk.copy()
    df_chunk_result[RESULT_COLUMN_NAME] = pd.Series(results_map)
    return df_chunk_result


if __name__ == "__main__":
    cleanup_active_jobs()

    df = pd.read_parquet(INPUT_FILE)

    total_chunks = (len(df) // CHUNK_SIZE) + 1
    processed_dfs = []

    for i in range(total_chunks):
        chunk = df.iloc[i * CHUNK_SIZE : (i + 1) * CHUNK_SIZE]
        if chunk.empty:
            continue

        try:
            result_chunk = run_batch_process(i, chunk)
            processed_dfs.append(result_chunk)

            result_chunk.to_parquet(
                f"{TEMP_DIR}partial_results_{RESULT_COLUMN_NAME}_{i}.parquet",
                index=False,
            )

        except Exception as e:
            print(f"Błąd w części {i}: {e}")
            break

    if processed_dfs:
        final_df = pd.concat(processed_dfs).sort_index()
        final_df.to_parquet(OUTPUT_FILE, index=False)
        print("Zakończono przetwarzanie wszystkich części.")
