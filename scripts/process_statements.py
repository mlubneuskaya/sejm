import os
import time
import json
import pandas as pd
from dotenv import load_dotenv
from google import genai


load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")


client = genai.Client(api_key=API_KEY)

INPUT_CSV = "data/raw/proceedings.csv"
JSONL_FILE = "data/temp/emotions_batch_request.jsonl"
OUTPUT_CSV = "data/processed/proceedings_emotions_gemini.csv"
MODEL_NAME = "gemini-2.5-flash"


PROMPT = """
    Jesteś ekspertem od analizy sentymentu w polskim parlamencie.
    Zaklasyfikuj emocję w poniższym tekście, wybierając DOKŁADNIE JEDNĄ z listy:
    - neutralny (sprawy formalne, podziękowania, "wnoszę o przerwę")
    - radość
    - zaufanie (tylko dla wyraźnego poparcia/zaufania)
    - oczekiwanie
    - zaskoczenie
    - strach
    - smutek
    - wstręt
    - gniew

    Tekst:
    "{text}"

    Wypisz tylko słowo oznaczające emocję (małymi literami).
"""


def prepare_batch_file(df: pd.DataFrame) -> int:
    print(f"Przygotowywanie pliku wsadowego z {len(df)} wierszy...")

    with open(JSONL_FILE, "w", encoding="utf-8") as f:
        count = 0
        for index, row in df.iterrows():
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

    print(f"Utworzono plik {JSONL_FILE} z {count} zapytaniami.")
    return count


def submit_job() -> str:
    print("Wysyłanie pliku na serwery Google...")
    batch_file = client.files.upload(
        file=JSONL_FILE,
        config=genai.types.UploadFileConfig(
            display_name="emotions_batch_request", mime_type="jsonl"
        ),
    )

    print(f"Tworzenie zadania Batch dla pliku: {batch_file.name}...")
    job = client.batches.create(
        model=MODEL_NAME,
        src=batch_file.name,
        config={
            "display_name": "sejm_emotions_analysis",
        },
    )
    print(f"Zadanie uruchomione! ID: {job.name}")
    return job.name


def wait_for_results(job_name: str) -> str:
    while True:
        job = client.batches.get(name=job_name)
        if job.state.name in (
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
        ):
            break
        print(
            f"Job not finished. Current state: {job.state.name}. Waiting 30 seconds..."
        )
        time.sleep(30)
    print(f"Job finished with state: {job.state.name}")
    return job.dest.file_name


def process_results(output_file_name: str, original_df: pd.DataFrame) -> pd.DataFrame:
    print(f"Pobieranie wyników z pliku: {output_file_name}...")
    file_content = client.files.download(file=output_file_name).decode("utf-8")

    results_map = {}

    for line in file_content.strip().split("\n"):
        if not line:
            continue
        try:
            data = json.loads(line)
            key = int(data.get("key").split("_")[1])

            text = data["response"]["candidates"][0]["content"]["parts"][0]["text"]
            results_map[key] = text.strip().lower()

        except Exception as e:
            print(e)

    original_df["emotion"] = pd.Series(results_map).sort_index()
    return original_df


if __name__ == "__main__":
    df = pd.read_csv(INPUT_CSV)

    req_count = prepare_batch_file(df)

    gemini_job_name = submit_job()

    try:
        gemini_output_file = wait_for_results(gemini_job_name)

        final_df = process_results(gemini_output_file, df)
        final_df.to_csv(OUTPUT_CSV, index=False)

        print("-" * 40)
        print(f"SUKCES! Zapisano wyniki w pliku: {OUTPUT_CSV}")

    except Exception as e:
        print(f"Wystąpił błąd podczas oczekiwania lub przetwarzania: {e}")
