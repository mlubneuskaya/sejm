import asyncio
import pandas as pd
import requests
from aiohttp import ClientSession, TCPConnector

from src.scrape_sejm import get_speech_from_html

TERM = 10
OUTPUT_PATH = "data/raw/proceedings.csv"

PROCEEDINGS_LIST_URL = f"https://api.sejm.gov.pl/sejm/term{TERM}/proceedings"
PROCEEDING_URL = PROCEEDINGS_LIST_URL + "/{proceeding_no}/{date}/transcripts"

# Config
MAX_CONCURRENT_REQUESTS = 20
MAX_RETRIES = 3


async def fetch_with_retry(session, url, retries=MAX_RETRIES):
    for attempt in range(retries):
        try:
            async with session.get(url) as response:
                if response.status == 200:
                    if "transcripts" in url and not url.endswith("/transcripts"):
                        return await response.read()
                    else:
                        return await response.json()
                elif response.status in [429, 500, 502, 503, 504]:
                    await asyncio.sleep(2 * (attempt + 1))
                else:
                    print(f"Error {response.status} for {url}")
                    return None
        except Exception as e:
            print(f"Attempt {attempt + 1} failed for {url}: {e}")
            await asyncio.sleep(1)
    return None


async def fetch_statement_text(session, url, meta):
    content = await fetch_with_retry(session, url)

    if content:
        try:
            text = get_speech_from_html(content)
            return {**meta, "statement_text": text}
        except Exception as e:
            print(f"Parsing error for {url}: {e}")

    return {**meta, "statement_text": ""}


async def process_day(session, semaphore, proceeding_no, date):
    async with semaphore:
        url = PROCEEDING_URL.format(proceeding_no=proceeding_no, date=date)

        data = await fetch_with_retry(session, url)

        if not data:
            print(f"Failed to get transcripts list for {date} after retries.")
            return []

        statements = data.get("statements", [])
        tasks = []

        for s in statements:
            statement_url = f"{url}/{s['num']}"
            meta = {
                "proceeding_no": proceeding_no,
                "date": date,
                "speech_no": s["num"],
                "speaker": s["name"],
                "function": s["function"],
                "unspoken": s["unspoken"],
            }
            tasks.append(fetch_statement_text(session, statement_url, meta))

        if not tasks:
            return []

        return await asyncio.gather(*tasks)


async def main():
    print("Fetching proceedings list...")
    proceedings = requests.get(PROCEEDINGS_LIST_URL).json()

    connector = TCPConnector(limit=MAX_CONCURRENT_REQUESTS)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    async with ClientSession(connector=connector) as session:
        day_tasks = []

        for proc in proceedings:
            proc_no = proc["number"]
            for date in proc["dates"]:
                task = process_day(session, semaphore, proc_no, date)
                day_tasks.append(task)

        print(f"Processing {len(day_tasks)} days...")

        results_nested = await asyncio.gather(*day_tasks, return_exceptions=True)

        all_rows = []
        for day_result in results_nested:
            if isinstance(day_result, list):
                all_rows.extend(day_result)
            else:
                print(f"An unexpected error occurred in a day task: {day_result}")

        print(f"Fetched {len(all_rows)} rows total.")
        df = pd.DataFrame(all_rows)
        df.to_csv(OUTPUT_PATH, index=False)


if __name__ == "__main__":
    asyncio.run(main())
