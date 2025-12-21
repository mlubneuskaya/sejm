TERM = 10
OUTPUT_PATH = "data/raw/proceedings.parquet"
MEMBERS_INFO_PATH = "data/processed/members_info.csv"

PROCEEDINGS_LIST_URL = f"https://api.sejm.gov.pl/sejm/term{TERM}/proceedings"
PROCEEDING_URL = PROCEEDINGS_LIST_URL + "/{proceeding_no}/{date}/transcripts"

MEMBER_LIST_URL = f"https://api.sejm.gov.pl/sejm/term{TERM}/MP"
MEMBER_INFO_URL = MEMBER_LIST_URL + "{member_id}"

MAX_CONCURRENT_REQUESTS = 20
MAX_RETRIES = 3
