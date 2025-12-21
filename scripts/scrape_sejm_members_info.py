import requests
import pandas as pd

from data.configs.sejm_scraping_config import MEMBER_LIST_URL, MEMBERS_INFO_PATH


if __name__ == "__main__":
    members = pd.DataFrame(requests.get(MEMBER_LIST_URL).json())
    members = (
        members[["firstLastName", "club"]]
        .rename(columns={"firstLastName": "name"})
        .to_csv(MEMBERS_INFO_PATH, index=False)
    )
