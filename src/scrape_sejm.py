import re

from bs4 import BeautifulSoup


def get_speech_from_html(html_bytes: str) -> str:
    if not html_bytes:
        return ""
    soup = BeautifulSoup(html_bytes.decode("utf-8"), "html.parser")

    header = soup.find("h2", class_="mowca")
    if not header:
        return ""

    target_speaker = header.get_text(strip=True).rstrip(":")
    current_speaker = target_speaker
    parts = []

    for p in soup.find_all("p"):
        if "punkt-tytul" in p.get("class", ""):
            continue
        text = p.get_text(strip=True)
        if text.endswith(":"):
            current_speaker = text.rstrip(":")
            continue
        if current_speaker != target_speaker:
            continue

        text = re.sub(r"\s*\(.*?\)", "", text)
        if text:
            parts.append(text)

    return " ".join(parts)
