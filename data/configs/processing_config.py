INPUT_FILE = "data/raw/proceedings.parquet"
PROCESSED_DIR = "data/processed/"
TEMP_DIR = "data/temp/"
OUTPUT_FILE = f"{PROCESSED_DIR}/gemini_processed.parquet"

MODEL_NAME = "gemini-2.0-flash"
CHUNK_SIZE = 10000

EMOTION_PROMPT = """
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

EMOTION_COLUMN = "emotion"

TOPIC_PROMPT = """
    Przeanalizuj poniższą wypowiedź z polskiego Sejmu.
    Przypisz jedną kategorię tematyczną z listy:
    - Gospodarka,
    - Służba zdrowia,
    - Obronność,
    - Rolnictwo,
    - Edukacja,
    - Wymiar sprawiedliwości, 
    - Polityka zagraniczna,
    - Infrastruktura,
    - Energetyka i klimat,
    - Sprawy społeczne,
    - Kultura i media,
    - Cyfryzacja,
    - Ustrój państwa,
    - Kwestie formalne,
    - Inne

    Tekst:
    "{text}"

    Wypisz tylko słowo oznaczające kategorię tematyczną (małymi literami).
"""
TOPIC_COLUMN = "topic"
