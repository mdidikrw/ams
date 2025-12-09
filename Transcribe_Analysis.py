# ========== IMPORTS ==========
import re
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize

# ========== CONFIG ==========
INPUT_CSV_PATH = "TrancribeQatar2022.csv"
COL_VIDEO_ID = "No"
COL_TITLE = "Title"
COL_TRANSCRIPT = "Transcript"

# ========== KEYWORD LISTS FOR ISSUE CLUSTERS ==========
HUMAN_RIGHTS_KEYWORDS = {
    "human rights", "rights", "freedom", "justice", "amnesty", "ngo",
    "violation", "abuse", "dignity", "universal", "civil rights"
}

MIGRANT_WORKER_KEYWORDS = {
    "migrant", "migrants", "worker", "workers", "labour", "labor",
    "kafala", "construction", "stadium", "wage", "wages", "salary",
    "exploitation", "exploited", "death", "deaths", "dead", "unsafe"
}

LGBTQ_KEYWORDS = {
    "lgbt", "lgbtq", "gay", "gays", "lesbian", "trans", "transgender",
    "queer", "one love", "rainbow", "same sex", "homosexual", "homophobia",
    "homophobic"
}

ISLAMIC_VALUES_KEYWORDS = {
    "islam", "islamic", "muslim", "muslims", "allah", "quran", "koran",
    "sharia", "shari'a", "haram", "halal", "adhan", "azan", "hijab",
    "niqab", "modesty", "values", "morality", "moral", "religion",
    "religious"
}

# A small set of moral/affective words (you can expand)
MORAL_AFFECTIVE_WORDS = {
    "hypocrisy", "hypocrite", "hypocritical",
    "moral", "immoral", "sin", "sinful",
    "shame", "shameful", "disgrace",
    "justice", "injustice", "oppression", "oppressed",
    "evil", "good", "right", "wrong", "corrupt", "corruption"
}
EN_STOPWORDS = set(stopwords.words("english"))

# ========== HELPER FUNCTIONS ==========
def clean_text_basic(text: str) -> str:
    """Lowercase and remove non-letter characters except basic punctuation."""
    text = str(text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def tokenize_and_filter(text: str):
    """
    Lowercase, tokenise, remove stopwords & very short tokens.
    Returns list of tokens.
    """
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]  # keep alphabetic tokens only
    tokens = [t for t in tokens if t not in EN_STOPWORDS and len(t) > 2]
    return tokens

def count_keyword_hits(tokens, keywords_set):
    """
    Count how many tokens or simple phrases from keywords_set appear in a token list.
    For simplicity, single-word matching here; phrase matching handled via text-level scan.
    """
    # split single-word vs multi-word patterns
    single_words = {kw for kw in keywords_set if " " not in kw}
    multi_words = {kw for kw in keywords_set if " " in kw}

    # token-based count for single words
    token_counts = sum(1 for t in tokens if t in single_words)

    # phrase-based count for multiwords on the joined text
    text_joined = " ".join(tokens)
    phrase_counts = 0
    for phrase in multi_words:
        # count non-overlapping occurrences
        phrase_counts += text_joined.count(phrase.replace(" ", ""))  # simple; can refine
    return token_counts + phrase_counts

# ========== MAIN PIPELINE ==========
def main():
    # 1. Load data
    df = pd.read_csv('TrancribeQatar2022.csv',sep =';', encoding='latin-1')

    # Basic checks
    if COL_VIDEO_ID not in df.columns or COL_TRANSCRIPT not in df.columns:
        raise ValueError(f"Input CSV must contain at least '{COL_VIDEO_ID}' and '{COL_TRANSCRIPT}' columns.")

    # Optional columns: channel_type, title
    if COL_TITLE not in df.columns:
        df[COL_TITLE] = ""

    # 2. Clean transcript text
    df["transcript_clean"] = df[COL_TRANSCRIPT].apply(clean_text_basic)

    # 3. Tokenise
    print("Tokenising transcripts...")
    df["tokens"] = df["transcript_clean"].apply(tokenize_and_filter)

    # 4. Basic length metrics
    df["n_chars"] = df["transcript_clean"].str.len()
    df["n_words"] = df["transcript_clean"].apply(lambda x: len(str(x).split()))

    # 5. Keyword counts per issue cluster
    def count_cluster(tokens, cluster_keywords):
        return count_keyword_hits(tokens, cluster_keywords)

    df["human_rights_count"] = df["tokens"].apply(lambda toks: count_cluster(toks, HUMAN_RIGHTS_KEYWORDS))
    df["migrant_count"] = df["tokens"].apply(lambda toks: count_cluster(toks, MIGRANT_WORKER_KEYWORDS))
    df["lgbtq_count"] = df["tokens"].apply(lambda toks: count_cluster(toks, LGBTQ_KEYWORDS))
    df["islamic_values_count"] = df["tokens"].apply(lambda toks: count_cluster(toks, ISLAMIC_VALUES_KEYWORDS))
    df["moral_affect_count"] = df["tokens"].apply(lambda toks: count_cluster(toks, MORAL_AFFECTIVE_WORDS))

    # 6. Normalised keyword frequencies (per 1000 words)
    def per_1000(row, col):
        if row["n_words"] == 0:
            return 0.0
        return 1000.0 * row[col] / row["n_words"]

    for col in [
        "human_rights_count", "migrant_count", "lgbtq_count",
        "islamic_values_count", "moral_affect_count"
    ]:
        freq_col = col.replace("_count", "_per_1000w")
        df[freq_col] = df.apply(lambda r: per_1000(r, col), axis=1)

    # 7. Build profile output
    profile_cols = [
        COL_VIDEO_ID, COL_TITLE,
        "n_chars", "n_words",
        "human_rights_count", "human_rights_per_1000w",
        "migrant_count", "migrant_per_1000w",
        "lgbtq_count", "lgbtq_per_1000w",
        "islamic_values_count", "islamic_values_per_1000w",
        "moral_affect_count", "moral_affect_per_1000w"
       ]
    profile_df = df[profile_cols].copy()
    profile_df.to_csv("video_transcript_profile.csv", index=False)
    print("Saved: video_transcript_profile.csv")

if __name__ == "__main__":
    main()



