import pandas as pd
import numpy as np
import re
from collections import Counter
import nltk
nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer

# download resources once (comment out after first run if desired)
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("vader_lexicon")

# --- Topic modelling ---
from gensim.corpora import Dictionary
from gensim.models.ldamodel import LdaModel
from gensim.models import CoherenceModel

# --- Emoji handling ---
try:
    import emoji
except ImportError:
    # if running in your own environment, uncomment:
    !pip install emoji
    import emoji

# 0. DOMAIN DICTIONARIES FOR TOPIC INTERPRETATION
HUMAN_RIGHTS_KEYWORDS = {
    "human rights", "human", "rights", "freedom", "justice", "amnesty", "ngo",
    "violation", "abuse", "dignity", "universal", "civil", "civil rights"
}
MIGRANT_WORKER_KEYWORDS = {
    "migrant", "migrants", "worker", "workers", "labour", "labor",
    "kafala", "construction", "stadium", "wage", "wages", "salary",
    "exploitation", "exploited", "death", "deaths", "dead", "unsafe"
}
LGBTQ_KEYWORDS = {
    "lgbt", "lgbtq", "gay", "gays", "lesbian", "trans", "transgender",
    "queer", "onelove", "one", "love",
    "rainbow", "same", "sex", "homosexual", "homophobia", "homophobic"
}
ISLAMIC_VALUES_KEYWORDS = {
    "islam", "islamic", "muslim", "muslims", "allah", "quran", "koran",
    "sharia", "shari", "haram", "halal", "adhan", "azan", "hijab",
    "niqab", "modesty", "values", "morality", "moral", "religion",
    "religious"
}
MORAL_AFFECTIVE_WORDS = {
    "hypocrisy", "hypocrite", "hypocritical",
    "moral", "immoral", "sin", "sinful",
    "shame", "shameful", "disgrace",
    "justice", "injustice", "oppression", "oppressed",
    "evil", "good", "right", "wrong", "corrupt", "corruption"
}
FOOTBALL_EVENT_WORDS = {
    "qatar", "world", "cup", "fifa", "match", "game", "team", "goal",
    "player", "fan", "stadium", "football", "soccer", "tournament"
}

# 1. BASIC TEXT PREPROCESSING FOR LDA
STOPWORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
URL_PATTERN = re.compile(r"http\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
def tokenize_and_lemmatize(text: str):
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return tokens

# 2. THREAD RECONSTRUCTION
def add_thread_ids(df_video: pd.DataFrame) -> pd.DataFrame:
    df = df_video.copy()
    by_id = df.set_index("comment_id", drop=False)

    def infer_thread_id(row):
        # top-level or missing parent → thread = itself
        if row.get("level", "") == "top" or pd.isna(row.get("parent_id")):
            return row["comment_id"]
        current = row["parent_id"]
        seen = set()
        while isinstance(current, str) and current in by_id.index and current not in seen:
            seen.add(current)
            parent_row = by_id.loc[current]
            if parent_row.get("level", "") == "top" or pd.isna(parent_row.get("parent_id")):
                return parent_row["comment_id"]
            current = parent_row.get("parent_id")
        return row.get("parent_id")
    df["thread_id_inferred"] = df.apply(infer_thread_id, axis=1)
    return df

# 3. SENTIMENT ANALYSIS (VADER)
sia = SentimentIntensityAnalyzer()
def compute_sentiment(text: str):
    if not isinstance(text, str) or not text.strip():
        return 0.0, "neutral"
    scores = sia.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return compound, label
def add_sentiment(df_video: pd.DataFrame) -> pd.DataFrame:
    df = df_video.copy()
    compounds = []
    labels = []
    for t in df["text"].fillna(""):
        c, lab = compute_sentiment(t)
        compounds.append(c)
        labels.append(lab)
    df["sentiment_compound"] = compounds
    df["sentiment_label"] = labels
    return df

# 4. EMOJI EXTRACTION & ANALYSIS
def extract_emojis(text: str):
    if not isinstance(text, str):
        return []
    return [ch for ch in text if ch in emoji.EMOJI_DATA]
def add_emoji_columns(df_video: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    df = df_video.copy()
    emoji_lists = []
    emoji_counts = []
    for t in df["text"].fillna(""):
        ems = extract_emojis(t)
        emoji_lists.append(ems)
        emoji_counts.append(len(ems))
    df["emojis"] = emoji_lists
    df["emoji_count"] = emoji_counts
    all_emoji = [e for ems in emoji_lists for e in ems]
    emoji_counter = Counter(all_emoji)
    emoji_summary = (
        pd.DataFrame(
            [{"emoji": e, "count": c} for e, c in emoji_counter.most_common()]
        )
        if emoji_counter
        else pd.DataFrame(columns=["emoji", "count"])
    )
    return df, emoji_summary

# 5. THREAD-LEVEL "DEBATE" SUMMARY
def summarize_threads(df_video: pd.DataFrame) -> pd.DataFrame:
    df = df_video.copy()
    is_top = df["comment_id"] == df["thread_id_inferred"]
    top_df = df[is_top]
    summaries = []
    for _, top_row in top_df.iterrows():
        thread_id = top_row["comment_id"]
        thread = df[df["thread_id_inferred"] == thread_id]
        replies = thread[thread["comment_id"] != thread_id]
        n_comments = len(thread)
        n_replies = len(replies)
        top_sent_label = top_row["sentiment_label"]
        top_sent_comp = top_row["sentiment_compound"]
        reply_label_counts = replies["sentiment_label"].value_counts().to_dict()
        if top_sent_label == "positive":
            opposing_label = "negative"
        elif top_sent_label == "negative":
            opposing_label = "positive"
        else:
            opposing_label = None

        if opposing_label is not None and n_replies > 0:
            n_opposing = reply_label_counts.get(opposing_label, 0)
            opposition_rate = n_opposing / n_replies
        else:
            opposition_rate = np.nan

        summaries.append({
            "thread_id": thread_id,
            "top_comment_id": thread_id,
            "top_author": top_row.get("author_display_name", None),
            "top_text": top_row.get("text", None),
            "top_like_count": top_row.get("like_count", None),
            "thread_n_comments": n_comments,
            "thread_n_replies": n_replies,
            "top_sentiment_label": top_sent_label,
            "top_sentiment_compound": top_sent_comp,
            "reply_sentiment_counts": reply_label_counts,
            "opposition_rate": opposition_rate
        })
    thread_summary_df = pd.DataFrame(summaries)
    return thread_summary_df

# 6. LDA TOPIC MODELLING + TOPIC INTERPRETATION + K SEARCH
def interpret_topics_from_keywords(topic_keywords_df: pd.DataFrame) -> pd.DataFrame:
    primary_themes = []
    interpretations = []
    theme_labels = {
        "human_rights": "human rights and civil liberties",
        "migrant_workers": "migrant labour and working conditions",
        "lgbtq": "LGBTQ+ rights and sexuality debates",
        "islamic_values": "Islam, religion, and moral values",
        "moral_affect": "moral and evaluative language",
        "football_event": "general discussion of Qatar, football, and the World Cup",
        "other": "a mix of issues not dominated by a single theme"
    }
    for _, row in topic_keywords_df.iterrows():
        topic_id = row["topic_id"]
        kw_str = row["keywords"]
        kw_tokens = [k.strip() for k in kw_str.split(",") if k.strip()]
        kw_set = set(t.lower() for t in kw_tokens)
        scores = {
            "human_rights": len(kw_set & {w.lower() for w in HUMAN_RIGHTS_KEYWORDS}),
            "migrant_workers": len(kw_set & {w.lower() for w in MIGRANT_WORKER_KEYWORDS}),
            "lgbtq": len(kw_set & {w.lower() for w in LGBTQ_KEYWORDS}),
            "islamic_values": len(kw_set & {w.lower() for w in ISLAMIC_VALUES_KEYWORDS}),
            "moral_affect": len(kw_set & {w.lower() for w in MORAL_AFFECTIVE_WORDS}),
            "football_event": len(kw_set & {w.lower() for w in FOOTBALL_EVENT_WORDS}),
        }
        best_theme = max(scores, key=scores.get)
        best_score = scores[best_theme]
        if best_score == 0:
            chosen_theme_key = "other"
        else:
            chosen_theme_key = best_theme
        primary_theme = theme_labels[chosen_theme_key]
        sentence = (
            f"Topic {topic_id} appears to focus on {primary_theme}, "
            f"with frequent terms such as {kw_str}."
        )
        primary_themes.append(primary_theme)
        interpretations.append(sentence)
    df_out = topic_keywords_df.copy()
    df_out["primary_theme"] = primary_themes
    df_out["interpretation"] = interpretations
    return df_out
def find_optimal_num_topics(processed_docs,
                            dictionary,
                            corpus,
                            k_min=2,
                            k_max=6,
                            passes=10,
                            random_state=42):

    results = []
    for k in range(k_min, k_max + 1):
        lda_tmp = LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=k,
            random_state=random_state,
            passes=passes,
            alpha="auto",
            eta="auto"
        )
        cm = CoherenceModel(
            model=lda_tmp,
            texts=processed_docs,
            dictionary=dictionary,
            coherence="c_v"
        )
        coherence = cm.get_coherence()
        results.append({"num_topics": k, "coherence_c_v": coherence})
    coherence_df = pd.DataFrame(results)
    best_row = coherence_df.loc[coherence_df["coherence_c_v"].idxmax()]
    best_k = int(best_row["num_topics"])
    return best_k, coherence_df

def run_lda_on_comments(df_video: pd.DataFrame,
                        num_topics: int = 3,
                        passes: int = 10,
                        random_state: int = 42,
                        optimize_k: bool = True,
                        k_min: int = 2,
                        k_max: int = 6):
    df = df_video.copy()

    # Preprocess comments
    processed_docs = []
    for t in df["text"].fillna(""):
        cleaned = clean_text(t)
        tokens = tokenize_and_lemmatize(cleaned)
        processed_docs.append(tokens)

    # Filter out empty docs
    non_empty_mask = [len(doc) > 0 for doc in processed_docs]
    df = df[non_empty_mask].reset_index(drop=True)
    processed_docs = [doc for doc in processed_docs if len(doc) > 0]
    dictionary = Dictionary(processed_docs)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(doc) for doc in processed_docs]
    if len(dictionary) == 0 or len(corpus) == 0:
        print("Not enough data for LDA.")
        return None, None, None, None, None, None
    coherence_df = None

    # Optional K search
    if optimize_k:
        best_k, coherence_df = find_optimal_num_topics(
            processed_docs,
            dictionary,
            corpus,
            k_min=k_min,
            k_max=k_max,
            passes=passes,
            random_state=random_state
        )
        num_topics = best_k
        print(f"Chosen num_topics = {num_topics} based on max coherence.")

    # Final LDA with chosen num_topics
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        random_state=random_state,
        passes=passes,
        alpha="auto",
        eta="auto"
    )

    # Dominant topic per comment
    doc_topics = []
    for i, bow in enumerate(corpus):
        topic_probs = lda_model.get_document_topics(bow)
        if topic_probs:
            dominant_topic, max_prob = max(topic_probs, key=lambda x: x[1])
        else:
            dominant_topic, max_prob = None, 0.0
        doc_topics.append({
            "comment_id": df.loc[i, "comment_id"],
            "dominant_topic": dominant_topic,
            "topic_probability": max_prob
        })
    doc_topic_df = pd.DataFrame(doc_topics)

    # Top words per topic
    topic_keywords = []
    for topic_id in range(num_topics):
        terms = lda_model.show_topic(topic_id, topn=15)
        topic_keywords.append({
            "topic_id": topic_id,
            "keywords": ", ".join([w for w, p in terms])
        })
    topic_keywords_df = pd.DataFrame(topic_keywords)

    # Add interpretation sentences
    topic_keywords_df = interpret_topics_from_keywords(topic_keywords_df)
    return lda_model, dictionary, corpus, doc_topic_df, topic_keywords_df, coherence_df

# 7. MAIN WRAPPER FOR ONE VIDEO
def analyze_video_comments(df_video: pd.DataFrame,
                           num_topics: int = 3,
                           optimize_k: bool = True,
                           k_min: int = 2,
                           k_max: int = 6):
    required_cols = {"comment_id", "parent_id", "text"}
    missing = required_cols - set(df_video.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df_video.copy().reset_index(drop=True)

    # 1. Thread structure
    df = add_thread_ids(df)

    # 2. Sentiment
    df = add_sentiment(df)

    # 3. Emojis
    df, emoji_summary_df = add_emoji_columns(df)

    # 4. Thread-level debate summary
    thread_summary_df = summarize_threads(df)

    # 5. LDA topic modelling
    lda_model, dictionary, corpus, doc_topic_df, topic_keywords_df, coherence_df = run_lda_on_comments(
        df,
        num_topics=num_topics,
        passes=10,
        random_state=42,
        optimize_k=optimize_k,
        k_min=k_min,
        k_max=k_max
    )

    return {
        "comments_enriched": df,
        "thread_summary": thread_summary_df,
        "emoji_summary": emoji_summary_df,
        "lda_model": lda_model,
        "lda_doc_topics": doc_topic_df,
        "lda_topic_keywords": topic_keywords_df,
        "lda_coherence": coherence_df
    }

# 8. EXAMPLE USAGE
if __name__ == "__main__":
    # Install xlsxwriter if not already installed
    try:
        import xlsxwriter
    except ImportError:
        !pip install xlsxwriter

    # Example with your sample Excel (one video)
    df_all = pd.read_excel("/Dataset/comment.xlsx", sheet_name='01')
    df_video = df_all.copy()
    results = analyze_video_comments(
        df_video,
        num_topics=3,     
        optimize_k=True,  
        k_min=2,
        k_max=6
    )

    comments_enriched = results["comments_enriched"]
    thread_summary = results["thread_summary"]
    emoji_summary = results["emoji_summary"]
    lda_doc_topics = results["lda_doc_topics"]
    lda_topic_keywords = results["lda_topic_keywords"]
    lda_coherence = results["lda_coherence"]
    with pd.ExcelWriter("/Dataset/LDA-comm01.xlsx", engine="xlsxwriter") as writer:
        comments_enriched.to_excel(writer, sheet_name="comments_enriched", index=False)
        thread_summary.to_excel(writer, sheet_name="thread_summary", index=False)
        emoji_summary.to_excel(writer, sheet_name="emoji_summary", index=False)
        if lda_doc_topics is not None:
            lda_doc_topics.to_excel(writer, sheet_name="lda_doc_topics", index=False)
        if lda_topic_keywords is not None:
            lda_topic_keywords.to_excel(writer, sheet_name="lda_topics", index=False)
        if lda_coherence is not None:
            lda_coherence.to_excel(writer, sheet_name="lda_coherence", index=False)
