"""Сборка таблицы признаков."""
from ranking import config as c
from ranking.text_features import clean, cosine, lemmas, overlap, tokens

BASE = [
    "pctr", "price", "item_age_days", "category", "location_id",
    "user_known", "user_history_present", "user_views_7d",
    "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "price_percentile", "item_age_percentile",
    "token_match_share", "token_jaccard", "tfidf_similarity",
]
# Дополнительные блоки: каждый проверяется отдельным экспериментом.
PCTR_CONTEXT = ["pctr_rank", "pctr_diff"]
TEXT_CONTEXT = ["tfidf_similarity_rank", "tfidf_similarity_diff",
                "token_jaccard_rank", "token_jaccard_diff"]
LEMMA = ["lemma_share", "lemma_jaccard"]
CHAR = ["char_similarity"]


def build(df, word_vectorizer, char_vectorizer):
    """Добавляет все признаки и сортирует строки.

    Сортировка нужна дважды: CatBoost ждёт, что строки одной выдачи идут
    подряд, а метрика при равных скорах ставит выше меньший item_id.
    """
    df = df.sort_values([c.GROUP_COL, c.ITEM_COL]).reset_index(drop=True)
    queries, titles = clean(df["query"]).to_numpy(), clean(df["title"]).to_numpy()
    print(f"Признаки для {len(df):,} строк...")

    groups = df.groupby(c.GROUP_COL)
    df["price_percentile"] = groups["price"].rank(pct=True)
    df["item_age_percentile"] = groups["item_age_days"].rank(pct=True)

    df["token_match_share"], df["token_jaccard"] = overlap(queries, titles, tokens)
    df["lemma_share"], df["lemma_jaccard"] = overlap(queries, titles, lemmas)
    df["tfidf_similarity"] = cosine(word_vectorizer, queries, titles)
    df["char_similarity"] = cosine(char_vectorizer, queries, titles)

    # положение объявления относительно соседей по выдаче
    for col in ["pctr", "tfidf_similarity", "token_jaccard"]:
        group = df.groupby(c.GROUP_COL)[col]
        df[f"{col}_rank"] = group.rank(pct=True)
        df[f"{col}_diff"] = df[col] - group.transform("mean")
    return df
