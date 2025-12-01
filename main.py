import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from textblob import TextBlob
from colorama import init, Fore, Style
import time
import random
import sys

init(autoreset=True)

def load(path="imdb_top_1000.csv"):
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(Fore.RED + f"Failed to load '{path}': {e}")
        sys.exit(1)
    df = df.fillna("")
    df["combined"] = (df.get("Genre", "") + " " + df.get("Overview", "")).str.strip()
    df["overview_sentiment"] = df["Overview"].apply(lambda t: TextBlob(t).sentiment.polarity if t else 0.0)
    df["rating"] = pd.to_numeric(df.get("Rating", df.get("IMDb Rating", "")), errors="coerce").fillna(0.0)
    return df

movies = load()

tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["combined"].values)
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

def spinner(text="Processing", seconds=1.2):
    chars = "|/-\\"
    end = time.time() + seconds
    i = 0
    while time.time() < end:
        print(Fore.CYAN + f"\r{text} {chars[i % len(chars)]}", end="", flush=True)
        time.sleep(0.08)
        i += 1
    print("\r" + " " * (len(text) + 3), end="\r")

def list_genres():
    all_genres = set()
    for g in movies.get("Genre", "").str.split(","):
        if isinstance(g, list):
            for gg in g:
                all_genres.add(gg.strip())
    all_genres = sorted(x for x in all_genres if x)
    print(Fore.YELLOW + "Available genres:")
    print(Fore.GREEN + ", ".join(all_genres) if all_genres else Fore.MAGENTA + "No genres found")

def classify_mood(text):
    p = TextBlob(text).sentiment.polarity
    if p > 0.25:
        return "positive"
    if p < -0.25:
        return "negative"
    return "neutral"

def filter_by_genre(df, genre):
    if not genre:
        return df
    genre = genre.lower().strip()
    mask = df["Genre"].str.lower().str.contains(genre, na=False)
    return df[mask]

def filter_by_mood(df, mood):
    if mood == "positive":
        return df[df["overview_sentiment"] > 0.15]
    if mood == "negative":
        return df[df["overview_sentiment"] < -0.15]
    return df[(df["overview_sentiment"] >= -0.15) & (df["overview_sentiment"] <= 0.15)]

def top_similar_movies(idx, candidates_idx, top_n=8):
    sims = list(enumerate(cosine_sim[idx]))
    sims = [(i, score) for i, score in sims if i in set(candidates_idx) and i != idx]
    sims.sort(key=lambda x: x[1], reverse=True)
    return [i for i, _ in sims[:top_n]]

def show_recs(df_slice):
    if df_slice.empty:
        print(Fore.MAGENTA + "No recommendations found.")
        return
    for _, row in df_slice.iterrows():
        emoji = "😊" if row["overview_sentiment"] > 0.2 else ("😢" if row["overview_sentiment"] < -0.2 else "🎬")
        title = row.get("Title") or row.get("Movie") or row.get("name") or "Unknown"
        rating = f"{row.get('rating'):.1f}" if "rating" in row else "N/A"
        print(Fore.GREEN + f"{emoji} {title} | Rating: {rating} | Genre: {row.get('Genre','-')}")
        ov = row.get("Overview", "")
        if ov:
            snippet = ov if len(ov) <= 140 else ov[:137] + "..."
            print(Fore.WHITE + f"    {snippet}")
        print(Style.DIM + "-"*60)

def recommend_flow():
    spinner("Warming up the recommender", 0.8)
    print(Fore.CYAN + "Tell me a genre (or press enter to skip):")
    genre = input(Fore.YELLOW + "You: ").strip()
    candidates = filter_by_genre(movies, genre)

    print(Fore.CYAN + "Describe your mood or paste a sample sentence (optional):")
    mood_text = input(Fore.YELLOW + "You: ").strip()
    mood = classify_mood(mood_text) if mood_text else None
    if mood:
        spinner("Analyzing mood", 0.8)
        candidates = filter_by_mood(candidates, mood)

    print(Fore.CYAN + "Minimum rating threshold? (press enter for 0.0)")
    try:
        r = float(input(Fore.YELLOW + "You: ").strip() or 0.0)
    except:
        r = 0.0
    candidates = candidates[candidates["rating"] >= r]

    print(Fore.CYAN + "Do you have a seed movie or keyword to base recommendations on? (optional)")
    seed = input(Fore.YELLOW + "You: ").strip()
    if seed:
        spinner("Finding similar titles", 0.9)
        seed = seed.lower()
        idxs = movies[movies["Title"].str.lower().str.contains(seed, na=False)].index.tolist()
        if not idxs:
            # try overview match
            idxs = movies[movies["Overview"].str.lower().str.contains(seed, na=False)].index.tolist()
        if idxs:
            chosen_idx = idxs[0]
            candidate_idxs = candidates.index.tolist()
            best = top_similar_movies(chosen_idx, candidate_idxs, top_n=8)
            recs = movies.loc[best]
            show_recs(recs)
            return
        else:
            print(Fore.MAGENTA + "No exact seed found; falling back to top picks.")

    spinner("Selecting recommendations", 0.7)
    sample = candidates.sample(n=min(8, len(candidates)), random_state=random.randint(0,999)) if not candidates.empty else pd.DataFrame()
    show_recs(sample)

def quick_ai_recommend():
    spinner("Thinking like a travel buddy for movies", 1.0)
    prompts = [
        "I need something uplifting to watch tonight.",
        "I'm in the mood for a serious drama.",
        "Surprise me with a cult classic.",
        "Something with thrilling twists."
    ]
    prompt = random.choice(prompts)
    mood = classify_mood(prompt)
    candidates = filter_by_mood(movies, mood)
    candidates = candidates[candidates["rating"] >= 6.5]
    top = candidates.sort_values("rating", ascending=False).head(6)
    print(Fore.CYAN + f"AI prompt used: '{prompt}'")
    show_recs(top)

def main_loop():
    print(Fore.CYAN + "Welcome to MovieFinder 🎥")
    print(Fore.YELLOW + "Type 'genres' to list genres, 'rec' to get recommendations, 'ai' for a surprise, 'exit' to quit.")
    while True:
        cmd = input(Fore.YELLOW + "\nCommand: ").strip().lower()
        if cmd in ("exit", "quit", "q"):
            print(Fore.CYAN + "Bye! Enjoy your movies 🍿")
            break
        if cmd in ("genres", "g"):
            list_genres()
        elif cmd in ("rec", "recommend", "r"):
            recommend_flow()
        elif cmd == "ai":
            quick_ai_recommend()
        elif cmd in ("help", "h"):
            print(Fore.YELLOW + "Commands: genres | rec | ai | help | exit")
        else:
            print(Fore.MAGENTA + "Unknown command. Try 'help'.")

if __name__ == "__main__":
    main_loop()
