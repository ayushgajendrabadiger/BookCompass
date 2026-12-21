import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import sqlite3
from io import BytesIO
import requests
from PIL import Image
from html import escape
from urllib.parse import quote_plus
import hashlib


@st.cache_data(show_spinner=False, ttl=86400)
def fetch_cover_image(isbn, title="", author=""):
    """Try common cover sources and cache both found and missing results."""
    import re

    isbn = str(isbn or "").strip()
    title = str(title or "").strip()
    author = str(author or "").strip()
    valid_isbn = isbn and isbn.lower() not in ("nan", "none", "")

    def valid_image_response(response):
        if response.status_code != 200 or not response.headers.get("Content-Type", "").startswith("image/"):
            return None
        try:
            with Image.open(BytesIO(response.content)) as image:
                image.verify()
            return response.content
        except (OSError, ValueError):
            return None

    # First try Open Library's ISBN endpoint (quick, and useful for exact editions).
    if valid_isbn:
        try:
            response = requests.get(
                f"https://covers.openlibrary.org/b/isbn/{isbn}-M.jpg?default=false",
                timeout=2,
                headers={"User-Agent": "BookVerse/1.0"},
            )
            image_bytes = valid_image_response(response)
            if image_bytes:
                return image_bytes
        except requests.RequestException:
            pass

    # Search with several title variants. Dataset titles sometimes contain commentary,
    # subtitles, or punctuation that prevents an exact match.
    clean_title = re.sub(r"^[^:]+['’]s\s+", "", title, flags=re.IGNORECASE).strip()
    main_title = clean_title.split(":", 1)[0].strip()
    queries = []
    if valid_isbn:
        queries.append(f"isbn:{isbn}")
    if title and author:
        queries.append(f'intitle:"{title}" inauthor:"{author}"')
    if main_title and author:
        queries.append(f'intitle:"{main_title}" inauthor:"{author}"')
    if main_title:
        queries.append(main_title)
    if title and title != main_title:
        queries.append(title)

    seen_queries = set()
    seen_urls = set()
    for query in queries:
        if not query or query in seen_queries:
            continue
        seen_queries.add(query)
        try:
            api = requests.get(
                "https://www.googleapis.com/books/v1/volumes",
                params={"q": query, "maxResults": 8, "printType": "books"},
                timeout=2.5,
            )
            if not api.ok:
                continue
            for item in api.json().get("items", []):
                links = item.get("volumeInfo", {}).get("imageLinks", {})
                image_url = links.get("thumbnail") or links.get("smallThumbnail")
                if not image_url:
                    continue
                image_url = image_url.replace("http://", "https://")
                if image_url in seen_urls:
                    continue
                seen_urls.add(image_url)
                try:
                    image_response = requests.get(
                        image_url, timeout=2.5,
                        headers={"User-Agent": "BookVerse/1.0"},
                    )
                    image_bytes = valid_image_response(image_response)
                    if image_bytes:
                        return image_bytes
                except requests.RequestException:
                    continue
        except (requests.RequestException, ValueError):
            continue
    return None


def show_book_cover(isbn, width=150, title="", author=""):
    """Show a real cover if available; otherwise show a designed title-card cover."""
    title_text = str(title or "Untitled").strip()
    author_text = str(author or "BookVerse Library").strip()
    image_bytes = fetch_cover_image(str(isbn or "").strip(), title_text, author_text)
    if image_bytes:
        st.image(image_bytes, width=width)
        return

    # Some editions have no public cover image. Show a polished local fallback
    # instead of a broken image or the text 'Cover not found'.
    safe_title = escape(title_text)
    safe_author = escape(author_text)
    # Give each fallback its own book-jacket palette instead of repeating one design.
    palettes = [
        ("#264653", "#2a9d8f", "#e9c46a"),
        ("#5b2333", "#a44a3f", "#e7b98b"),
        ("#283618", "#606c38", "#dda15e"),
        ("#352f44", "#5d536b", "#b9a7c9"),
        ("#17324d", "#315c70", "#e0b589"),
        ("#6d597a", "#b56576", "#f2c6a0"),
        ("#3d405b", "#81b29a", "#f2cc8f"),
        ("#4a4238", "#8a7968", "#d9c7a3"),
    ]
    palette_index = int(hashlib.sha256((title_text + author_text).encode("utf-8")).hexdigest()[:8], 16) % len(palettes)
    dark, mid, accent = palettes[palette_index]
    st.markdown(
        f"""<div style="width:{width}px;height:{int(width * 1.4)}px;max-width:100%;
        box-sizing:border-box;margin:0 auto 8px;padding:16px 12px;border-radius:5px 12px 12px 5px;
        display:flex;flex-direction:column;align-items:center;justify-content:space-between;
        text-align:center;color:#fffdf7;background:linear-gradient(145deg,{dark} 0%,{mid} 72%,{dark} 100%);
        border-left:5px solid {accent};outline:1px solid rgba(255,255,255,.35);outline-offset:-7px;
        box-shadow:0 7px 16px rgba(41,58,50,.17);position:relative;overflow:hidden;">
          <div style="font-family:Georgia,serif;font-size:10px;letter-spacing:2.2px;font-weight:700;color:{accent};">BOOKVERSE · READER EDITION</div>
          <div style="font-family:Georgia,'Times New Roman',serif;font-size:clamp(14px, 1.5vw, 21px);font-weight:700;line-height:1.22;overflow-wrap:anywhere;padding:0 3px;">{safe_title}</div>
          <div style="width:34px;height:2px;background:{accent};margin:3px 0 5px;"></div>
          <div style="font-family:Georgia,serif;font-size:11px;line-height:1.3;opacity:.96;overflow-wrap:anywhere;">{safe_author}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def order_link(title, author="", isbn=""):
    """Build an Amazon India search link for the selected book."""
    title_text = "" if pd.isna(title) else str(title).strip()
    author_text = "" if pd.isna(author) else str(author).strip()
    isbn_text = "" if pd.isna(isbn) else str(isbn).strip()
    query = " ".join(x for x in (title_text, author_text) if x).strip()
    order_query = isbn_text if isbn_text and isbn_text.lower() not in ("nan", "none") else query
    return "https://www.amazon.in/s?k=" + quote_plus(order_query)

# ==============================
# DATABASE SETUP
# ==============================

def create_database():
    conn = sqlite3.connect("bookverse.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS favourites (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_title TEXT NOT NULL,
            author TEXT,
            UNIQUE(book_title, author)
        )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reviews (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        book_title TEXT NOT NULL,
        author TEXT,
        rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
        review TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


create_database()

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="BookVerse | Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

def reader_notice(message):
    st.markdown(
        f"""
        <div style="
            background: #e7eee6;
            color: #293a32;
            border: 1px solid #b8c7b7;
            border-radius: 13px;
            padding: 16px;
        ">
            {message}
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
/* Calm, bookish palette: warm paper, sage green and soft olive */
:root {
    --paper: #f7f6f0;
    --surface: #fffefa;
    --ink: #293a32;
    --muted: #68766d;
    --sage: #718b78;
    --sage-dark: #526b59;
    --sage-pale: #e7eee6;
    --border: #e0e5dc;
    --accent: #c58b54;
    --accent-pale: #f5eadc;
}

.stApp {
    background: var(--paper);
    color: var(--ink);
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1320px;
}

/* Reduce extra vertical space between dashboard metrics and discovery */
[data-testid="stMetric"] {
    margin-bottom: 0 !important;
}
[data-testid="stHorizontalBlock"] {
    gap: 0.8rem;
}
.block-container [data-testid="stVerticalBlock"] {
    gap: 0.75rem;
}
/* Keep the small footer close to the next section. */
[data-testid="stCaptionContainer"] {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
}

/* Quiet, welcoming hero */
.hero {
    background: linear-gradient(125deg, #314b3b 0%, #526b59 72%, #718b78 100%);
    padding: 38px 42px;
    border-radius: 24px;
    color: #fffefa;
    margin-bottom: 24px;
    box-shadow: 0 12px 30px rgba(41, 58, 50, 0.14);
    border: 1px solid rgba(255, 254, 250, 0.16);
    position: relative;
    overflow: hidden;
}
.hero:after {
    content: "❧";
    position: absolute;
    right: 28px;
    bottom: -38px;
    font-size: 150px;
    line-height: 1;
    color: rgba(255, 254, 250, 0.09);
    pointer-events: none;
}
.hero h1 {
    color: #fffefa !important;
    font-size: clamp(30px, 4vw, 44px);
    font-weight: 760;
    letter-spacing: -0.8px;
    line-height: 1.15;
    margin-bottom: 12px;
}
.hero p {
    color: #f1f4ec !important;
    font-size: 17px;
    line-height: 1.7;
    max-width: 720px;
    margin-bottom: 0;
}
.hero-kicker {
    color: #f1d9b9;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-size: 11px;
    font-weight: 750;
    margin-bottom: 12px;
}

/* Keep search boxes light and readable instead of black */
[data-testid="stTextInput"] input,
[data-testid="stTextInput"] input:focus,
[data-testid="stSidebar"] [data-testid="stTextInput"] input {
    background-color: #ffffff !important;
    color: #243247 !important;
    -webkit-text-fill-color: #243247 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
}
[data-testid="stTextInput"] input::placeholder {
    color: #64748b !important;
    -webkit-text-fill-color: #64748b !important;
    opacity: 1 !important;
}
[data-testid="stTextInput"] label {
    color: #243247 !important;
}

/* Book cards and images */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border: 1px solid var(--border) !important;
    border-radius: 18px !important;
    padding: 16px 16px 12px 16px;
    box-shadow: 0 4px 14px rgba(48, 62, 50, 0.045);
}
.book-card {
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 18px;
    box-shadow: 0 4px 16px rgba(48, 62, 50, 0.045);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.book-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 9px 22px rgba(48, 62, 50, 0.085);
}
.stImage img { border-radius: 9px; }

h1, h2, h3, h4 {
    color: #34483b;
    font-weight: 700;
    letter-spacing: -0.25px;
}
h2 { margin-top: 0.35rem; }
[data-testid="stSubheader"] {
    padding-bottom: 0.15rem;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    box-shadow: 0 8px 22px rgba(48, 62, 50, 0.08);
}
[data-testid="stImage"] img {
    object-fit: contain;
}
[data-testid="stAlert"] {
    border-radius: 13px;
}
[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: var(--sage-dark) !important;
}
.stApp, .stApp p, .stApp label, .stApp li {
    color: var(--ink);
}

/* Reduce extra vertical whitespace between sections */
[data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] {
    gap: 0.65rem;
}
[data-testid="stElementContainer"] {
    margin-bottom: 0.15rem;
}

/* Soft metric panels */
[data-testid="stMetric"] {
    background: var(--surface);
    color: var(--ink);
    padding: 12px 15px;
    border: 1px solid var(--border);
    border-radius: 16px;
    box-shadow: 0 3px 12px rgba(48, 62, 50, 0.035);
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
    color: var(--ink) !important;
}

/* Buttons */
.stButton > button {
    background: #fffefa;
    color: var(--sage-dark);
    border-radius: 12px;
    border: 1px solid #b8c7b7;
    padding: 9px 18px;
    font-weight: 650;
    transition: all 0.2s ease;
    box-shadow: 0 2px 5px rgba(48, 62, 50, 0.035);
}
.stButton > button:hover {
    background: var(--sage-pale);
    border-color: var(--sage);
    color: #34483b;
}
.stFormSubmitButton button {
    background: var(--sage-dark) !important;
    color: #fffefa !important;
    border: none !important;
    border-radius: 11px !important;
    padding: 10px 24px !important;
    font-weight: 600 !important;
    transition: all 0.25s ease !important;
}
.stFormSubmitButton button:hover {
    background: #425a49 !important;
    color: #fffefa !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(67, 87, 70, 0.18);
}
.stFormSubmitButton button p { color: #fffefa !important; }

/* Ordering links: keep them light and peaceful, not black */
.stLinkButton a, a[data-testid="stLinkButton"] {
    background: #fffefa !important;
    color: #526b59 !important;
    border: 1px solid #b8c7b7 !important;
    border-radius: 11px !important;
    font-weight: 600 !important;
}
.stLinkButton a:hover, a[data-testid="stLinkButton"]:hover {
    background: #e7eee6 !important;
    color: #34483b !important;
    border-color: #718b78 !important;
}
.stLinkButton a p, a[data-testid="stLinkButton"] p {
    color: #526b59 !important;
}

/* Inputs */
.stTextInput input, .stNumberInput input, .stTextArea textarea {
    background: #fffefa !important;
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
    border: 1px solid #cbd5c8 !important;
    border-radius: 11px !important;
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {
    color: #89948a !important;
    opacity: 1 !important;
}
.stSelectbox div[data-baseweb="select"] {
    background: #fffefa !important;
    color: var(--ink) !important;
    border-radius: 11px;
}
.stSelectbox div[data-baseweb="select"] * { color: var(--ink); }

/* Small editorial details for a more handcrafted, bookshop feel */
[data-testid="stMarkdownContainer"] p { line-height: 1.65; }
[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    background: rgba(255,254,250,.72);
}
.stRadio [role="radiogroup"] { gap: .4rem; }
.stButton > button:focus, .stLinkButton a:focus {
    outline: 2px solid var(--sage) !important;
    outline-offset: 2px !important;
}
@media (max-width: 768px) {
    .hero { padding: 27px 23px; border-radius: 18px; }
    .hero p { font-size: 15px; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}

/* Soft sage sidebar */
section[data-testid="stSidebar"] {
    background: #eef1e8 !important;
    border-right: 1px solid #dce3d8;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: var(--ink);
}
section[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #e0e9dc;
    border: 1px solid #d2dfcf;
    border-radius: 13px;
}

hr { border-color: #dce3d8; }
.stProgress > div > div > div { background: var(--sage); }
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
}
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 13px;
}
.stCaption, [data-testid="stCaptionContainer"] { color: var(--muted); }
a { color: var(--sage-dark); }
.stCheckbox label, .stRadio label { color: var(--ink); }
[data-testid="stHeader"], [data-testid="stToolbar"] {
    background: var(--paper) !important;
}
/* Make Streamlit info boxes readable */
[data-testid="stAlert"],
[data-testid="stAlert"] [data-baseweb="notification"] {
    background: #e7eee6 !important;
    border: 1px solid #b8c7b7 !important;
}

[data-testid="stAlert"],
[data-testid="stAlert"] * {
    color: #293a32 !important;
    -webkit-text-fill-color: #293a32 !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD THE REAL DATASET
# ==========================================

@st.cache_data
def load_books():
    BASE_DIR = Path(__file__).resolve().parent
    books = pd.read_csv(
    BASE_DIR / "books.csv",
    engine="python",
    on_bad_lines="warn"
)

    # Remove spaces from column names
    books.columns = books.columns.str.strip()

    # Clean text columns
    for column in ["title", "authors", "publisher", "language_code"]:
        if column in books.columns:
            books[column] = books[column].fillna("").astype(str).str.strip()

    # Remove rows without a title
    books = books[books["title"] != ""]

    # Remove duplicate book titles
    books = books.drop_duplicates(subset=["title"])

    # Convert rating columns to numbers
    for column in [
        "average_rating",
        "ratings_count",
        "text_reviews_count"
    ]:
        if column in books.columns:
            books[column] = pd.to_numeric(
                books[column],
                errors="coerce"
            ).fillna(0)

    # Prepare recommendation text
    books["authors"] = books["authors"].replace("", "Unknown author")

    books["recommendation_text"] = (
        books["title"].fillna("") + " " +
        books["authors"].fillna("") + " " +
        books["publisher"].fillna("")
    )

    books = books.reset_index(drop=True)

    return books


try:
    books = load_books()

except FileNotFoundError:
    st.error(
        "books.csv was not found. "
        "Please place it in the same folder as this Python file."
    )
    st.stop()

except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

if books.empty:
    st.error("The dataset contains no usable book records.")
    st.stop()

# ==========================================
# 4. CREATE THE RECOMMENDATION MODEL
# ==========================================

@st.cache_resource
def build_model(text_data):
    """Build and cache the TF-IDF matrix without creating a huge all-pairs matrix."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        dtype=float,
    )
    return vectorizer.fit_transform(text_data)


similarity = build_model(
    tuple(books["recommendation_text"].tolist())
)

# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:
    st.title("📚 BookVerse")

    st.write("Discover your next favourite book!")

    st.divider()

    search_title = st.text_input(
        "🔍 Search books",
        placeholder="Enter a book title...",
        key="search_title"
    )

    # Helpful popular-title suggestions for users who don't know what to search.
    st.caption("💡 Not sure what to read? Try a popular book:")
    popular_source = books.copy()
    if "ratings_count" in popular_source.columns:
        popular_source["ratings_count"] = pd.to_numeric(
            popular_source["ratings_count"], errors="coerce"
        ).fillna(0)
        popular_source = popular_source.sort_values(
            "ratings_count", ascending=False
        )
    popular_titles = (
        popular_source["title"].dropna().astype(str).str.strip()
        .loc[lambda titles: titles.ne("")]
        .drop_duplicates().head(5).tolist()
    )

    for index, title in enumerate(popular_titles):
        st.button(
            f"📖 {title}",
            key=f"popular_search_{index}",
            use_container_width=True,
            on_click=lambda chosen_title=title: st.session_state.update(
                search_title=chosen_title
            )
        )

    if "language_code" in books.columns:
        languages = sorted([
            language
            for language in books["language_code"].unique()
            if language
        ])

        selected_language = st.selectbox(
            "🌐 Filter by language",
            ["All Languages"] + languages
        )
    else:
        selected_language = "All Languages"

    st.divider()

    st.info("Pick a book to see similar reads.")

# ==========================================
# 6. HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-kicker">A little corner for curious readers</div>
    <h1>Find Your Next Book</h1>
    <p>
        Browse the collection, see what other readers rate highly,
        and find your next read one book at a time.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 7. FILTER THE BOOKS
# ==========================================

filtered_books = books.copy()

if selected_language != "All Languages":
    filtered_books = filtered_books[
        filtered_books["language_code"] == selected_language
    ]

if search_title:
    filtered_books = filtered_books[
        filtered_books["title"].str.contains(
            search_title,
            case=False,
            na=False,
            regex=False
        )
    ]

# ==========================================
# 8. DASHBOARD METRICS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("📚 Total Books", f"{len(books):,}")

with col2:
    st.metric("⭐ Average Rating", f"{books['average_rating'].mean():.2f}/5")

with col3:
    st.metric("🔎 Matching Books", f"{len(filtered_books):,}")

# ==========================================
# GENRE-BASED BOOK DISCOVERY
# ==========================================

st.subheader("🎭 Find a mood, find a book")

st.caption("Pick a category and browse a few books to get you started.")

def guess_genre(title):
    title = str(title).lower()

    genre_keywords = {
        "Fantasy": [
            "harry potter", "hobbit", "lord of the rings",
            "dragon", "magic", "wizard", "fantasy"
        ],
        "Romance": [
            "love", "romance", "pride and prejudice",
            "twilight", "notebook"
        ],
        "Mystery & Thriller": [
            "mystery", "detective", "murder", "crime",
            "sherlock", "da vinci code", "thriller"
        ],
        "Science Fiction": [
            "science fiction", "dune", "robot",
            "space", "galaxy", "foundation"
        ],
        "Horror": [
            "horror", "dracula", "frankenstein",
            "vampire", "ghost"
        ],
        "Classics": [
            "great gatsby", "animal farm",
            "1984", "jane eyre", "oliver twist"
        ]
    }

    for genre, keywords in genre_keywords.items():
        if any(keyword in title for keyword in keywords):
            return genre

    return "Other"

genre_books = books.copy()

genre_books["estimated_genre"] = genre_books["title"].apply(
    guess_genre
)

selected_genre = st.selectbox(
    "Choose a genre:",
    [
        "All Genres",
        "Fantasy",
        "Romance",
        "Mystery & Thriller",
        "Science Fiction",
        "Horror",
        "Classics",
        "Other"
    ]
)

if selected_genre == "All Genres":
    genre_results = genre_books
else:
    genre_results = genre_books[
        genre_books["estimated_genre"] == selected_genre
    ]

st.write(f"📚 Books found: {len(genre_results):,}")

if not genre_results.empty:
    genre_results = genre_results.sort_values(
        by=["average_rating", "ratings_count"],
        ascending=[False, False]
    ).head(6)

    genre_columns = st.columns(3)

    for i, (_, book) in enumerate(genre_results.iterrows()):
        with genre_columns[i % 3]:

            isbn13 = str(book.get("isbn13", "")).strip()
            isbn10 = str(book.get("isbn", "")).strip()

            if isbn13.endswith(".0"):
                isbn13 = isbn13[:-2]

            if isbn10.endswith(".0"):
                isbn10 = isbn10[:-2]

            if isbn13 and isbn13.lower() not in ("nan", "none"):
                isbn = isbn13
            elif isbn10 and isbn10.lower() not in ("nan", "none"):
                isbn = isbn10
            else:
                isbn = ""

            if isbn:
                cover_url = (
                    "https://covers.openlibrary.org/b/isbn/"
                    f"{isbn}-M.jpg?default=false"
                )
                show_book_cover(isbn, width=150, title=book.get("title", ""), author=book.get("authors", ""))

            st.markdown(f"**{book['title']}**")
            book_author = book.get("authors", "Unknown author")
            st.write(f"✍️ {book_author or 'Unknown author'}")
            st.write(f"⭐ {book['average_rating']:.2f}/5")
else:
    st.info("No books found in this category.")

# ==========================================
# TOP-RATED BOOKS SECTION
# ==========================================

st.divider()
st.subheader("⭐ Reader favourites")

st.caption("Highly rated books with at least 100 reader ratings.")

top_books = books[books["ratings_count"] >= 100].copy()

top_books = top_books.sort_values(
    by=["average_rating", "ratings_count"],
    ascending=[False, False]
).head(6)

if not top_books.empty:
    columns = st.columns(3)

    for i, (_, book) in enumerate(top_books.iterrows()):
        with columns[i % 3]:

            isbn13 = str(book.get("isbn13", "")).strip()
            isbn10 = str(book.get("isbn", "")).strip()

            if isbn13.endswith(".0"):
                isbn13 = isbn13[:-2]

            if isbn10.endswith(".0"):
                isbn10 = isbn10[:-2]

            if isbn13 and isbn13.lower() not in ("nan", "none"):
                isbn = isbn13
            elif isbn10 and isbn10.lower() not in ("nan", "none"):
                isbn = isbn10
            else:
                isbn = ""

            if isbn:
                cover_url = (
                    "https://covers.openlibrary.org/b/isbn/"
                    f"{isbn}-M.jpg?default=false"
                )
                show_book_cover(isbn, width=150, title=book.get("title", ""), author=book.get("authors", ""))
            else:
                st.markdown("📚 Cover unavailable")

            st.markdown(f"**{book['title']}**")
            book_author = book.get("authors", "Unknown author")
            st.write(f"✍️ {book_author or 'Unknown author'}")
            st.write(f"⭐ {book['average_rating']:.2f}/5")
            st.write(f"👥 {int(book['ratings_count']):,} ratings")
else:
    st.info("No highly rated books were found.")

st.divider()

# ==========================================
# 9. BOOK SEARCH RESULTS
# ==========================================

st.subheader("🔍 Search the collection")

if filtered_books.empty:
    st.warning("No books found. Try a different title or language.")
    st.stop()

# ==========================================
# SORTING OPTIONS
# ==========================================

sort_option = st.selectbox(
    "Sort books by:",
    [
        "Highest Rating",
        "Most Popular",
        "Title A-Z"
    ],
    key="book_sort_option"
)

if sort_option == "Highest Rating":
    filtered_books = filtered_books.sort_values(
        by=["average_rating", "ratings_count"],
        ascending=[False, False]
    )

elif sort_option == "Most Popular":
    filtered_books = filtered_books.sort_values(
        by="ratings_count",
        ascending=False
    )

elif sort_option == "Title A-Z":
    filtered_books = filtered_books.sort_values(
        by="title",
        ascending=True
    )
    
book_options = {
    f"{row['title']} — {row['authors']}": int(index)
    for index, row in filtered_books.iterrows()
}

selected_label = st.selectbox(
    "Select a book:",
    list(book_options.keys())
)

book_index = book_options[selected_label]
selected_book = books.loc[book_index]

# ==========================================
# 10. SELECTED BOOK DETAILS
# ==========================================

st.divider()

st.subheader("📖 Book Details")

detail_col1, detail_col2 = st.columns([1, 2])

with detail_col1:
    # Get ISBN numbers from the selected book
    isbn13 = str(selected_book.get("isbn13", "")).strip()
    isbn10 = str(selected_book.get("isbn", "")).strip()

    # Clean ISBN values
    if isbn13.endswith(".0"):
        isbn13 = isbn13[:-2]

    if isbn10.endswith(".0"):
        isbn10 = isbn10[:-2]

    # Prefer ISBN-13, then use ISBN-10
    if isbn13 and isbn13.lower() not in ("nan", "none"):
        isbn = isbn13
    elif isbn10 and isbn10.lower() not in ("nan", "none"):
        isbn = isbn10
    else:
        isbn = ""

    # Display the actual book cover
    if isbn:
        cover_url = (
            f"https://covers.openlibrary.org/b/isbn/"
            f"{isbn}-L.jpg?default=false"
        )

        show_book_cover(isbn, width=250, title=selected_book.get("title", ""), author=selected_book.get("authors", ""))
    else:
        st.markdown(
            """
            <div style="
                background: #e7eee6;
                padding: 45px 15px;
                border: 1px solid #dce3d8;
                border-radius: 15px;
                text-align: center;
                color: #293a32;
            ">
                <div style="font-size: 65px;">📚</div>
                <div style="font-size: 18px; font-weight: bold;">
                    BookVerse
                </div>
                <p>Cover unavailable</p>
            </div>
            """,
            unsafe_allow_html=True
        )

with detail_col2:
    st.markdown(f"### {selected_book['title']}")

    st.write(
        f"**Author:** {selected_book['authors'] or 'Unknown author'}"
    )

    st.write(
        f"**Average rating:** "
        f"{selected_book['average_rating']:.2f}/5 ⭐"
    )

    st.write(
        f"**Number of ratings:** "
        f"{int(selected_book['ratings_count']):,}"
    )

    if "publisher" in books.columns:
        st.write(
            f"**Publisher:** "
            f"{selected_book['publisher'] or 'Unknown'}"
        )

    if "publication_date" in books.columns:
        st.write(
            f"**Publication date:** "
            f"{selected_book['publication_date'] or 'Unknown'}"
        )

    if "num_pages" in books.columns:
        st.write(
            f"**Pages:** {selected_book['num_pages']}"
        )

# Purchase options are shown only for the book selected in Find a Book.
selected_title = str(selected_book["title"]).strip()
selected_author = str(selected_book.get("authors", "") or "").strip()
order_url = order_link(selected_title, selected_author, isbn)
store_query = quote_plus(" ".join(x for x in (selected_title, selected_author) if x))
compare_url = f"https://www.google.com/search?tbm=shop&q={store_query}"
st.markdown("#### 🛒 Where to find this book")
store_col1, store_col2 = st.columns(2)
with store_col1:
    st.link_button("🛍️ Purchase on Amazon", order_url, use_container_width=True)
with store_col2:
    st.link_button("🔎 Compare Prices on Other Stores", compare_url, use_container_width=True)

# ==========================================
# 11. RECOMMEND SIMILAR BOOKS
# ==========================================

st.divider()

def get_user_rating(book_title, author):
    conn = sqlite3.connect("bookverse.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT AVG(rating), COUNT(*)
        FROM reviews
        WHERE book_title = ? AND author = ?
    """, (str(book_title), str(author)))

    result = cursor.fetchone()
    conn.close()

    average_rating = result[0]
    total_reviews = result[1]

    if average_rating is None:
        return "⭐ No user ratings yet"

    return f"⭐ {average_rating:.1f}/5 ({total_reviews} reviews)"

st.subheader("✨ You might also like")

st.caption("These picks are based on similarities in book titles, authors, and publisher information.")

# Calculate similarity only for the selected book.
# This avoids calculating/storing similarities for every pair of books at startup.
selected_vector = similarity[book_index]
book_scores = (selected_vector @ similarity.T).toarray().ravel()
scores = list(enumerate(book_scores))

# Sort by similarity
scores = sorted(
    scores,
    key=lambda item: item[1],
    reverse=True
)

recommendations = []

for index, score in scores:

    # Skip the selected book
    if index == book_index:
        continue

    # Skip books with no meaningful similarity
    if score <= 0:
        continue

    recommended_book = books.iloc[index]

    # Skip books without a valid rating
    if recommended_book["average_rating"] <= 0:
        continue

    # Adjust score using the book rating
    rating_factor = recommended_book["average_rating"] / 5

    final_score = score * (0.8 + 0.2 * rating_factor)

    recommendations.append((index, final_score))

# Sort by adjusted score
recommendations.sort(
    key=lambda item: item[1],
    reverse=True
)

# Keep the top 6 recommendations
recommendations = recommendations[:6]

if recommendations:
    for start in range(0, len(recommendations), 3):
        row_books = recommendations[start:start + 3]
        columns = st.columns(3, gap="large")

        for column, (index, score) in zip(columns, row_books):
            recommended_book = books.iloc[index]

            with column:
                # Clean ISBN numbers
                isbn13 = str(
                    recommended_book.get("isbn13", "")
                ).strip()

                isbn10 = str(
                    recommended_book.get("isbn", "")
                ).strip()

                if isbn13.endswith(".0"):
                    isbn13 = isbn13[:-2]

                if isbn10.endswith(".0"):
                    isbn10 = isbn10[:-2]

                # Choose a valid ISBN
                if isbn13 and isbn13.lower() not in ("nan", "none", ""):
                    isbn = isbn13
                elif isbn10 and isbn10.lower() not in ("nan", "none", ""):
                    isbn = isbn10
                else:
                    isbn = ""

                # Use a native Streamlit container so card styling stays stable.
                with st.container(border=True):

                    # Center the book cover
                    if isbn:
                        cover_url = (
                            "https://covers.openlibrary.org/b/isbn/"
                            f"{isbn}-M.jpg?default=false"
                        )

                        left, center, right = st.columns([1, 2, 1])

                        with center:
                            show_book_cover(isbn, width=150, title=recommended_book.get("title", ""), author=recommended_book.get("authors", ""))
                    else:
                        st.markdown(
                            "<div style='text-align:center;font-size:65px;'>📘</div>",
                            unsafe_allow_html=True
                        )
                        st.caption("Cover unavailable")

                    # Book title
                    st.markdown(
                        f"""
                        <div style="
                            text-align: center;
                            font-size: 18px;
                            font-weight: 700;
                            color: #293a32;
                            min-height: 55px;
                            padding-top: 8px;
                        ">
                            {escape(str(recommended_book['title']))}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # Author
                    author = recommended_book.get("authors", "Unknown author")

                    if pd.isna(author) or not str(author).strip():
                        author = "Unknown author"

                    st.markdown(
                        f"<p style='text-align:center;color:#68766d;'>✍️ {escape(str(author))}</p>",
                        unsafe_allow_html=True
                    )

                    # Rating
                    rating = float(recommended_book["average_rating"])

                    st.markdown(
                        f"""
                        <div style="
                            text-align: center;
                            background: #e7eee6;
                            color: #1d4ed8;
                            border-radius: 10px;
                            padding: 9px;
                            font-weight: 600;
                        ">
                            ⭐ {rating:.2f} / 5.00
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # User rating from BookVerse reviews
                    user_rating_text = get_user_rating(
                        recommended_book["title"],
                        author
                    )

                    st.write(user_rating_text)

                    # Recommendation score
                    st.progress(
                        min(max(float(score), 0.0), 1.0),
                        text=f"Recommendation score: {score:.0%}"
                    )



else:
    st.info(
        "No similar books were found using the available information. "
        "Try selecting another book."
    )

# ==========================================
# 12. BROWSE BOOKS
# ==========================================

st.divider()

with st.expander("📚 Browse the full collection"):
    st.caption("Explore the available titles and sort through the collection above.")
    display_columns = [
        column for column in [
            "title",
            "authors",
            "average_rating",
            "ratings_count",
            "publisher"
        ]
        if column in filtered_books.columns
    ]

    st.dataframe(
        filtered_books[display_columns],
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 13. FOOTER
# ==========================================

st.caption("BookVerse  ·  Made for your next reading break")

# ==========================================
# 14. PERMANENT WISHLIST USING SQLITE
# ==========================================

def get_favourites():
    conn = sqlite3.connect("bookverse.db")
    cursor = conn.cursor()

    cursor.execute("""
        SELECT book_title, author
        FROM favourites
        ORDER BY id DESC
    """)

    favourite_books = cursor.fetchall()
    conn.close()

    return favourite_books

def add_favourite(title, author):
    conn = sqlite3.connect("bookverse.db")
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR IGNORE INTO favourites (book_title, author)
        VALUES (?, ?)
    """, (str(title), str(author)))

    added = cursor.rowcount > 0

    conn.commit()
    conn.close()

    return added

def remove_favourite(title, author):
    conn = sqlite3.connect("bookverse.db")
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM favourites
        WHERE book_title = ? AND author = ?
    """, (str(title), str(author)))

    conn.commit()
    conn.close()

with st.expander("❤️ My Favourite Books", expanded=False):
    if st.button("❤️ Add Selected Book to Favourites"):
        selected_book = books.loc[book_index]

        added = add_favourite(
            selected_book["title"],
            selected_book["authors"]
        )

        if added:
            st.success("Book added to your favourites!")
        else:
            st.info("This book is already in your favourites.")

    favourite_books = get_favourites()

    if favourite_books:
        for i, (title, author) in enumerate(favourite_books):
            st.write(f"📚 **{title}** — {author}")

            if st.button(
                f"❌ Remove {title}",
                key=f"remove_favourite_{i}"
            ):
                remove_favourite(title, author)
                st.rerun()
    else:
        st.info("You haven't added any favourite books yet.")

# ==========================================
# 15. BOOK RATINGS AND REVIEWS
# ==========================================

st.divider()
st.header("⭐ Book Ratings and Reviews")

st.write("Share your thoughts about a book!")

review_book = st.selectbox(
    "Choose a book to review:",
    books.index,
    format_func=lambda i: f"{books.loc[i, 'title']} — {books.loc[i, 'authors']}",
    key="review_book_select"
)

with st.form("book_review_form"):
    rating = st.slider(
        "Your rating",
        min_value=1,
        max_value=5,
        value=5
    )

    review_text = st.text_area("Write your review")

    submitted = st.form_submit_button("Submit Review")

    if submitted:
        if review_text.strip():
            conn = sqlite3.connect("bookverse.db")
            cursor = conn.cursor()

            selected_review_book = books.loc[review_book]

            cursor.execute("""
                INSERT INTO reviews
                (book_title, author, rating, review)
                VALUES (?, ?, ?, ?)
            """, (
                str(selected_review_book["title"]),
                str(selected_review_book["authors"]),
                rating,
                review_text.strip()
            ))

            conn.commit()
            conn.close()

            st.success("Your review has been saved! 🎉")
        else:
            st.warning("Please write a review before submitting.")

st.subheader("📖 Recent Reviews")

# ==========================================
# AVERAGE USER RATINGS
# ==========================================

st.subheader("⭐ Average User Ratings")

conn = sqlite3.connect("bookverse.db")

average_ratings = pd.read_sql_query("""
    SELECT
        book_title,
        author,
        ROUND(AVG(rating), 2) AS average_rating,
        COUNT(*) AS total_reviews
    FROM reviews
    GROUP BY book_title, author
    ORDER BY average_rating DESC
""", conn)

conn.close()

if not average_ratings.empty:
    for _, row in average_ratings.iterrows():
        st.write(f"📚 **{row['book_title']}**")
        st.write(f"✍️ Author: {row['author']}")
        st.write(
            f"⭐ Average Rating: {row['average_rating']} / 5 "
            f"({int(row['total_reviews'])} reviews)"
        )
        st.divider()
else:
    st.info("No ratings available yet. Be the first to review a book!")

conn = sqlite3.connect("bookverse.db")

reviews_df = pd.read_sql_query("""
    SELECT book_title, author, rating, review, created_at
    FROM reviews
    ORDER BY id DESC
    LIMIT 20
""", conn)

conn.close()

if not reviews_df.empty:
    for _, row in reviews_df.iterrows():
        st.markdown(f"### 📚 {row['book_title']}")
        st.write(f"**Author:** {row['author']}")
        st.write(f"**Rating:** {'⭐' * int(row['rating'])}")
        st.write(row["review"])
        st.caption(f"Submitted: {row['created_at']}")
        st.divider()
else:
    st.info("No reviews yet. Be the first to review a book!")
