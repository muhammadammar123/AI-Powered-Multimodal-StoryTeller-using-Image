"""
AI-Powered News Aggregation and Situation Analysis System
A console-based tool that fetches news from multiple sources,
processes and clusters articles, and generates AI-powered summaries.

Features:
- Custom topic input (any 1-5 words)
- Smart phrase search for better relevance
- Multiple LLM provider support (OpenAI, Groq, Ollama)
- Fallback extractive summarization (no LLM required)
- Rate limit handling with retry logic
"""

import os
import re
import hashlib
import time
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
import html

# Check and handle missing imports gracefully
try:
    import requests
except ImportError:
    print("❌ 'requests' not installed. Run: pip install requests")
    exit(1)

try:
    from dotenv import load_dotenv
except ImportError:
    print("⚠ 'python-dotenv' not installed. Using environment variables directly.")
    load_dotenv = lambda: None  # Dummy function

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import AgglomerativeClustering
    SKLEARN_AVAILABLE = True
except ImportError:
    print("⚠ 'scikit-learn' not installed. Clustering will be simplified.")
    SKLEARN_AVAILABLE = False

# LLM Providers - try to import each
OPENAI_AVAILABLE = False
GROQ_AVAILABLE = False

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    pass

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    pass


# ============================================================================
# SECTION 1: CONFIGURATION
# ============================================================================

# Load environment variables from .env file
load_dotenv()

# API Keys
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
GUARDIAN_KEY = os.getenv("GUARDIAN_KEY")
GNEWS_KEY = os.getenv("GNEWS_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # Free alternative!

# Settings
MAX_ARTICLES_PER_SOURCE = 100
SIMILARITY_THRESHOLD = 0.6
CLUSTER_DISTANCE_THRESHOLD = 1.0
TOP_STORIES_COUNT = 10

# LLM Settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")  # "openai", "groq", "ollama", "none", "auto"
OPENAI_MODEL = "gpt-4o-mini"
GROQ_MODEL = "llama-3.3-70b-versatile"  # Free!
OLLAMA_MODEL = "llama3"
OLLAMA_BASE_URL = "http://localhost:11434/v1"

# Retry settings
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds (will be multiplied for exponential backoff)

# Source credibility scores (for ranking)
SOURCE_CREDIBILITY = {
    "reuters": 1.0,
    "associated press": 1.0,
    "bbc": 1.0,
    "the guardian": 0.95,
    "new york times": 0.95,
    "washington post": 0.95,
    "cnn": 0.85,
    "bloomberg": 0.9,
    "techcrunch": 0.8,
    "wired": 0.8,
    "the verge": 0.8,
    "espn": 0.85,
    "sky sports": 0.85,
    "default": 0.6
}


# ============================================================================
# SECTION 2: DATA CLASSES
# ============================================================================

@dataclass
class Article:
    """Represents a single news article."""
    id: str
    title: str
    description: str
    content: str
    source: str
    url: str
    published_at: str
    api_source: str
    image_url: Optional[str] = None


@dataclass
class Cluster:
    """Represents a group of related articles (a story)."""
    id: int
    articles: List[Article]
    headline: str = ""
    sources: List[str] = field(default_factory=list)
    article_count: int = 0
    score: float = 0.0
    summary: str = ""
    
    def __post_init__(self):
        if self.articles:
            self.headline = self.articles[0].title
            self.sources = list(set(a.source for a in self.articles))
            self.article_count = len(self.articles)


@dataclass
class SituationReport:
    """Represents the final output report."""
    date_range: str
    topic: str
    total_articles: int
    sources_used: List[str]
    clusters: List[Cluster]
    executive_summary: str
    full_report: str


# ============================================================================
# SECTION 3: UTILITY FUNCTIONS
# ============================================================================

def generate_article_id(url: str) -> str:
    """Generate a unique ID for an article based on its URL."""
    return hashlib.md5(url.encode()).hexdigest()


def clean_text(text: Optional[str]) -> str:
    """Clean and normalize text content."""
    if not text:
        return ""
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Decode HTML entities
    text = html.unescape(text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    # Truncate to reasonable length
    if len(text) > 5000:
        text = text[:5000] + "..."
    
    return text


def validate_date(date_string: str) -> bool:
    """Validate date format YYYY-MM-DD."""
    try:
        datetime.strptime(date_string, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def validate_topic(topic_string: str) -> Tuple[bool, str]:
    """
    Validate topic input.
    Returns (is_valid, cleaned_topic or error_message)
    """
    if not topic_string or topic_string.strip() == "":
        return True, ""  # Empty is valid (means all topics)
    
    # Clean the topic
    cleaned = topic_string.strip()
    
    # Count words
    words = cleaned.split()
    
    if len(words) > 5:
        return False, "Please enter 1-5 words for your topic."
    
    # Check for invalid characters (allow more flexibility)
    if re.search(r'[^a-zA-Z0-9\s\-\'\.]', cleaned):
        return False, "Topic should only contain letters, numbers, spaces, hyphens, and apostrophes."
    
    return True, cleaned


def get_source_credibility(source_name: str) -> float:
    """Get credibility score for a news source."""
    source_lower = source_name.lower()
    for key, score in SOURCE_CREDIBILITY.items():
        if key in source_lower:
            return score
    return SOURCE_CREDIBILITY["default"]


def format_search_query(topic: str) -> Dict[str, str]:
    """
    Format the topic into optimized search queries for each API.
    Returns dict with keys: 'newsapi', 'guardian', 'gnews'
    """
    words = topic.lower().split()
    
    if len(words) == 1:
        # Single word - use as is
        return {
            "newsapi": topic,
            "guardian": topic,
            "gnews": topic
        }
    else:
        # Multi-word - use exact phrase matching
        # NewsAPI: Use quotes for exact phrase + AND for all words
        newsapi_query = f'"{topic}" OR ({" AND ".join(words)})'
        
        # Guardian: Use quotes for exact phrase
        guardian_query = f'"{topic}"'
        
        # GNews: Use quotes for exact phrase
        gnews_query = f'"{topic}"'
        
        return {
            "newsapi": newsapi_query,
            "guardian": guardian_query,
            "gnews": gnews_query
        }


# ============================================================================
# SECTION 4: NEWS FETCHING FUNCTIONS
# ============================================================================

def fetch_from_newsapi(start_date: str, end_date: str, topic: Optional[str], search_queries: Optional[Dict] = None) -> List[Article]:
    """Fetch articles from NewsAPI."""
    articles = []
    
    if not NEWSAPI_KEY:
        print("    ⚠ NewsAPI key not found, skipping...")
        return articles
    
    try:
        url = "https://newsapi.org/v2/everything"
        params = {
            "from": start_date,
            "to": end_date,
            "language": "en",
            "sortBy": "relevancy",
            "pageSize": MAX_ARTICLES_PER_SOURCE,
            "apiKey": NEWSAPI_KEY
        }
        
        # Use formatted search query
        if topic and search_queries:
            params["q"] = search_queries.get("newsapi", topic)
        elif topic:
            params["q"] = f'"{topic}"'  # Exact phrase
        else:
            params["q"] = "breaking news OR world news OR latest"
            params["sortBy"] = "publishedAt"
        
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        if data.get("status") == "ok":
            for item in data.get("articles", []):
                article = Article(
                    id=generate_article_id(item.get("url", "")),
                    title=clean_text(item.get("title", "")),
                    description=clean_text(item.get("description", "")),
                    content=clean_text(item.get("content", "")),
                    source=item.get("source", {}).get("name", "Unknown"),
                    url=item.get("url", ""),
                    published_at=item.get("publishedAt", ""),
                    api_source="NewsAPI",
                    image_url=item.get("urlToImage")
                )
                if article.title:
                    articles.append(article)
        
        print(f"    ✓ NewsAPI: {len(articles)} articles")
        
    except requests.exceptions.RequestException as e:
        print(f"    ✗ NewsAPI error: {str(e)[:50]}")
    except Exception as e:
        print(f"    ✗ NewsAPI unexpected error: {str(e)[:50]}")
    
    return articles


def fetch_from_guardian(start_date: str, end_date: str, topic: Optional[str], search_queries: Optional[Dict] = None) -> List[Article]:
    """Fetch articles from The Guardian API."""
    articles = []
    
    if not GUARDIAN_KEY:
        print("    ⚠ Guardian API key not found, skipping...")
        return articles
    
    try:
        url = "https://content.guardianapis.com/search"
        params = {
            "from-date": start_date,
            "to-date": end_date,
            "show-fields": "headline,bodyText,trailText,thumbnail",
            "page-size": MAX_ARTICLES_PER_SOURCE,
            "order-by": "relevance",
            "api-key": GUARDIAN_KEY
        }
        
        # Use formatted search query
        if topic and search_queries:
            params["q"] = search_queries.get("guardian", topic)
        elif topic:
            params["q"] = f'"{topic}"'  # Exact phrase
        else:
            params["order-by"] = "newest"
        
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        if data.get("response", {}).get("status") == "ok":
            for item in data.get("response", {}).get("results", []):
                fields = item.get("fields", {})
                article = Article(
                    id=generate_article_id(item.get("webUrl", "")),
                    title=clean_text(fields.get("headline", item.get("webTitle", ""))),
                    description=clean_text(fields.get("trailText", "")),
                    content=clean_text(fields.get("bodyText", ""))[:2000],
                    source="The Guardian",
                    url=item.get("webUrl", ""),
                    published_at=item.get("webPublicationDate", ""),
                    api_source="Guardian",
                    image_url=fields.get("thumbnail")
                )
                if article.title:
                    articles.append(article)
        
        print(f"    ✓ Guardian: {len(articles)} articles")
        
    except requests.exceptions.RequestException as e:
        print(f"    ✗ Guardian error: {str(e)[:50]}")
    except Exception as e:
        print(f"    ✗ Guardian unexpected error: {str(e)[:50]}")
    
    return articles


def fetch_from_gnews(start_date: str, end_date: str, topic: Optional[str], search_queries: Optional[Dict] = None) -> List[Article]:
    """Fetch articles from GNews API."""
    articles = []
    
    if not GNEWS_KEY:
        print("    ⚠ GNews API key not found, skipping...")
        return articles
    
    try:
        url = "https://gnews.io/api/v4/search"
        
        # GNews uses ISO format for dates
        from_date = f"{start_date}T00:00:00Z"
        to_date = f"{end_date}T23:59:59Z"
        
        params = {
            "from": from_date,
            "to": to_date,
            "lang": "en",
            "max": min(MAX_ARTICLES_PER_SOURCE, 100),
            "sortby": "relevance",
            "token": GNEWS_KEY
        }
        
        # Use formatted search query
        if topic and search_queries:
            params["q"] = search_queries.get("gnews", topic)
        elif topic:
            params["q"] = f'"{topic}"'  # Exact phrase
        else:
            params["q"] = "breaking news"
            params["sortby"] = "publishedAt"
        
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        for item in data.get("articles", []):
            article = Article(
                id=generate_article_id(item.get("url", "")),
                title=clean_text(item.get("title", "")),
                description=clean_text(item.get("description", "")),
                content=clean_text(item.get("content", "")),
                source=item.get("source", {}).get("name", "Unknown"),
                url=item.get("url", ""),
                published_at=item.get("publishedAt", ""),
                api_source="GNews",
                image_url=item.get("image")
            )
            if article.title:
                articles.append(article)
        
        print(f"    ✓ GNews: {len(articles)} articles")
        
    except requests.exceptions.RequestException as e:
        print(f"    ✗ GNews error: {str(e)[:50]}")
    except Exception as e:
        print(f"    ✗ GNews unexpected error: {str(e)[:50]}")
    
    return articles


def fetch_all_news(start_date: str, end_date: str, topic: Optional[str]) -> List[Article]:
    """Fetch news from all configured sources."""
    all_articles = []
    
    # Format search queries for each API
    search_queries = format_search_query(topic) if topic else None
    
    # Fetch from each source
    all_articles.extend(fetch_from_newsapi(start_date, end_date, topic, search_queries))
    all_articles.extend(fetch_from_guardian(start_date, end_date, topic, search_queries))
    all_articles.extend(fetch_from_gnews(start_date, end_date, topic, search_queries))
    
    return all_articles


# ============================================================================
# SECTION 5: PROCESSING FUNCTIONS
# ============================================================================

def clean_articles(articles: List[Article]) -> List[Article]:
    """Clean and filter articles."""
    cleaned = []
    
    for article in articles:
        # Skip articles with empty titles
        if not article.title or len(article.title) < 10:
            continue
        
        # Skip articles with no content
        if not article.description and not article.content:
            continue
        
        # Skip potential non-news content
        skip_keywords = ["[removed]", "subscribe", "sign up", "newsletter"]
        if any(kw in article.title.lower() for kw in skip_keywords):
            continue
        
        cleaned.append(article)
    
    return cleaned


def calculate_similarity(title1: str, title2: str) -> float:
    """Calculate Jaccard similarity between two titles."""
    # Tokenize
    words1 = set(title1.lower().split())
    words2 = set(title2.lower().split())
    
    # Remove common stop words
    stop_words = {"the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "is", "are", "was", "were"}
    words1 = words1 - stop_words
    words2 = words2 - stop_words
    
    if not words1 or not words2:
        return 0.0
    
    # Calculate Jaccard similarity
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    
    return intersection / union if union > 0 else 0.0


def deduplicate_articles(articles: List[Article]) -> List[Article]:
    """Remove duplicate articles based on title similarity."""
    if not articles:
        return []
    
    unique_articles = []
    
    for article in articles:
        is_duplicate = False
        
        for i, unique in enumerate(unique_articles):
            similarity = calculate_similarity(article.title, unique.title)
            
            if similarity > SIMILARITY_THRESHOLD:
                is_duplicate = True
                # Keep the one with more content
                if len(article.content) > len(unique.content):
                    unique_articles[i] = article
                break
        
        if not is_duplicate:
            unique_articles.append(article)
    
    return unique_articles


def cluster_articles_simple(articles: List[Article]) -> List[Cluster]:
    """Simple clustering without sklearn - groups by keyword similarity."""
    if not articles:
        return []
    
    clusters = []
    used = set()
    
    for i, article in enumerate(articles):
        if i in used:
            continue
        
        cluster_articles = [article]
        used.add(i)
        
        # Find similar articles
        for j, other in enumerate(articles):
            if j in used:
                continue
            
            similarity = calculate_similarity(article.title, other.title)
            if similarity > 0.3:  # Lower threshold for clustering
                cluster_articles.append(other)
                used.add(j)
        
        clusters.append(Cluster(id=len(clusters), articles=cluster_articles))
    
    return clusters


def cluster_articles(articles: List[Article]) -> List[Cluster]:
    """Cluster related articles into story groups."""
    if not articles:
        return []
    
    if len(articles) == 1:
        return [Cluster(id=0, articles=articles)]
    
    # Fall back to simple clustering if sklearn not available
    if not SKLEARN_AVAILABLE:
        return cluster_articles_simple(articles)
    
    # Prepare text for vectorization
    texts = [f"{a.title} {a.description}" for a in articles]
    
    try:
        # Create TF-IDF vectors
        vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=1000,
            min_df=1,
            max_df=0.95
        )
        tfidf_matrix = vectorizer.fit_transform(texts)
        
        # Handle case where we have very few articles
        if tfidf_matrix.shape[0] < 2:
            return [Cluster(id=0, articles=articles)]
        
        # Perform clustering
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=CLUSTER_DISTANCE_THRESHOLD,
            metric='euclidean',
            linkage='ward'
        )
        
        labels = clustering.fit_predict(tfidf_matrix.toarray())
        
        # Group articles by cluster label
        cluster_dict: Dict[int, List[Article]] = {}
        for idx, label in enumerate(labels):
            if label not in cluster_dict:
                cluster_dict[label] = []
            cluster_dict[label].append(articles[idx])
        
        # Create Cluster objects
        clusters = [
            Cluster(id=cluster_id, articles=cluster_articles)
            for cluster_id, cluster_articles in cluster_dict.items()
        ]
        
        return clusters
        
    except Exception as e:
        print(f"    ⚠ Clustering error: {str(e)[:50]}, using fallback...")
        return cluster_articles_simple(articles)


def rank_clusters(clusters: List[Cluster]) -> List[Cluster]:
    """
    Rank clusters by importance and return top N.
    
    Ranking is based on:
    - Coverage (number of articles covering the story)
    - Source diversity (how many different sources cover it)
    - Source credibility (average credibility of sources)
    - Recency (how recent the story is)
    
    NOTE: Topic relevance is NOT used here - we trust the API search
    to return relevant articles. This ranking focuses on story importance.
    """
    if not clusters:
        return []
    
    max_article_count = max(c.article_count for c in clusters)
    max_source_count = max(len(c.sources) for c in clusters)
    
    for cluster in clusters:
        # Calculate score components
        
        # 1. Coverage score - stories with more articles are more important
        coverage_score = cluster.article_count / max_article_count if max_article_count > 0 else 0
        
        # 2. Source diversity - stories covered by multiple sources are more credible
        source_diversity = len(cluster.sources) / max_source_count if max_source_count > 0 else 0
        
        # 3. Average source credibility
        credibility_scores = [get_source_credibility(s) for s in cluster.sources]
        avg_credibility = sum(credibility_scores) / len(credibility_scores) if credibility_scores else 0.5
        
        # 4. Recency score (based on most recent article)
        try:
            dates = []
            for article in cluster.articles:
                if article.published_at:
                    date_str = article.published_at[:10]
                    dates.append(datetime.strptime(date_str, "%Y-%m-%d"))
            
            if dates:
                most_recent = max(dates)
                days_old = (datetime.now() - most_recent).days
                recency_score = max(0, 1 - (days_old / 30))
            else:
                recency_score = 0.5
        except:
            recency_score = 0.5
        
        # Combined score - NO topic relevance factor
        # We rank purely by news importance metrics
        cluster.score = (
            coverage_score * 0.35 +      # Most important: how many articles
            source_diversity * 0.30 +     # Second: multiple sources = bigger story
            avg_credibility * 0.20 +      # Third: credible sources
            recency_score * 0.15          # Fourth: recent is better
        )
    
    # Sort by score descending
    clusters.sort(key=lambda c: c.score, reverse=True)
    
    return clusters[:TOP_STORIES_COUNT]


# ============================================================================
# SECTION 6: SUMMARIZATION FUNCTIONS
# ============================================================================

def get_llm_provider() -> Tuple[Optional[str], Optional[object]]:
    """Determine and initialize the best available LLM provider."""
    provider = LLM_PROVIDER.lower()
    
    # Auto-detect best provider
    if provider == "auto":
        if GROQ_API_KEY and GROQ_AVAILABLE:
            provider = "groq"
        elif OPENAI_API_KEY and OPENAI_AVAILABLE:
            provider = "openai"
        else:
            provider = "none"
    
    # Initialize the selected provider
    if provider == "groq" and GROQ_API_KEY and GROQ_AVAILABLE:
        try:
            client = Groq(api_key=GROQ_API_KEY)
            print(f"    Using Groq ({GROQ_MODEL}) for summarization")
            return "groq", client
        except Exception as e:
            print(f"    ⚠ Groq init error: {str(e)[:50]}")
    
    if provider == "openai" and OPENAI_API_KEY and OPENAI_AVAILABLE:
        try:
            client = OpenAI(api_key=OPENAI_API_KEY)
            print(f"    Using OpenAI ({OPENAI_MODEL}) for summarization")
            return "openai", client
        except Exception as e:
            print(f"    ⚠ OpenAI init error: {str(e)[:50]}")
    
    if provider == "ollama":
        try:
            response = requests.get(f"{OLLAMA_BASE_URL.replace('/v1', '')}/api/tags", timeout=5)
            if response.status_code == 200:
                client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
                print(f"    Using Ollama ({OLLAMA_MODEL}) for summarization")
                return "ollama", client
        except:
            print("    ⚠ Ollama not available")
    
    print("    ⚠ No LLM provider available. Using extractive summarization.")
    return "none", None


def call_llm_with_retry(
    prompt: str, 
    client: object, 
    provider: str, 
    max_tokens: int = 500
) -> str:
    """Make an LLM API call with retry logic for rate limits."""
    
    model = {
        "openai": OPENAI_MODEL,
        "groq": GROQ_MODEL,
        "ollama": OLLAMA_MODEL
    }.get(provider, OPENAI_MODEL)
    
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are a professional news analyst who provides clear, concise, and objective summaries."
                    },
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            error_str = str(e).lower()
            
            if "429" in str(e) or "rate" in error_str or "limit" in error_str:
                wait_time = RETRY_DELAY * (2 ** attempt)
                if attempt < MAX_RETRIES - 1:
                    print(f"    ⏳ Rate limited. Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                    continue
            
            if attempt == MAX_RETRIES - 1:
                return ""
            
    return ""


def extractive_summary(articles: List[Article]) -> str:
    """Generate a simple extractive summary without LLM."""
    if not articles:
        return "No articles available for summary."
    
    main_article = articles[0]
    summary_parts = []
    
    summary_parts.append(main_article.title + ".")
    
    if main_article.description:
        sentences = main_article.description.split('. ')
        summary_parts.extend(sentences[:2])
    
    if len(articles) > 1:
        sources = list(set(a.source for a in articles))[:3]
        summary_parts.append(f"Covered by {', '.join(sources)}.")
    
    summary = ' '.join(summary_parts)
    summary = re.sub(r'\s+', ' ', summary).strip()
    if not summary.endswith('.'):
        summary += '.'
    
    return summary[:500]


def summarize_cluster(cluster: Cluster, client: Optional[object], provider: str) -> str:
    """Generate a summary for a cluster of articles."""
    
    if provider == "none" or client is None:
        return extractive_summary(cluster.articles)
    
    articles_text = ""
    for i, article in enumerate(cluster.articles[:5], 1):
        articles_text += f"{i}. {article.title}\n"
        if article.description:
            articles_text += f"   {article.description[:200]}\n"
        articles_text += "\n"
    
    prompt = f"""Summarize these related news articles in 3-4 sentences. Focus on:
- What happened
- Who is involved
- Why it matters

Articles:
{articles_text}

Provide a concise, objective summary:"""
    
    summary = call_llm_with_retry(prompt, client, provider, max_tokens=300)
    
    if not summary:
        return extractive_summary(cluster.articles)
    
    return summary


def generate_situation_report(
    clusters: List[Cluster],
    start_date: str,
    end_date: str,
    topic: Optional[str],
    client: Optional[object],
    provider: str
) -> str:
    """Generate the overall situation report."""
    
    topic_str = topic.title() if topic else "All Topics"
    
    if provider == "none" or client is None:
        return generate_extractive_report(clusters, start_date, end_date, topic_str)
    
    stories_text = ""
    for i, cluster in enumerate(clusters, 1):
        stories_text += f"\nStory {i}: {cluster.headline}\n"
        stories_text += f"Sources: {', '.join(cluster.sources[:3])}\n"
        if cluster.summary:
            stories_text += f"Summary: {cluster.summary}\n"
    
    prompt = f"""You are a news analyst creating a situation report.

Date Range: {start_date} to {end_date}
Topic: {topic_str}

Based on these major stories from the period:
{stories_text}

Create a comprehensive situation report with the following sections:

1. EXECUTIVE SUMMARY (2-3 sentences providing a high-level overview)

2. KEY DEVELOPMENTS (3-5 bullet points highlighting the most important events)

3. EMERGING TRENDS (2-3 bullet points identifying patterns or trends)

4. OUTLOOK (2-3 sentences on what to watch for next)

Format your response with clear section headers."""
    
    report = call_llm_with_retry(prompt, client, provider, max_tokens=800)
    
    if not report:
        return generate_extractive_report(clusters, start_date, end_date, topic_str)
    
    return report


def generate_extractive_report(
    clusters: List[Cluster], 
    start_date: str, 
    end_date: str, 
    topic_str: str
) -> str:
    """Generate a report without LLM using extractive methods."""
    
    report_parts = []
    
    report_parts.append("EXECUTIVE SUMMARY")
    report_parts.append("-" * 40)
    top_headlines = [c.headline for c in clusters[:3]]
    report_parts.append(f"During {start_date} to {end_date}, major {topic_str.lower()} news included: {'; '.join(top_headlines)}.")
    report_parts.append("")
    
    report_parts.append("KEY DEVELOPMENTS")
    report_parts.append("-" * 40)
    for i, cluster in enumerate(clusters[:5], 1):
        sources_str = f"({len(cluster.sources)} sources)" if len(cluster.sources) > 1 else ""
        report_parts.append(f"• {cluster.headline} {sources_str}")
    report_parts.append("")
    
    report_parts.append("COVERAGE ANALYSIS")
    report_parts.append("-" * 40)
    total_articles = sum(c.article_count for c in clusters)
    multi_source = len([c for c in clusters if len(c.sources) > 1])
    report_parts.append(f"• Analyzed {total_articles} articles across {len(clusters)} story groups")
    report_parts.append(f"• {multi_source} stories covered by multiple sources")
    report_parts.append("")
    
    report_parts.append("TOP SOURCES")
    report_parts.append("-" * 40)
    all_sources = []
    for c in clusters:
        all_sources.extend(c.sources)
    source_counts = {}
    for s in all_sources:
        source_counts[s] = source_counts.get(s, 0) + 1
    top_sources = sorted(source_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    for source, count in top_sources:
        report_parts.append(f"• {source}: {count} articles")
    
    return "\n".join(report_parts)


def generate_all_summaries(
    clusters: List[Cluster],
    start_date: str,
    end_date: str,
    topic: Optional[str]
) -> Tuple[List[Cluster], str]:
    """Generate summaries for all clusters and the situation report."""
    
    provider, client = get_llm_provider()
    
    for i, cluster in enumerate(clusters, 1):
        print(f"    Summarizing story {i}/{len(clusters)}...")
        cluster.summary = summarize_cluster(cluster, client, provider)
        
        if provider != "none" and i < len(clusters):
            time.sleep(0.5)
    
    print("    Generating situation report...")
    situation_report = generate_situation_report(
        clusters, start_date, end_date, topic, client, provider
    )
    
    return clusters, situation_report


# ============================================================================
# SECTION 7: OUTPUT DISPLAY FUNCTIONS
# ============================================================================

def print_separator(char: str = "─", width: int = 70):
    """Print a separator line."""
    print(char * width)


def print_header(title: str, width: int = 70):
    """Print a formatted header."""
    print("\n" + "═" * width)
    print(f"{title:^{width}}")
    print("═" * width)


def print_subheader(title: str, width: int = 70):
    """Print a formatted subheader."""
    print(f"\n{'─'*3} {title} {'─' * (width - len(title) - 5)}")


def display_headlines(clusters: List[Cluster]):
    """Display the top headlines with FULL text."""
    print_subheader("📰 TOP HEADLINES")
    print()
    
    for i, cluster in enumerate(clusters, 1):
        print(f"  {i}. {cluster.headline}")
        sources_str = ", ".join(cluster.sources)
        print(f"     └── {cluster.article_count} article(s) from: {sources_str}")
        print()


def display_story_summaries(clusters: List[Cluster]):
    """Display detailed story summaries with FULL headlines."""
    print_subheader("📝 STORY SUMMARIES")
    
    for i, cluster in enumerate(clusters, 1):
        print(f"\n  ▸ Story {i}: {cluster.headline}")
        print()
        
        if cluster.summary:
            words = cluster.summary.split()
            lines = []
            current_line = []
            current_length = 0
            max_line_length = 75
            
            for word in words:
                if current_length + len(word) + 1 <= max_line_length:
                    current_line.append(word)
                    current_length += len(word) + 1
                else:
                    lines.append(" ".join(current_line))
                    current_line = [word]
                    current_length = len(word)
            
            if current_line:
                lines.append(" ".join(current_line))
            
            for line in lines:
                print(f"    {line}")
        else:
            print(f"    Summary not available.")
        
        print()
        sources_str = ", ".join(cluster.sources)
        print(f"    Sources: {sources_str}")
        print(f"    Articles: {cluster.article_count}")
        print()
        print("    " + "─" * 60)


def display_situation_report(report: str):
    """Display the situation report."""
    print_subheader("📊 SITUATION REPORT")
    print()
    
    if report:
        for line in report.split('\n'):
            print(f"  {line}")
    else:
        print("  Situation report not available.")


def display_metadata(total_articles: int, unique_articles: int, sources_used: List[str], 
                     start_date: str, end_date: str, topic: Optional[str]):
    """Display report metadata."""
    print()
    print_separator("═")
    print(f"  📊 Fetched: {total_articles} articles")
    print(f"  ✅ Unique: {unique_articles} articles")
    print(f"  🔗 Sources: {', '.join(sources_used)}")
    print(f"  📅 Period: {start_date} to {end_date}")
    print(f"  🏷️  Topic: {topic.title() if topic else 'All Topics'}")
    print(f"  ⏱️  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print_separator("═")


def display_results(
    clusters: List[Cluster],
    situation_report: str,
    total_articles: int,
    unique_articles: int,
    start_date: str,
    end_date: str,
    topic: Optional[str]
):
    """Main function to display all results."""
    topic_str = topic.title() if topic else "All Topics"
    
    print_header(f"📊 NEWS SITUATION REPORT\n{topic_str} | {start_date} to {end_date}")
    
    display_situation_report(situation_report)
    display_headlines(clusters)
    display_story_summaries(clusters)
    
    sources_used = ["NewsAPI", "Guardian", "GNews"]
    display_metadata(total_articles, unique_articles, sources_used, start_date, end_date, topic)


# ============================================================================
# SECTION 8: MAIN FUNCTION
# ============================================================================

def print_welcome_banner():
    """Print the welcome banner."""
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 68 + "║")
    print("║" + "AI-POWERED NEWS AGGREGATION & SITUATION ANALYSIS SYSTEM".center(68) + "║")
    print("║" + " " * 68 + "║")
    print("╚" + "═" * 68 + "╝")
    print()


def check_dependencies():
    """Check and report on installed dependencies."""
    print("  Checking dependencies...")
    
    issues = []
    
    if not NEWSAPI_KEY and not GUARDIAN_KEY and not GNEWS_KEY:
        issues.append("No news API keys found! Set at least one in .env file.")
    
    if not SKLEARN_AVAILABLE:
        issues.append("scikit-learn not installed. Using simple clustering.")
    
    if not OPENAI_AVAILABLE and not GROQ_AVAILABLE:
        issues.append("No LLM libraries installed. Using extractive summarization.")
    
    if issues:
        print()
        for issue in issues:
            print(f"  ⚠ {issue}")
        print()
    else:
        print("  ✓ All dependencies OK\n")
    
    return len(issues) == 0 or (NEWSAPI_KEY or GUARDIAN_KEY or GNEWS_KEY)


def get_user_input() -> Tuple[str, str, Optional[str]]:
    """Get input from the user via console."""
    print_welcome_banner()
    
    if not check_dependencies():
        print("  ❌ Cannot proceed without at least one news API key.")
        print("  Please set NEWSAPI_KEY, GUARDIAN_KEY, or GNEWS_KEY in your .env file.")
        exit(1)
    
    # Get start date
    while True:
        start_date = input("  Enter start date (YYYY-MM-DD): ").strip()
        if validate_date(start_date):
            break
        print("  ❌ Invalid date format. Please use YYYY-MM-DD.\n")
    
    # Get end date
    while True:
        end_date = input("  Enter end date (YYYY-MM-DD): ").strip()
        if validate_date(end_date):
            if end_date >= start_date:
                break
            print("  ❌ End date must be on or after start date.\n")
        else:
            print("  ❌ Invalid date format. Please use YYYY-MM-DD.\n")
    
    # Get custom topic
    print()
    print("  ┌" + "─" * 64 + "┐")
    print("  │" + " TOPIC INPUT ".center(64) + "│")
    print("  ├" + "─" * 64 + "┤")
    print("  │  Enter any topic you're interested in (1-5 words)            │")
    print("  │                                                              │")
    print("  │  Examples:                                                   │")
    print("  │    • artificial intelligence                                 │")
    print("  │    • climate change                                          │")
    print("  │    • ukraine war                                             │")
    print("  │    • electric vehicles                                       │")
    print("  │    • stock market                                            │")
    print("  │    • premier league                                          │")
    print("  │    • spacex                                                  │")
    print("  │    • cryptocurrency bitcoin                                  │")
    print("  │                                                              │")
    print("  │  Press Enter for all news (no filter)                        │")
    print("  └" + "─" * 64 + "┘")
    print()
    
    while True:
        topic_input = input("  Enter your topic of interest: ").strip()
        
        is_valid, result = validate_topic(topic_input)
        
        if is_valid:
            topic = result if result else None
            break
        else:
            print(f"  ❌ {result}\n")
    
    if topic:
        print(f"\n  ✓ Searching for news about: \"{topic}\"")
    else:
        print(f"\n  ✓ Searching for all news (no topic filter)")
    
    print()
    
    return start_date, end_date, topic


def main():
    """Main execution function."""
    try:
        # Step 1: Get user input
        start_date, end_date, topic = get_user_input()
        
        # Step 2: Fetch news
        print_separator()
        print("[1/4] 📡 Fetching news from multiple sources...")
        if topic:
            print(f"      Searching for: \"{topic}\"")
        print()
        articles = fetch_all_news(start_date, end_date, topic)
        
        total_fetched = len(articles)
        
        if not articles:
            print("\n❌ No articles found.")
            if topic:
                print(f"   Try a different topic or broader search terms.")
                print(f"   Current search: \"{topic}\"")
            return
        
        print(f"\n    Total fetched: {total_fetched} articles")
        
        # Step 3: Process articles
        print()
        print_separator()
        print("[2/4] ⚙️  Processing articles...")
        print()
        
        # Clean articles (remove invalid/spam)
        cleaned = clean_articles(articles)
        print(f"    ✓ Cleaned: {len(cleaned)} articles")
        
        if not cleaned:
            print(f"\n❌ No valid articles found after cleaning.")
            return
        
        # Deduplicate (remove similar articles)
        unique = deduplicate_articles(cleaned)
        print(f"    ✓ Deduplicated: {len(unique)} unique articles")
        
        # Cluster into stories
        clusters = cluster_articles(unique)
        print(f"    ✓ Clustered: {len(clusters)} story groups")
        
        # Rank by importance (coverage, diversity, credibility, recency)
        # NO topic-based filtering here - just importance ranking
        top_clusters = rank_clusters(clusters)
        print(f"    ✓ Top stories: {len(top_clusters)} selected")
        
        # Step 4: Generate summaries
        print()
        print_separator()
        print("[3/4] 🤖 Generating summaries...")
        print()
        
        summarized_clusters, situation_report = generate_all_summaries(
            top_clusters, start_date, end_date, topic
        )
        
        # Step 5: Display results
        print()
        print_separator()
        print("[4/4] ✅ Complete! Displaying results...")
        
        display_results(
            summarized_clusters,
            situation_report,
            total_fetched,
            len(unique),
            start_date,
            end_date,
            topic
        )
        
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ An error occurred: {str(e)}")
        raise


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()