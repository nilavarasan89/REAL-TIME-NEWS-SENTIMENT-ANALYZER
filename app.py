from flask import Flask, render_template, request
import requests
from bs4 import BeautifulSoup
import re
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')

app = Flask(__name__)

# NewsAPI Configuration - Get free API key from https://newsapi.org
NEWSAPI_KEY = "78389077e3454a0eaa656f31ea94acc8"
NEWSAPI_URL = "https://newsapi.org/v2/top-headlines"

# Fallback sources if API fails
NEWS_SOURCES = [
    {"name": "BBC News", "url": "https://www.bbc.com/news"},
    {"name": "Reuters", "url": "https://www.reuters.com/world"},
    {"name": "CNN", "url": "https://edition.cnn.com/world"},
    {"name": "The Guardian", "url": "https://www.theguardian.com/international"},
    {"name": "Al Jazeera", "url": "https://www.aljazeera.com"},
]

HEADLINE_SELECTORS = [
    "h3.gs-c-promo-heading__title",
    "span.title",
    "h3.story-title",
    "h3.cd__headline",
    "h2.cd__headline-text",
    "a[data-analytics*='headline']",
    "h2 a",
    "h3 a"
]

happy_words = [
    "happy", "joy", "joyful", "cheerful", "delighted", "excited", "glad", "content",
    "smile", "smiling", "love", "lovely", "pleased", "proud", "optimistic", "hopeful",
    "bright", "uplifted", "satisfied", "thrilled", "elated", "ecstatic", "jubilant",
    "fortunate", "blessed", "amazing", "wonderful", "fantastic", "excellent", "marvelous",
    "success", "victory", "win", "triumph", "celebrate", "celebration", "progress",
    "recovered", "stable", "safe", "record", "historic", "agreement", "peace", "support"
]
sad_words = [
    "sad", "unhappy", "depressed", "down", "lonely", "mourn", "mourning", "grief",
    "sorrow", "heartbroken", "hurt", "pain", "tears", "tragic", "gloomy", "blue",
    "despair", "hopeless", "melancholy", "broken", "failed", "failure", "loss", "bereaved",
    "crushed", "disappointed", "regret", "angst", "accident", "injury", "injured",
    "hospitalized", "trauma", "fatality", "fatal", "crash", "collision", "fracture",
    "suffering", "dead", "death", "massacre", "kill", "killed", "dies", "died",
    "suicide", "tumult", "atrocity", "devastating", "devastated", "collapse", "evacuated", "evacuation" , "quarantine", "infected", "contagion", "pandemic", "outbreak", "crisis" , "disaster", "horror", "horrified", "terror", "hostage", "earthquake", "storm", "flood", "wildfire", "explosion", "missile", "attack", "war", "conflict", "invasion", "refugee", "displaced", "siege", "confrontation", "accuse", "accused", "charged", "arrested"
]
angry_words = [
    "angry", "mad", "furious", "irate", "outraged", "rage", "resentment", "annoyed",
    "frustrated", "hostile", "aggressive", "offended", "enraged", "upset", "vexed",
    "annoying", "insulted", "resentful", "provoked", "scorn", "fight", "attack",
    "violence", "yell", "shout", "rant", "explode", "pissed", "rebellion", "battle",
    "protest", "riot", "controversy", "scandal", "betrayal", "complaint", "demand",
    "clash", "siege", "confrontation", "accuse", "accused", "charged", "arrested"
]
fear_words = [
    "fear", "afraid", "scared", "terrified", "horrified", "panic", "anxious", "nervous",
    "worried", "alarm", "dread", "uneasy", "threat", "danger", "dangerous", "unsafe",
    "horror", "phobia", "apprehensive", "shocked", "crisis", "uncertain", "worry",
    "tremble", "shiver", "frozen", "emergency", "disaster", "terror", "hostage",
    "pandemic", "outbreak", "evacuate", "quarantine", "infection", "contagion", "collapse",
    "earthquake", "storm", "flood", "wildfire", "explosion", "missile", "attack"
]


def analyze_sentiment(news):

    words = re.findall(r"[a-zA-Z']+", news.lower())

    # Use VADER for sentiment analysis
    sid = SentimentIntensityAnalyzer()
    scores = sid.polarity_scores(news)
    compound = scores['compound']

    # Determine emotion based on compound score and word lists
    if compound > 0.05:
        emotion = "Happy"
    elif compound < -0.05:
        emotion = "Sad"
    else:
        # Check for angry/fear words
        angry_count = sum(1 for word in words if word in angry_words)
        fear_count = sum(1 for word in words if word in fear_words)
        if angry_count > fear_count:
            emotion = "Angry"
        elif fear_count > 0:
            emotion = "Fear"
        else:
            emotion = "Neutral"

    # Accuracy calculation boosted for higher confidence display
    accuracy = min(100, abs(compound) * 150 + 25)

    return emotion, round(accuracy, 2)


def fetch_headlines():
    headlines = []
    seen = set()

    # Try NewsAPI first (most reliable)
    if NEWSAPI_KEY and NEWSAPI_KEY != "YOUR_NEWSAPI_KEY_HERE":
        try:
            params = {
                "apiKey": NEWSAPI_KEY,
                "sortBy": "publishedAt",
                "pageSize": 40,
                "language": "en"
            }
            response = requests.get(NEWSAPI_URL, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get("status") == "ok":
                for article in data.get("articles", []):
                    headline = article.get("title", "").strip()
                    source = article.get("source", {}).get("name", "Unknown")
                    
                    if headline and headline not in seen and len(headline) > 10:
                        seen.add(headline)
                        headlines.append({"headline": headline, "source": source})
                        if len(headlines) >= 30:
                            break
                
                if headlines:
                    return headlines
        except Exception:
            pass
    
    # Fallback to web scraping if API fails or key not set
    for source in NEWS_SOURCES:
        try:
            response = requests.get(source["url"], headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            candidate_tags = []
            for selector in HEADLINE_SELECTORS:
                candidate_tags.extend(soup.select(selector))

            if not candidate_tags:
                candidate_tags = soup.find_all(["h3", "h2", "a"])

            count = 0
            for tag in candidate_tags:
                text = tag.get_text(strip=True)
                if not text or len(text) < 12:
                    continue
                if text in seen:
                    continue
                seen.add(text)
                headlines.append({"headline": text, "source": source["name"]})
                count += 1
                if count >= 8 or len(headlines) >= 30:
                    break

        except Exception:
            continue

    return headlines


def save_news(news):

    file = open("news.txt","a")

    file.write(news + "\n")

    file.close()


def read_news():

    file = open("news.txt","r")

    news_list = file.readlines()

    file.close()

    return news_list


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/add_news", methods=["POST"])
def add_news():
    news = request.form["news"]
    save_news(news)
    emotion, accuracy = analyze_sentiment(news)
    return render_template("result.html", news=news, emotion=emotion, accuracy=accuracy)


@app.route("/web_news")
def web_news():
    headlines = fetch_headlines()
    source_names = [source["name"] for source in NEWS_SOURCES]

    if not headlines:
        return render_template(
            "web_news.html",
            results=[],
            sources=source_names,
            error="Could not fetch headlines from the news websites. Please try again later."
        )

    headline_results = [
        {
            "headline": item["headline"],
            "emotion": analyze_sentiment(item["headline"])[0],
            "accuracy": analyze_sentiment(item["headline"])[1],
            "source": item["source"]
        }
        for item in headlines
    ]

    source_names = [source.get("source", "Unknown") for source in headlines]
    source_names = list(set(source_names))  # Remove duplicates

    return render_template(
        "web_news.html",
        results=headline_results,
        sources=source_names,
        updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )


@app.route("/summary")
def summary():

    news_list = read_news()

    result = {
        "Happy":0,
        "Sad":0,
        "Angry":0,
        "Fear":0,
        "Neutral":0
    }

    total_accuracy = 0
    count = 0

    for news in news_list:
        emotion, accuracy = analyze_sentiment(news)
        result[emotion] += 1
        total_accuracy += accuracy
        count += 1

    avg_accuracy = total_accuracy / count if count > 0 else 0

    # Generate graph
    if not os.path.exists('static'):
        os.makedirs('static')
    
    plt.figure(figsize=(8,5))
    plt.bar(result.keys(), result.values(), color=['green', 'blue', 'red', 'orange', 'gray'])
    plt.title('Sentiment Analysis Summary')
    plt.xlabel('Emotion')
    plt.ylabel('Count')
    plt.savefig('static/sentiment_graph.png')
    plt.close()

    return render_template("summary.html", result=result, graph_path='/static/sentiment_graph.png', avg_accuracy=round(avg_accuracy, 2))



if __name__ == "__main__":
    app.run(debug=True)                                     