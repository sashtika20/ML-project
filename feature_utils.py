import numpy as np
import re
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob

# -------------------------
# Engagement Feature Engineering
# -------------------------

def compute_engagement_score(likes, shares, comments):
    """
    Weighted engagement score.
    Shares weighted highest (strongest virality indicator).
    """
    return (likes * 0.5) + (shares * 2.0) + (comments * 1.5)


def compute_velocity(likes, shares, comments, minutes=60):
    """
    Engagement per minute.
    """
    return (likes + shares + comments) / max(minutes, 1)


def compute_share_ratio(likes, shares):
    """
    Share-to-like ratio (important virality signal).
    """
    return shares / (likes + 1)


def compute_comment_ratio(likes, comments):
    """
    Comment-to-like ratio.
    """
    return comments / (likes + 1)


def build_engagement_features(likes, shares, comments):
    """
    Returns numpy array of engineered engagement features.
    """
    score = compute_engagement_score(likes, shares, comments)
    velocity = compute_velocity(likes, shares, comments)
    share_ratio = compute_share_ratio(likes, shares)
    comment_ratio = compute_comment_ratio(likes, comments)

    return np.array([
        likes,
        shares,
        comments,
        score,
        velocity,
        share_ratio,
        comment_ratio
    ], dtype=np.float32)


# -------------------------
# Text Feature Engineering
# -------------------------

def count_exclamation_marks(text):
    return text.count("!")


def count_question_marks(text):
    return text.count("?")


def count_uppercase_ratio(text):
    if len(text) == 0:
        return 0
    uppercase = sum(1 for c in text if c.isupper())
    return uppercase / len(text)


def count_words(text):
    return len(text.split())


def detect_pov_format(text):
    return 1 if text.lower().startswith("pov") else 0


def detect_nobody_format(text):
    return 1 if "nobody:" in text.lower() else 0


def sentiment_score(text):
    """
    Uses TextBlob polarity (-1 to 1).
    """
    return TextBlob(text).sentiment.polarity


def build_text_features(text):
    """
    Returns numpy array of text-based engineered features.
    """
    return np.array([
        count_words(text),
        count_exclamation_marks(text),
        count_question_marks(text),
        count_uppercase_ratio(text),
        detect_pov_format(text),
        detect_nobody_format(text),
        sentiment_score(text)
    ], dtype=np.float32)


# -------------------------
# Scaling Utilities
# -------------------------

class
