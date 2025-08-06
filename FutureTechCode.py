import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re
from datetime import date, timedelta

# --- 1. Data Simulation ---
# Created a simulated dataset as described in the dissertation (Chapter 3.2)
# The data reflects a baseline period and a crisis spike on July 26, 2025.

data = {
    'date': [],
    'tweet': []
}

# Baseline tweets for July 24-25 and July 27-30
baseline_tweets = {
    "positive": [
        "Loving the new update from #FutureTech! So sleek.",
        "FutureTech service is always so reliable. Impressed!",
        "Just got my new device from FutureTech. #excited",
        "Big thanks to FutureTech support for the quick help today.",
        "The #FutureTech ecosystem is just getting better and better."
    ],
    "negative": [
        "Is the FutureTech app a bit slow for anyone else?",
        "Hmm, not sure I like the new interface. #FutureTech",
        "FutureTech service was a bit confusing to set up."
    ],
    "neutral": [
        "Reading the latest announcement from FutureTech.",
        "FutureTech is a company that makes technology.",
        "Just saw a commercial for #FutureTech.",
        "Thinking about FutureTech's market position."
    ]
}

# Crisis-specific tweets for July 26
crisis_tweets = {
    "negative": [
        "Is anyone else's service down? #FutureTechDown",
        "Can't get any access to my data. Getting a server error.",
        "My whole system is not working. What is going on, FutureTech?",
        "Frustrated. 'no access' for the last hour. #FutureTech",
        "This outage is a major problem. Unreliable service!",
        "ERROR! Server down all morning. #FutureTech support is silent.",
        "Completely down. Can't work. This is bad.",
        "#FutureTechDown is trending. Not a good look."
    ],
    "neutral": [
        "Seeing a lot of reports about a #FutureTech outage.",
        "Trying to find out more information on the FutureTech server error."
    ]
}

# Generate the dataset day by day
start_date = date(2025, 7, 24)
dates = [start_date + timedelta(days=i) for i in range(7)]
tweet_counts = [210, 240, 650, 480, 350, 310, 260] # From Table 4.1

for i, current_date in enumerate(dates):
    day_tweets = []
    if current_date == date(2025, 7, 26):
        # Crisis Day: High volume, mostly negative
        day_tweets.extend(crisis_tweets["negative"] * (tweet_counts[i] // 10))
        day_tweets.extend(crisis_tweets["neutral"] * (tweet_counts[i] // 20))
    else:
        # Baseline Days
        day_tweets.extend(baseline_tweets["positive"] * (tweet_counts[i] // 10))
        day_tweets.extend(baseline_tweets["negative"] * (tweet_counts[i] // 20))
        day_tweets.extend(baseline_tweets["neutral"] * (tweet_counts[i] // 10))
    
    # Ensure the list is the correct size for the day
    final_day_tweets = (day_tweets * (tweet_counts[i] // len(day_tweets) + 1))[:tweet_counts[i]]
    data['date'].extend([current_date] * len(final_day_tweets))
    data['tweet'].extend(final_day_tweets)
    
df = pd.DataFrame(data)
df['date'] = pd.to_datetime(df['date'])


# --- 2. Data Preprocessing Pipeline ---
# As described in Chapter 3.3 of the dissertation
def preprocess_text(text):
    # 1. Normalization: Convert to lowercase
    text = text.lower()
    # 2. Removal of Non-Sentimental Elements (URLs, @mentions)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+', '', text)
    # Remove hashtag symbol but keep the text
    text = re.sub(r'#', '', text)
    # 3. Tokenization and Stopword Removal will be handled by VADER's approach
    return text

df['processed_tweet'] = df['tweet'].apply(preprocess_text)


# --- 3. Sentiment Analysis and Classification ---
# Using the VADER model as specified in Chapter 3.4

# Initialize the VADER sentiment analyzer
nltk.download('vader_lexicon', quiet=True)
sid = SentimentIntensityAnalyzer()

# Apply VADER and classify sentiment
df['sentiment_scores'] = df['processed_tweet'].apply(lambda tweet: sid.polarity_scores(tweet))
df['compound_score'] = df['sentiment_scores'].apply(lambda score_dict: score_dict['compound'])

def classify_sentiment(compound_score):
    if compound_score >= 0.05:
        return 'Positive'
    elif compound_score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

df['sentiment_label'] = df['compound_score'].apply(classify_sentiment)


# --- 4. The Crisis Detection Logic ---
# Based on the framework from Chapter 3.5

# Group by date and calculate daily metrics
daily_analysis = df.groupby(df['date'].dt.date).agg(
    total_tweets=('tweet', 'count'),
    negative_tweets=('sentiment_label', lambda s: (s == 'Negative').sum())
).reset_index()

# Calculate the percentage of negative tweets
daily_analysis['percentage_negative'] = (daily_analysis['negative_tweets'] / daily_analysis['total_tweets']) * 100

# Establish Baseline and Set Crisis Threshold
# Baseline: Average negative sentiment from July 24-25
baseline_neg_perc = daily_analysis[daily_analysis['date'].isin([date(2025, 7, 24), date(2025, 7, 25)])]['percentage_negative'].mean()
crisis_threshold = 25.0  # As defined in the study

# Triggering the Alert
daily_analysis['crisis_alert'] = daily_analysis['percentage_negative'] > crisis_threshold


# --- 5. Display Results ---
# Print the results, highlighting the crisis day, similar to Table 4.1.

print("--- Daily Time-Series Analysis and Crisis Detection ---")
print(f"Baseline Negative Sentiment (July 24-25): {baseline_neg_perc:.1f}%")
print(f"Crisis Threshold Set At: {crisis_threshold:.1f}%\n")

# Format the output to match the dissertation table
output = daily_analysis[['date', 'total_tweets', 'negative_tweets', 'percentage_negative', 'crisis_alert']].copy()
output['percentage_negative'] = output['percentage_negative'].map('{:.1f}%'.format)
output.rename(columns={
    'date': 'Date',
    'total_tweets': 'Total Tweets',
    'negative_tweets': 'Negative Tweets',
    'percentage_negative': 'Percentage Negative',
    'crisis_alert': 'Crisis Alert Triggered'
}, inplace=True)

print(output.to_string(index=False))

# Identify and print the specific crisis event details
crisis_day_data = daily_analysis[daily_analysis['crisis_alert'] == True]
if not crisis_day_data.empty:
    crisis_date = crisis_day_data['date'].iloc[0].strftime('%A, %B %d, %Y')
    crisis_perc = crisis_day_data['percentage_negative'].iloc[0]
    print(f"\nFramework Result: A crisis alert was triggered on {crisis_date}.")
    print(f"The percentage of negative tweets ({crisis_perc:.1f}%) decisively crossed the {crisis_threshold:.1f}% threshold.")