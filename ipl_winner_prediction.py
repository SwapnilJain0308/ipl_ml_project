import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

matches = pd.read_csv("matches.csv")
df = matches[['team1','team2','toss_winner','toss_decision','venue','winner']].dropna()

team_encoder = LabelEncoder()
venue_encoder = LabelEncoder()
decision_encoder = LabelEncoder()
winner_encoder = LabelEncoder()

df['team1'] = team_encoder.fit_transform(df['team1'])
df['team2'] = team_encoder.transform(df['team2'])
df['toss_winner'] = team_encoder.transform(df['toss_winner'])

df['venue'] = venue_encoder.fit_transform(df['venue'])
df['toss_decision'] = decision_encoder.fit_transform(df['toss_decision'])
df['winner'] = winner_encoder.fit_transform(df['winner'])

X = df.drop('winner', axis=1)
y = df['winner']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

def predict_match(team1, team2, toss_winner, toss_decision, venue):
    input_data = pd.DataFrame([[
        team_encoder.transform([team1])[0],
        team_encoder.transform([team2])[0],
        team_encoder.transform([toss_winner])[0],
        decision_encoder.transform([toss_decision])[0],
        venue_encoder.transform([venue])[0]
    ]], columns=X.columns)

    pred = model.predict(input_data)
    return winner_encoder.inverse_transform(pred)[0]

print("Prediction:", predict_match(
    "Mumbai Indians",
    "Chennai Super Kings",
    "Mumbai Indians",
    "bat",
    "Wankhede Stadium"
))