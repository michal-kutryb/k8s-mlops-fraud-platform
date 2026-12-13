import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

print("Wczytywanie danych...")
df = pd.read_csv("creditcard.csv")

df_sample = df.sample(n=50000, random_state=42)

X = df_sample.drop(columns=["Class", "Time"])
y = df_sample["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Trenowanie modelu...")
model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
score = f1_score(y_test, y_pred)
print(f"F1-Score modelu bazowego: {score:.4f}")
print(classification_report(y_test, y_pred))

joblib.dump(model, "model.pkl")
X_train.to_csv("reference_data.csv", index=False)
print("Zapisano model.pkl oraz reference_data.csv!")