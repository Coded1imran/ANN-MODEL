import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("student-mat.csv", sep=";")

print("Shape:", df.shape)
print(df.head())
print("Missing values:", df.isnull().sum().sum())

df = pd.get_dummies(df, drop_first=True)

X = df.drop("G3", axis=1)
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n--- RESULTS ---")
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))
print("\nFirst 5 predictions vs real:")
for i in range(5):
    print(f"Predicted: {predictions[i]:.1f} | Real: {y_test.iloc[i]}")




















    

