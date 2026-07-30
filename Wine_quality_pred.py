import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Reading dataset
data = pd.read_csv("winequality.csv")


print("First 5 rows:")
print(data.head())


print("\nDataset Information:")
print(data.info())


# Data visualization

plt.figure(figsize=(8,5))

sns.countplot(
    x=data["quality"]
)

plt.title("Wine Quality Distribution")
plt.xlabel("Quality")
plt.ylabel("Count")

plt.savefig("quality_distribution.png")

plt.show()


# Separating features and target

X = data.drop("quality", axis=1)

y = data["quality"]


# Splitting dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Creating model

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# Training model

model.fit(
    X_train,
    y_train
)


# Prediction

y_pred = model.predict(X_test)


# Accuracy calculation

accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\nAccuracy:")
print(accuracy)


print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Saving result

with open("output.txt", "w") as file:

    file.write("Wine Quality Prediction Results\n")
    file.write("------------------------------\n\n")

    file.write("Algorithm Used: Random Forest Classifier\n")

    file.write(
        f"Model Accuracy: {accuracy*100:.2f}%\n\n"
    )

    file.write(
        "Prediction completed successfully."
    )


print("\nWine Quality Prediction Completed Successfully!")
