import pandas as pd
from sklearn.svm import SVC
import joblib

df = pd.read_csv("Iris.csv")

# Mapping nhãn species -> số
species_map = {
    "Iris-setosa": 0,
    "Iris-versicolor": 1,
    "Iris-virginica": 2
}
df["label"] = df["Species"].map(species_map)

X = df[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]].values
y = df["label"].values

model = SVC(kernel="linear")
model.fit(X, y)

joblib.dump(model, "svm_model.pkl")
print("Model saved!")