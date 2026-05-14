import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn import tree

df = pd.read_csv(r"C:\Users\BLESSY\Documents\DECISION_TREE\movie_success_rate.csv")
print(df.head())
df = df.dropna(subset=["Success"])
X = df[[
    "Rating",
    "Votes",
    "Revenue (Millions)",
    "Runtime (Minutes)",
    "Metascore"
]]
Y = df["Success"]
X = X.fillna(X.mean())
x_train, x_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)
model = DecisionTreeClassifier()
model.fit(x_train, y_train)
prediction = model.predict(x_test)
accuracy = accuracy_score(y_test, prediction)
print("Accuracy:", round(accuracy * 100, 2), "%")


import matplotlib.pyplot as plt
from sklearn import tree
plt.figure(figsize=(20,10))
tree.plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Not Successful", "Successful"],
    filled=True
)
plt.title("Decision Tree Visualization")
plt.show()