# Movie-Success-Prediction-using-Decision-Tree-Classifier
A Machine Learning project that predicts movie success using a Decision Tree Classifier based on features such as rating, votes, revenue, runtime, and metascore. The project includes data preprocessing, model training, prediction, accuracy evaluation, decision tree visualization, and feature importance analysis using Python and Scikit-learn.


## Machine Learning Concepts Used

- Decision Tree Classifier
- Data Preprocessing
- Handling Missing Values
- Train-Test Split
- Classification
- Accuracy Evaluation
- Decision Tree Visualization

---

## Dataset

Dataset used:
- movie_success_rate.csv

The dataset contains movie-related information including:
- Rating
- Votes
- Revenue
- Runtime
- Metascore
- Success label

---

## Features Used

The following numerical features were used for prediction:

- Rating
- Votes
- Revenue (Millions)
- Runtime (Minutes)
- Metascore

Target column:
- Success

---

## Workflow

1. Load dataset using Pandas
2. Remove missing target values
3. Handle missing feature values
4. Select important numerical features
5. Split dataset into training and testing data
6. Train Decision Tree model
7. Predict movie success
8. Evaluate model accuracy
9. Visualize Decision Tree

---

## Model Accuracy

The model predicts movie success with good classification accuracy.

Example output:

```python
Accuracy: 85.50 %
```

---

## Visualization

The project includes Decision Tree visualization using Matplotlib and Scikit-learn.

The visualization helps understand:
- Decision conditions
- Feature splits
- Classification process
- Final predictions

---

## Libraries Used

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn import tree
```

---

## Future Improvements

- Add more features for better prediction
- Try Random Forest Classifier
- Build a web application using Streamlit or Flask
- Improve accuracy using feature engineering

---

## Author

Blessy Mariya
Artificial Intelligence and Data Science Student
