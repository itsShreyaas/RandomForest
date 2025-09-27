import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

df = pd.read_csv('Employee_Performance_Retention.csv')

X = df.drop(['Employee_ID', 'Attrition'], axis=1)
y = df['Attrition']

le = LabelEncoder()
X['Department'] = le.fit_transform(X['Department'])
X['Job_Satisfaction_Level'] = le.fit_transform(X['Job_Satisfaction_Level'])
X['Promotion_in_Last_2_Years'] = le.fit_transform(X['Promotion_in_Last_2_Years'])
y = le.fit_transform(y)  # Attrition: No -> 0, Yes -> 1

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

feat_importances = pd.Series(rf.feature_importances_, index=X.columns)
feat_importances.sort_values().plot(kind='barh', figsize=(8,6))
plt.title("Feature Importance")
plt.show()
