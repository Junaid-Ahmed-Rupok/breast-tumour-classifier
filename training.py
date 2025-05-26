import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# loading the necessary components
df = joblib.load('cleaned dataframe.pkl')

# splitting the dataset
x = df.drop(columns=['diagnosis', 'id'])
y = df['diagnosis']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# standardizing the features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# 1. feature selection for the xgboost
xg_feature_model = XGBClassifier(random_state=42)
xg_feature_model.fit(x_train, y_train)
xg_feature_importance = xg_feature_model.feature_importances_
xg_feature_series = pd.Series(xg_feature_importance, index=x_train.columns).sort_values(ascending=False)
xg_features = xg_feature_series.head(10).index.tolist()

# 2. feature selection for the adaboost
ad_feature_model = AdaBoostClassifier(random_state=42)
ad_feature_model.fit(x_train, y_train)
ad_feature_importance = ad_feature_model.feature_importances_
ad_feature_series = pd.Series(ad_feature_importance, index=x_train.columns).sort_values(ascending=False)
ad_features = ad_feature_series.head(10).index.tolist()

# 3. feature selection for the decision tree
dt_feature_model = DecisionTreeClassifier(random_state=42) # defining decision tree
dt_feature_model.fit(x_train, y_train)
dt_feature_importance = dt_feature_model.feature_importances_
dt_feature_series = pd.Series(dt_feature_importance, index=x_train.columns).sort_values(ascending=False)
dt_features = dt_feature_series.head(10).index.tolist()

# 4. feature selection for the random forest
rf_feature_model = RandomForestClassifier(random_state=42)
rf_feature_model.fit(x_train, y_train)
rf_feature_importance = rf_feature_model.feature_importances_
rf_feature_series = pd.Series(rf_feature_importance, index=x_train.columns).sort_values(ascending=False)
rf_features = rf_feature_series.head(10).index.tolist()


# cross-validation technique
models = {
    'XGBoost': (XGBClassifier(n_estimators=200, learning_rate=0.2, random_state=42), xg_features, x_train[xg_features]),
    'Adaboost': (AdaBoostClassifier(n_estimators=200, learning_rate=0.2, random_state=42), ad_features, x_train[ad_features]),
    'Lasso': (LogisticRegression(penalty='l1', solver='liblinear', C=1.0, random_state=42), x_train.columns, x_train_scaled),
    'Decision Tree': (DecisionTreeClassifier(random_state=42), dt_features, x_train[dt_features]),
    'Random Forest': (RandomForestClassifier(random_state=42), rf_features, x_train[rf_features]),
    'SVM': (SVC(random_state=42), x_train.columns, x_train_scaled)
}

best_score, best_name, best_model, best_features = 0, None, None, None

for name, (model, features, x) in models.items():
    score = cross_val_score(model, x, y_train, cv=5).mean()
    if score > best_score:
        best_score, best_name, best_model, best_features = score, name, model, features


if best_name in ['Lasso', 'SVM']:
    best_model.fit(x_train_scaled, y_train)
    predictions = best_model.predict(x_test_scaled) # predicting using the best model
else:
    best_model.fit(x_train[best_features], y_train)
    predictions = best_model.predict(x_test[best_features]) # predicting using the best model
    

joblib.dump(best_model, 'model.pkl') # dumping the model
joblib.dump(best_features, 'features.pkl') # dumping the features
joblib.dump(best_name, 'model_name.pkl')

print(f"The best model is {best_name}")

# classifcation report
print("Classification Report")
print(classification_report(y_test, predictions))


# graphical representations
cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots(1, 1)
ax.set_xlabel(f"Actual data")
ax.set_ylabel(f"predicted data")
ax.set_title(f"Prediction comparison")
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
            xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
plt.show()