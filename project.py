import pandas as pd 
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("student/student-mat.csv", sep=';')
y = df['G3']

df.head(10)


X = df.drop('G3', axis=1)
X.head(10)

for col in X.columns:
    if X[col].dtype == 'object':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col]) 
X.head(10)  
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

y_test.head(10)
model = XGBRegressor(
    n_estimators=500,    
    learning_rate=0.05,  
    max_depth=5,         
    subsample=0.8,       
    colsample_bytree=0.8
)

model.fit(X_train, y_train)
    
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("MSE:", mse) # under 4 or 5 is good 
print("R2 Score:", r2) # nearst to 1 model is good 

result = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(result.head(10))


plt.figure(figsize=(7,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual G3")
plt.ylabel("Predicted G3")
plt.title("Actual vs Predicted Grades (G3)")
plt.grid()
plt.show()


plt.figure(figsize=(7,5))
sns.histplot(y, kde=True)
plt.title("Distribution of Final Grade (G3)")
plt.xlabel("Grade")
plt.ylabel("Count")
plt.show()


plt.figure(figsize=(10,6))
sns.barplot(x=model.feature_importances_, y=X.columns)
plt.title("Feature Importance (XGBoost)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()



