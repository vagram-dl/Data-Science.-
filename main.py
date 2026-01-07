import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc


df = pd.read_csv("hello.csv")
print(df.head())

print("Размер: ",df.shape)

print(df.info())

print(df.describe())

df_2020 = df[df["Year"] == 2020]
plt.figure(figsize=(10,5))
sns.barplot(x="Country", y="Diabetes_prevalence_%_adults", data = df_2020)
plt.xticks(rotation = 45)
plt.title("Diabetes prevalence in 2020")
plt.show()

plt.figure(figsize=(10,5))
sns.barplot(x="Country",y="Smoking_prevalence_%_adults", data = df_2020, palette="mako")
plt.xticks(rotation=45)
plt.title("Smoking prevalence in 2020")
plt.show()

plt.figure(figsize=(10,5))
sns.barplot(x="Country", y="Insufficient_activity_%_adults", data = df_2020, palette = "rocket")
plt.xticks(rotation=45)
plt.title("Insufficient physical activity in 2020")
plt.show()

threshold_q75 = df["CVD_death_rate_per_100k"].quantile(0.75)
df["High_CVD_q75"] = (df["CVD_death_rate_per_100k"] > threshold_q75).astype(int)

X = df[[

    "Diabetes_prevalence_%_adults",
    "Smoking_prevalence_%_adults,"
    "Insufficient_activity_%_adults",
    "Low_fruit_veg_%_deaths",
    "High_sodium_%_deaths"
]]

y = df["High_CVD"]

print("Размер X:",X.shape)
print("Размер y:",y.shape)

model = LogisticRegression(max_iter=1000)
model.fit(X,y)

y_pred = model.predict(X)

print("Accuracy:",accuracy_score(y,y_pred))
print(classification_report(y,y_pred))

coeffs = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient:":model.coef_[0]
})

print(coeffs)

y_prob = model.predict_proba(X)[:,1]


fpr, tpr, thresholds = roc_curve(y,y_prob)
roc_auc = roc_auc_score(y,y_prob)

plt.figure(figsize(7,5))
plt.plot(fpr, tpr, color="blue", label = f"ROC curve (AUC={roc_auc:.2f})")
plt.plot([0,1], [0,1], color="red", linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.show()