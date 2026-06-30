import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,roc_curve,roc_auc_score, brier_score_loss,log_loss
from sklearn.preprocessing import StandardScaler
from pathlib import Path

SHOTS_PATH = Path("data/processed/shots_model_input.csv")

data = pd.read_csv(SHOTS_PATH)

data_x = data.drop('is_goal',axis=1)
X = pd.get_dummies(
    data_x,columns=['shot_body_part','shot_type','shot_technique','play_pattern'],drop_first=True
)

y = data['is_goal']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.25,random_state=29)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

fpr,tpr,thresholds = roc_curve(y_test,y_proba)
roc_auc = roc_auc_score(y_test, y_proba)
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print("LogLoss:", log_loss(y_test, y_proba))
print("Brier Score:", brier_score_loss(y_test, y_proba))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))

plt.figure()
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--") 
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()



