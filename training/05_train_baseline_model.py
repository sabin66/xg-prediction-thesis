import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,roc_curve,roc_auc_score, brier_score_loss,log_loss
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import mlflow
import mlflow.sklearn

mlflow.set_experiment("xg_logistic_regression_baseline")
test_size = 0.25
random_state = 29
max_iter = 1000

with mlflow.start_run(run_name="baseline_logistic_regression"):

    SHOTS_PATH = Path("data/processed/shots_model_input.csv")

    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("random_state", random_state)
    mlflow.log_param("max_iter", max_iter)
    mlflow.log_param("scaler", "StandardScaler")
    mlflow.log_param("dataset", str(SHOTS_PATH))

    data = pd.read_csv(SHOTS_PATH)

    data_x = data.drop('is_goal',axis=1)
    X = pd.get_dummies(
        data_x,columns=['shot_body_part','shot_type','shot_technique','play_pattern'],drop_first=True
    )

    y = data['is_goal']

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=test_size,random_state=random_state)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=max_iter)
    model.fit(X_train,y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]

    fpr,tpr,thresholds = roc_curve(y_test,y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    loss = log_loss(y_test, y_proba)
    brier = brier_score_loss(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print("ROC AUC:", roc_auc_score(y_test, y_proba))
    print("LogLoss:", loss)
    print("Brier Score:", brier)
    print("Confusion matrix:", cm)

    mlflow.log_metric("roc_auc", roc_auc)
    mlflow.log_metric("log_loss", loss)
    mlflow.log_metric("brier_score", brier)

    cm_path = "data/processed/confusion_matrix_baseline.txt"

    with open(cm_path, "w", encoding="utf-8") as file:
        file.write(str(cm))

    roc_curve_path = 'data/processed/roc_curve_baseline.png'
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--") 
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(roc_curve_path)

    mlflow.log_artifact(roc_curve_path)
    mlflow.log_artifact(cm_path)

    mlflow.sklearn.log_model(model,"model")



