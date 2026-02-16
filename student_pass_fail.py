import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,f1_score,roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

df=pd.read_csv('StudentPerformance.csv')
print("dataset shape:",df.shape)
print(df.head())


df["Extracurricular Activities"]=df["Extracurricular Activities"].map({"Yes":1,"No":0})


df["Pass"]=df["Performance Index"].apply(lambda x: 1 if x >=50 else 0)

df.drop(columns=["Performance Index"],axis=1,inplace=True)


features=["Hours Studied","Previous Scores","Extracurricular Activities","Sleep Hours","Sample Question Papers Practiced"]
X=df[features]
y=df["Pass"]


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42, stratify=y)


scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

log_model=LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled,y_train)

dt_model=DecisionTreeClassifier(max_depth=5,random_state=42)
dt_model.fit(X_train,y_train)

rf_model=RandomForestClassifier(n_estimators=100,max_depth=5,random_state=42)
rf_model.fit(X_train,y_train)

def evaluate_model(name,model,X_t,y_t):
    preds=model.predict(X_t)
    probs=model.predict_proba(X_t)[:,1]
    print(f"\n{name}")
    print("-"*len(name))
    print("F1 Score:",round(f1_score(y_t,preds),3))
    print("AUC Score:",round(roc_auc_score(y_t,probs),3))
    print(classification_report(y_t,preds))
    
evaluate_model("Logistic Regression",log_model,X_test_scaled,y_test)
evaluate_model("Decision Tree",dt_model,X_test,y_test)
evaluate_model("Random Forest",rf_model,X_test,y_test)

print("""
      project Summary:
        - Used StudentPerformance.csv
        - Converted Performance Index into Pass/Fail
        - Trained Logistic Regression, Decision Tree, Random Forest
        - Evaluated using F1 Score & ROC-AUC
        - Compared model simplicity vs performance
""")

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": log_model.coef_[0]
})

feature_importance["Absolute Impact"] = feature_importance["Coefficient"].abs()
feature_importance = feature_importance.sort_values(
    by="Absolute Impact",
    ascending=False
)

print("\nFeature Importance (Logistic Regression):")
print(feature_importance)
# ===============================
# 🧪 Test Model with New Input
# ===============================

def predict_student_pass(input_data):
    """
    input_data: dict with keys matching feature names
    """
    # Convert input to DataFrame
    input_df = pd.DataFrame([input_data])

    # Scale input (same scaler used during training)
    input_scaled = scaler.transform(input_df)

    # Predict probability
    pass_prob = log_model.predict_proba(input_scaled)[0][1]

    # Predict class
    prediction = 1 if pass_prob >= 0.5 else 0

    return prediction, pass_prob


# 🔍 Example Test Case

new_student = {
    "Hours Studied": 0,
    "Previous Scores": 40,
    "Extracurricular Activities": 1,
    "Sleep Hours": 8,
    "Sample Question Papers Practiced": 5
}

pred, prob = predict_student_pass(new_student)

print("\nNew Student Prediction:")
print("Prediction:", "PASS ✅" if pred == 1 else "FAIL ❌")
print("Probability of Passing:", round(prob * 100, 2), "%")



joblib.dump(log_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully.")
