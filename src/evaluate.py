from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, 
                                roc_auc_score,f1_score,precision_score,recall_score)

def evaluate_model(pipeline,X_test,y_test):

    y_pred = pipeline.predict(X_test)

    # Get probability estimates
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("Test results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("precision:", precision_score(y_test, y_pred, zero_division=0))

    print("recall:", recall_score(y_test, y_pred, zero_division=0))
    print("f1:", f1_score(y_test, y_pred, zero_division=0))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,target_names=["ham", "spam"],
        zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nROC-AUC Score:")
    print(roc_auc_score(y_test, y_proba))