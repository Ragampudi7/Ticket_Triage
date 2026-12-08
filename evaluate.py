"""Run: python evaluate.py"""
from sklearn.metrics import classification_report, confusion_matrix

from app.model import cross_validate

y_true, y_pred = cross_validate()
labels = sorted(set(y_true))
print(classification_report(y_true, y_pred, digits=3))
print("Confusion matrix (rows = actual, columns = predicted)", labels)
print(confusion_matrix(y_true, y_pred, labels=labels))
