# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 11:27:26 2026

@author: USER
"""

import pandas as pd
import numpy as np

#exploration un peu 

df=pd.read_csv("train_1.csv")
df.shape
print(df.head())

df.info()   

print(df.isnull().sum().sum())   #total des valeurs manquantes

print(df.duplicated().sum())

#no need for cleaning i guess , no nan , no duplications , types are good too




#separation

X=df.drop("class",axis=1)
Y=df['class']


#train test split 

from sklearn.model_selection import train_test_split


X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    stratify=Y,
    random_state=42      #meme split a chaque execution
)

#standardization for ml 

from sklearn.preprocessing import StandardScaler


std=StandardScaler()



X_train=std.fit_transform(X_train)
X_train.shape


X_test=std.transform(X_test)
X_test.shape






#training phase

from sklearn.linear_model import LogisticRegression

# model
LR = LogisticRegression()

# Training
LR.fit(X_train, Y_train)

# Prediction
Y_pred = LR.predict(X_test)










#evaluation phase?

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Accuracy
print("Accuracy:", accuracy_score(Y_test, Y_pred))

# Confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(Y_test, Y_pred))

# Classification report
print("Classification Report:")
print(classification_report(Y_test, Y_pred))