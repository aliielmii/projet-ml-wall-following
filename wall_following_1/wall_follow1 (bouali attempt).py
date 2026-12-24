# -*- coding: utf-8 -*-
"""
Created on Wed Dec 16 11:27:26 2026

@author: USER
"""

import pandas as pd
import numpy as np

#exploration un peu 

df=pd.read_csv("train.csv")
df.shape
df.head 

df.info()   

df.isnull()

print(df.duplicated().sum())

#no need for cleaning i guess , no nan , no duplications , types are good too




#séparation

X=df.drop("class",axis=1)
Y=df['class']


#train test split 

from sklearn.model_selection import train_test_split


X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.2,
    stratify=Y
)

#standardization for ml 

from sklearn.preprocessing import StandardScaler


std=StandardScaler()



X_train=std.fit_transform(X_train)
X_train.shape


X_test=std.transform(X_test)
X_test.shape
