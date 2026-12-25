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
df.head 

df.info()   

df.isnull()

print(df.duplicated().sum())

#no need for cleaning i guess , no nan , no duplications , types are good too




#séparation

X=df.drop("class",axis=1)



#train test split 

from sklearn.model_selection import train_test_split


X_train, X_test, = train_test_split(
    X, 
    test_size=0.2,
    
    
)

#standardization for ml 

from sklearn.preprocessing import StandardScaler


std=StandardScaler()



X_train=std.fit_transform(X_train)
X_train.shape
X_train[:10]


X_test=std.transform(X_test)
X_test.shape






#training phase for clustering

from sklearn.cluster import KMeans



km = KMeans(n_clusters=2, random_state=42, n_init=10)

km.fit(X_train)

clusters = km.labels_





#evaluation phase

from sklearn.metrics import silhouette_score



score = silhouette_score(X_train, clusters)

print("Silhouette Score:", score)     #score 0.14 very close to 0 , so overlapped clusters 
                                      # not bad but not good asw



#inertia

print("Inertia:", km.inertia_)

# big value of inertia so the clusters are not tight








