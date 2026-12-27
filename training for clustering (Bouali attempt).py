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




#séparation

X=df.drop("class",axis=1)



#train test split 

from sklearn.model_selection import train_test_split


X_train, X_test, = train_test_split(
    X, 
    test_size=0.2,
    random_state=42      #meme split a chaque execution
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



#choix de k : on compare plusieurs valeurs

from sklearn.metrics import silhouette_score

for k in range(2, 7):
    essai = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_train)
    print("k =", k, "silhouette :", round(silhouette_score(X_train, essai.labels_), 3), "inertie :", round(essai.inertia_))

#les silhouettes sont presque egales (environ 0.14), aucun k ne se detache
#on garde k=2 car le dataset a 2 classes

km = KMeans(n_clusters=2, random_state=42, n_init=10)

km.fit(X_train)

clusters = km.labels_





#evaluation phase



score = silhouette_score(X_train, clusters)

print("Silhouette Score:", score)     #score 0.14 very close to 0 , so overlapped clusters 
                                      # not bad but not good asw



#inertia

print("Inertia:", km.inertia_)

# l'inertie seule ne suffit pas (elle augmente avec le nombre de lignes)
# on la compare a l'inertie sans clustering (un seul groupe)

inertie_1 = KMeans(n_clusters=1, random_state=42, n_init=10).fit(X_train).inertia_
print("Baisse de l'inertie avec k=2 :", round(100 * (1 - km.inertia_ / inertie_1), 1), "%")

# baisse faible, donc les clusters ne sont pas compacts








