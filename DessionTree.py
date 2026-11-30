import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier

#from sklearn.ensemble import RandomForestClassifier
#from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# 

df = pd.read_csv(r'D:\\Programming\\AI\\mater\\data\\train.csv') 

# print(df.head())
print(df.info())
print("---------")
print(df.describe())
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.3, random_state=42)
le = LabelEncoder()
xtrain["Sex"] = le.fit_transform(xtrain["Sex"])
xtest["Sex"] = le.fit_transform(xtest["Sex"])
xtrain=pd.get_dummies(xtrain, columns=["Sex", "Embarked"],drop_first=True)
xtest=pd.get_dummies(xtest, columns=["Sex", "Embarked"],drop_first=True)




# df["Age"].fillna(df["Age"].mean(), inplace=True)
# df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
# df.drop(columns=["Cabin"], inplace=True)
# df.drop(columns=["Name"], inplace=True)
# df.drop(columns=["Ticket"], inplace=True)
# df.drop(columns=["PassengerId"], inplace=True)

# x=df.drop(columns=["Survived"])
# y=df["Survived"]

