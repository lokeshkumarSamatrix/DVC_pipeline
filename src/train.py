import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import yaml

# load params.yaml file
params=yaml.safe_load(open("/home/lokesh_kumar/DVC_pipeline/params.yaml"))["train"]

print(params)
print(type(params))

# load data
df=pd.read_csv("/home/lokesh_kumar/DVC_pipeline/data/breast_cancer.csv")
X=df.drop("target",axis=1)
y=df["target"]

# split data
X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=params["random_state"],test_size=params["test_size"])



# train model
model=RandomForestClassifier(random_state=params["random_state"],n_estimators=params["n_estimators"])
model.fit(X_train,y_train)

# save model
joblib.dump(model,"model.pkl")