import pandas as pd
import joblib
import yaml
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


# load params.yaml file
params=yaml.safe_load(open("/home/lokesh_kumar/DVC_pipeline/params.yaml"))["train"]

# load data
df=pd.read_csv("/home/lokesh_kumar/DVC_pipeline/data/breast_cancer.csv")
X=df.drop("target",axis=1)
y=df["target"]

# split data
X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=params["random_state"],test_size=params["test_size"])

# load model
model=joblib.load("/home/lokesh_kumar/DVC_pipeline/model.pkl")

# predict  and evaluate
y_pred=model.predict(X_test)
accuracy=accuracy_score(y_test,y_pred)
print(accuracy)

# save metrics
with open("/home/lokesh_kumar/DVC_pipeline/metrics.json","w") as f:
    f.write(f'{{"accuracy": {accuracy:.4f}}}')
 