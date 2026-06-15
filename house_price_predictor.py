import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
import numpy as np
from sklearn.metrics import mean_squared_error
train=pd.read_csv("train.csv")
test=pd.read_csv("test.csv")

train_ids=train["Id"]
test_ids=test["Id"]

y=train["SalePrice"]
X=train.drop(["Id","SalePrice"],axis=1)
X=pd.get_dummies(X)
test=pd.get_dummies(test)

X,test=X.align(test,join="left",axis=1)
imputer=SimpleImputer(strategy="median")
X=imputer.fit_transform(X)
test=imputer.transform(test)
model=RandomForestRegressor(n_estimators=100,random_state=42)
model.fit(X, y)

train_predictions=model.predict(X)
test_predictions=model.predict(test)

train_output=pd.DataFrame({"Id":train_ids,"SalePrice":train_predictions})
train_output.to_csv("train_predictions.csv",index=False)
test_output=pd.DataFrame({"Id":test_ids,"SalePrice":test_predictions})
test_output.to_csv("test_predictions.csv",index=False)

rmse=np.sqrt(mean_squared_error(y, train_predictions))
print(f"Train RMSE: {rmse:.2f}")

print("done")