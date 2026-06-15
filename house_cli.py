import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
train=pd.read_csv("train.csv")
test=pd.read_csv("test.csv")    
y=train["SalePrice"]
X=train.drop(["Id","SalePrice"],axis=1)
X=pd.get_dummies(X)
test_encoded=pd.get_dummies(test)

X,test_encoded=X.align(test_encoded,join="left",axis=1,fill_value=0)
imputer=SimpleImputer(strategy="most_frequent")

X=imputer.fit_transform(X)
model=RandomForestRegressor(n_estimators=100,random_state=42)
model.fit(X, y)
print("\n==House Price Prediction ==")
while True:
    try:
        lot_area = float(input("Enter Lot Area: "))
        overall_qual = int(input("Enter Overall Quality (1-10): "))
        year_built = int(input("Enter Year Built: "))
        garage_cars = int(input("Enter Garage Capacity: "))

        # Create a row with all features initialized to 0
        user_input = pd.DataFrame(
            [[0] * len(pd.get_dummies(train.drop("SalePrice", axis=1)).columns)],
            columns=pd.get_dummies(train.drop("SalePrice", axis=1)).columns
        )

        # Fill features that exist
        if "LotArea" in user_input.columns:
            user_input["LotArea"] = lot_area

        if "OverallQual" in user_input.columns:
            user_input["OverallQual"] = overall_qual

        if "YearBuilt" in user_input.columns:
            user_input["YearBuilt"] = year_built

        if "GarageCars" in user_input.columns:
            user_input["GarageCars"] = garage_cars

        user_input = imputer.transform(user_input)

        prediction = model.predict(user_input)

        print("\nPredicted House Price:")
        print(f"${prediction[0]:,.2f}")

        break

    except ValueError:
        print("Invalid input. Please try again.")