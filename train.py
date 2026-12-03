import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def add_features(df):
    df = df.copy()
    cabin = df["Cabin"].str.split("/", expand=True)
    df["Deck"], df["CabinNum"], df["Side"] = cabin[0], pd.to_numeric(cabin[1]), cabin[2]
    df["Group"] = df["PassengerId"].str.split("_").str[0]
    df["GroupSize"] = df.groupby("Group")["PassengerId"].transform("count")
    df["TotalSpend"] = df[SPEND].sum(axis=1)
    # Cryosleep passengers cannot spend money, so missing spending is 0 for them.
    asleep = df["CryoSleep"] == True
    df.loc[asleep, SPEND] = df.loc[asleep, SPEND].fillna(0)
    df["NoSpend"] = (df["TotalSpend"] == 0).astype(int)
    for c in ["CryoSleep", "VIP"]:
        df[c] = df[c].map({True: "yes", False: "no"})
    return df.drop(columns=["PassengerId", "Cabin", "Name", "Group"])


y = train["Transported"].astype(int)
X, X_test = add_features(train.drop(columns="Transported")), add_features(test)
cat = X.select_dtypes(exclude="number").columns.tolist()

pre = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)],
    remainder="passthrough",
)
model = Pipeline([
    ("pre", pre),
    ("gb", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                          max_depth=4, random_state=0)),
])

scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print(f"5-fold CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

model.fit(X, y)
pred = model.predict(X_test).astype(bool)
pd.DataFrame({"PassengerId": test["PassengerId"], "Transported": pred}).to_csv(
    "submission.csv", index=False)
print("submission.csv rows:", len(pred))
