import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

#load the dataset
housing = pd.read_csv("housing.csv")

# create a stratified split based on the median income category

housing["income_cat"] = pd.cut(housing["median_income"],
                               bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                               labels=[1, 2, 3, 4, 5])


split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing["income_cat"]):
    strat_train_set = housing.loc[train_index].drop("income_cat", axis=1)
    strat_test_set = housing.loc[test_index].drop("income_cat", axis=1)


#Work on a copy training data
housing = strat_train_set.copy()

#separate the predictors and the labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

#separe numerical and categorical columns
num_attribs = housing.drop("ocean_proximity", axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

#pipelines
#Numerical Pipeline

num_pipeline = Pipeline([
    ("imputer" , SimpleImputer(strategy="median")),
    ("std_scaler" , StandardScaler())
])

# Categorical Pipeline
cat_pipeline = Pipeline([
    ("onehot" , OneHotEncoder(handle_unknown="ignore"))
])

#full pipeline 

full_pipeline = ColumnTransformer([
    ("num" , num_pipeline , num_attribs),
    ("cat" , cat_pipeline , cat_attribs)
])

#transform the data
housing_prepared = full_pipeline.fit_transform(housing)

print(housing_prepared.shape)

# Train the model
# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)
 
# Decision Tree
tree_reg = DecisionTreeRegressor(random_state=42)
tree_reg.fit(housing_prepared, housing_labels)
 
# Random Forest
forest_reg = RandomForestRegressor(random_state=42)
forest_reg.fit(housing_prepared, housing_labels)
 
# Predict using training data
lin_preds = lin_reg.predict(housing_prepared)
tree_preds = tree_reg.predict(housing_prepared)
forest_preds = forest_reg.predict(housing_prepared)
 
# Calculate RMSE
# lin_rmse = root_mean_squared_error(housing_labels, lin_preds)
lin_rmses = -cross_val_score(
    lin_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
# tree_rmse = root_mean_squared_error(housing_labels, tree_preds)
# Evaluate Decision Tree with cross-validation
tree_rmses = -cross_val_score(
    tree_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
# forest_rmse = root_mean_squared_error(housing_labels,forest_preds)

forest_rmses = -cross_val_score(
    forest_reg,
    housing_prepared,
    housing_labels,
    scoring="neg_root_mean_squared_error",
    cv=10
)
 
print("Linear Regression RMSE:", lin_rmses)
print("\nCross-Validation Performance (linear):")
print(pd.Series(lin_rmses).describe())
# print("Decision Tree RMSE:", tree_rmse)
print("Decision Tree CV RMSEs:", tree_rmses)
print("\nCross-Validation Performance (Decision Tree):")
print(pd.Series(tree_rmses).describe())
print("Random Forest RMSE:", forest_rmses)
print("\nCross-Validation Performance (Random Forest):")
print(pd.Series(forest_rmses).describe())

