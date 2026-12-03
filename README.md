# Spaceship Titanic

My solution for the Kaggle Getting Started competition. The task is to predict which passengers were transported to another dimension after the spaceship collided with a spacetime anomaly.

## Approach
- The cabin string is split into deck, cabin number and side.
- Passengers who travel together share a group id, so group size is a feature.
- Total spending across the five amenities, and a flag for spending nothing.
- Cryosleep passengers cannot spend money, so their missing spending is filled with 0.
- Model: histogram-based gradient boosting, which handles the remaining missing values natively.
- 5-fold cross-validation accuracy on the training set: about 0.79.

## Run it
```
pip install scikit-learn pandas
python train.py
```
Put train.csv and test.csv from the competition page (https://www.kaggle.com/c/spaceship-titanic/data) in data/. The script writes submission.csv.
