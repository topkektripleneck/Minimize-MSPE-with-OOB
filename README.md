# Final Project: Random Forest Regressor

This project implements a high-performance Random Forest regression model to predict a target variable `Y` based on a set of predictors. It is written in R and uses Quarto (`.qmd`) for documentation and execution. 

## Overview
The primary goal of the script is to minimize Mean Squared Prediction Error (MSPE) using an Out-Of-Bag (OOB) validation strategy. The automated pipeline consists of the following phases:
1. **Data Preprocessing**: Checks for severity of skewness in the predictors and the target variable `Y`, applying a `log(1+x)` transformation if necessary to stabilize variance.
2. **Variable Ranking**: Uses the `ranger` package to fit an initial Random Forest and rank variables by permutation importance.
3. **Iterative OOB Subset Selection**: Trains multiple RF models with varying subsets of top-ranked predictors (from k=2 to 18) to find the optimal number of predictors.
4. **Hyperparameter Tuning**: Performs a parallel grid search over `mtry` and `min.node.size` using the optimal predictor subset to find the best configuration that minimizes OOB MSPE.
5. **Final Prediction**: Trains the final robust tree ensemble and generates predictions on the test dataset, reversing any target transformations, and then outputs to `submission.csv`.

## Dependencies
The project requires R and the following packages:
- `ranger`: Fast implementation of Random Forests
- `moments`: For calculating skewness
- `doParallel` & `foreach`: For multi-core parallelization
- `dplyr`: For data manipulation

You can install these packages in R using:
```R
install.packages(c("ranger", "moments", "doParallel", "dplyr", "foreach"))
```

## How to Run
1. Ensure your working directory contains the script (`Final Project-1.qmd`) and the datasets.
2. The datasets must be named:
   - `training_data.csv` (Must contain the target variable in a column named `Y` along with the predictors)
   - `test_predictors.csv` (Must contain the same predictor columns as the training data)
3. Compile the Quarto document or execute the R code chunk within an R execution environment (like RStudio).
4. The output predictions will be saved automatically to `submission.csv` in the same directory.
