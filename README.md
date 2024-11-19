# Problem Set: Cost Function Fun

You may complete the following entirely in a Jupyter notebook.
Use the LateX interpreter in a markdown cell where needed.

## Problem 1: Regularization

A linear model such as logistic regression or linear regression might
overfit the data when there is a large number of features. One way to
address this issue is to regularize or shrink the contribution of some
of the features, by reducing the magnitude of their corresponding
weights or coefficients. By doing so, we can reduce the variance of the
predicted values, and we can enhance the interpretability of the linear
model by determining a smaller subset of the most important
features.This is achieved by adding a penalty or regularization term to
the cost function, which forces the learning algorithm to not only fit
the data but also to keep the weights of the model as small as possible.

### Regularized versions of linear regression

One way to regularize the linear regression is to modify the cost
function as follows:

![Ridge](Images/RidgeMSE.png)

also known as the $\(\ell_2\)$-norm of
the weight vector -  is the regularization term or shrinkage penalty. 

$\(\lambda\)$ is the regularization hyperparameter that you can use to
control how much you want to regularize the model. Note that it is
important to scale the data before performing regularization.

1. Regularization hyperparameter:
- What is the difference between a model's parameter and a model's hyperparameter?
- As we incease $\(\lambda\)$ from 0, how will the training MSE (mean-squared error) change? How will the test MSE change? Sketch the bias-variance trade-off.
- Suppose you used regularized linear regression and noticed that the training and validation errors are almost equal and high. Should you increase or decrease the regularizarion hyperparameter $\(\lambda\)$?

2. Regularizing linear regression using the $\(\ell_2\)$-norm is known as the ridge regression. There is another version of regularized linear regression knowsn as the Lasso regression, defined as follows:

![LASSO](Images/LASSOMSE.png)

is known as the $\(\ell_1\)$-norm of the weight vector. An important characteristc of the Lasso regression is
that it can force some of the weights to be exactly equal to zero when the hyperparameter $\(\lambda\)$ is high enough. On the other hand, ridge regression shrinks all of the weights toward zero but does not set any of them to zero.

- Using [```make_regression```](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_regression.html) Generate a regression dataset using the following code block:

  ```X, y = make_regression(n_samples=200, n_features=50, n_informative=10, noise=10, random_state=42)```
  
- Split the data into $80\\%$ for training and $20\\%$ for testing using ```train_test_split```. Set the ```random_state``` to 23.
- Part 1: Use the [```Ridge```](https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.Ridge.html) implementation in scikit-learn and fit several ridge regression models to the training data. Use a different $\(\lambda\)$ - ($\alpha$ in scikit-learn) for each of these models (you can try values in ```np.arange(0,100,0.1)```. For each fitted model extract its coefficients and compute their norms. How is the norm of the coefficients changing by varying the hyperparameter $\(\lambda\)$. Make sure to scale the data before fitting each model.
- Part 2: Perform cross validation on the training dataset, to select the best model between:
  [```linear regression```](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html\#sklearn.linear_model.LinearRegression),[```Lasso```](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html\#sklearn.linear_model.Lasso), and [```Ridge```](https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.Ridge.html). For each of the ridge regression and lasso models, try different values for $\(\lambda\)$ (or $\alpha$ in sklearn), and then choose a final model and evaluate it on the test set. Note: to perform cross-validation (5-fold), you can use [```cross_validate```](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_validate.html?highlight=cross\%20validate\#) and specify the scoring as ```neg_mean_squared_error``` or ```mean_squared_error```.

As mentioned in lecture, Logistic regression can be also extended by including a regularization term to the cost
function of logistic regression. The regularization term can be in terms of the $\(\ell_2\)$-norm or $\(\ell_1\)$-norm of the weight vector.

## Problem 2: Class Weighted Algorithm

We've seen that the cost functions used in training the machine models can be written as:

![Cost Function](Images/LossFunction.png)

ML models used for classification assume that there is an equal number of samples observed from each class, and that all losses incured due to missclassification are the same. However, this is not always the case,
as the data might be imbalanced and where the minority class is the class of interest for us.

One way to mitigate the class imbalances is to modify the cost function to the following:

![Class Weighted Cost Function](Images/ClassWeightedCostFunction.png)

$\(v_1\)$ and $\(v_0\)$ are weights assigned to each class, where the $\(v\)$ hyperparameters are chosen in order to draw the attention of the learning algorithm to the minoriy class. When the weighted version of the cost function is implemented, we refer to the modified version of the algorithm as the class weighted algorithm or weighted algorithm.

- If class 1 is the minority class, how should $\(v_1\)$ be chosen with respect to $\(v_0\)$?
- Load the ```creditcard.csv``` data.
   -  The last column represents the class label. Check the proportion of each class and comment on the severity of the class imbalance.
   -  Split the data into training and testing (20% for testing).
   -  Process the training set by scaling the features using ```StandardScaler```, scale the testing set in the same way.
   -  Fit two models on the training data: logistic regression and weighted logistic regression (by setting ```class_weight``` to "balanced").
   -  Test the two models on the testing set using the recall score.
 
