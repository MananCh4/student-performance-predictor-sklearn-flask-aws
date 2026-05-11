import joblib
import optuna
import warnings
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

def trainLinearRegression(xTrain, yTrain):
    # baseline linear regression
    model = LinearRegression()
    model.fit(xTrain, yTrain)
    return model

def trainRidge(xTrain, yTrain):
    # ridge regression with alpha=1.0 (default regularization)
    model = Ridge(alpha=1.0)
    model.fit(xTrain, yTrain)
    return model

def trainRandomForest(xTrain, yTrain):
    # random forest with sensible default params
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(xTrain, yTrain)
    return model

def tuneRandomForest(xTrain, yTrain):
    # random forest tuned with optuna HPO
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
        }
        model = RandomForestRegressor(**params, random_state=42)
        model.fit(xTrain, yTrain)
        return r2_score(yTrain, model.predict(xTrain))

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30)

    bestModel = RandomForestRegressor(
        **study.best_params, random_state=42
    )
    bestModel.fit(xTrain, yTrain)
    return bestModel, study.best_params

def trainAllModels(xTrain, yTrain):
    print("Training Linear Regression...")
    lr = trainLinearRegression(xTrain, yTrain)

    print("Training Ridge Regression...")
    ridge = trainRidge(xTrain, yTrain)

    print("Training Random Forest (default params)...")
    rf = trainRandomForest(xTrain, yTrain)

    print("Tuning Random Forest with Optuna...")
    rfTuned, bestParams = tuneRandomForest(xTrain, yTrain)
    print(f"Best params found: {bestParams}")

    # save all models
    joblib.dump(lr,      'linearRegression.joblib')
    joblib.dump(ridge,   'ridge.joblib')
    joblib.dump(rf,      'randomForest.joblib')
    joblib.dump(rfTuned, 'randomForestTuned.joblib')

    print("All models saved.")
    return lr, ridge, rf, rfTuned