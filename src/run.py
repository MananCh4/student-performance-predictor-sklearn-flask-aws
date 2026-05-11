import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import prepareData
from src.train import trainAllModels
from src.evaluate import compareModels, plotFeatureImportance

def main():
    dataPath = "data/student-por.csv"

    print("Loading and preparing data...")
    xTrain, xTest, yTrain, yTest, featureNames = prepareData(dataPath)
    print(f"Train size: {len(xTrain)}, Test size: {len(xTest)}")

    # train all 4 models
    lr, ridge, rf, rfTuned = trainAllModels(xTrain, yTrain)

    # compare all 4 models
    results = compareModels(lr, ridge, rf, rfTuned, xTest, yTest)

    # feature importance from tuned random forest
    plotFeatureImportance(rfTuned, featureNames)

    # print best model
    bestModel = min(results, key=lambda x: results[x]['rmse'])
    print(f"\nBest Model: {bestModel}")
    print(f"  RMSE: {results[bestModel]['rmse']:.4f}")
    print(f"  R2  : {results[bestModel]['r2']:.4f}")

if __name__ == "__main__":
    main()