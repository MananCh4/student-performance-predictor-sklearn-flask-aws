import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

def evaluateModel(model, xTest, yTest, modelName):
    predictions = model.predict(xTest)

    rmse = np.sqrt(mean_squared_error(yTest, predictions))
    r2 = r2_score(yTest, predictions)

    print(f"\n{modelName} Results:")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R2   : {r2:.4f}")

    return rmse, r2

def compareModels(lr, ridge, rf, rfTuned, xTest, yTest):
    print("\n===== Model Comparison =====")
    lrRmse,    lrR2    = evaluateModel(lr,      xTest, yTest, "Linear Regression")
    ridgeRmse, ridgeR2 = evaluateModel(ridge,   xTest, yTest, "Ridge Regression")
    rfRmse,    rfR2    = evaluateModel(rf,       xTest, yTest, "Random Forest (default)")
    rfTRmse,   rfTR2   = evaluateModel(rfTuned,  xTest, yTest, "Random Forest (tuned)")

    results = {
        "Linear Regression":     {"rmse": lrRmse,    "r2": lrR2},
        "Ridge Regression":      {"rmse": ridgeRmse, "r2": ridgeR2},
        "Random Forest Default": {"rmse": rfRmse,    "r2": rfR2},
        "Random Forest Tuned":   {"rmse": rfTRmse,   "r2": rfTR2},
    }

    # print a clean comparison table
    print("\n" + "="*55)
    print(f"{'Model':<25} {'RMSE':>10} {'R2':>10} {'Rank':>6}")
    print("="*55)

    # rank by rmse
    ranked = sorted(results.items(), key=lambda x: x[1]['rmse'])
    for rank, (name, metrics) in enumerate(ranked, 1):
        marker = " <-- BEST" if rank == 1 else ""
        print(f"{name:<25} {metrics['rmse']:>10.4f} {metrics['r2']:>10.4f} {rank:>6}{marker}")

    print("="*55)

    bestName = ranked[0][0]
    bestRmse = ranked[0][1]['rmse']
    bestR2   = ranked[0][1]['r2']

    print(f"\nWinner: {bestName}")
    print(f"  RMSE : {bestRmse:.4f} (lower is better)")
    print(f"  R2   : {bestR2:.4f}  (higher is better, max=1.0)")
    print(f"  Accuracy: model explains {bestR2*100:.1f}% of grade variation")

    return results

def plotFeatureImportance(model, featureNames):
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1]

    plt.figure(figsize=(10, 6))
    plt.title("Top 10 Important Features")
    plt.bar(range(10), importance[indices[:10]])
    plt.xticks(range(10), [featureNames[i] for i in indices[:10]], rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("featureImportance.png")
    plt.close()
    print("\nFeature importance plot saved as featureImportance.png")

    print("\nTop 10 Features:")
    for i in range(10):
        print(f"  {i+1}. {featureNames[indices[i]]:<20} {importance[indices[i]]:.4f}")