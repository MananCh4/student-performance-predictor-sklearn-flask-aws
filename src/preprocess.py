import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def loadData(filePath):
    # load the student dataset
    df = pd.read_csv(filePath)
    return df

def encodeData(df):
    # encode all text columns to numbers
    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])
    return df

def prepareData(filePath):
    df = loadData(filePath)
    df = encodeData(df)

    # G3 is our target (final grade 0-19)
    X = df.drop(columns=['G3'])
    y = df['G3']

    # split into 80% train and 20% test
    xTrain, xTest, yTrain, yTest = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return xTrain, xTest, yTrain, yTest, X.columns.tolist()