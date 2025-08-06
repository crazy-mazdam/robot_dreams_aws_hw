from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import mlflow

from sklearn.preprocessing import StandardScaler
from mlflow.models.signature import infer_signature

import boto3
import seaborn as sns
import pandas as pd
import os

ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
BUCKET_NAME = "robotdreams-ml-homework"
FILE_PATH = "titanic.csv"
OBJECT_NAME = "datasets/titanic.csv"


s3 = boto3.client('s3', aws_access_key_id=ACCESS_KEY, aws_secret_access_key=SECRET_KEY)
obj = s3.get_object(Bucket=BUCKET_NAME, Key=OBJECT_NAME)

data_df = pd.read_csv(obj['Body'])


features = ['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'embarked', 'who', 'adult_male', 'deck', 'alone']
titanic_df = data_df[features].copy()

# Fill missing values
titanic_df['age'] = titanic_df['age'].fillna(titanic_df['age'].median())
titanic_df['embarked'] = titanic_df['embarked'].fillna('U')
titanic_df['deck'] = titanic_df['deck'].astype('category')
titanic_df['deck'] = titanic_df['deck'].cat.add_categories('U')
titanic_df['deck'] = titanic_df['deck'].fillna('U')


# One-hot encoding
titanic_df = pd.get_dummies(titanic_df, columns=['sex'], drop_first=True)
titanic_df = pd.get_dummies(titanic_df, columns=['who'], drop_first=False)
titanic_df.drop(columns=['who_man','who_woman'], inplace=True)
titanic_df = pd.get_dummies(titanic_df, columns=['embarked', 'deck'], drop_first=False)

# Convert bool columns to int
for col in titanic_df.select_dtypes(include='bool').columns:
    titanic_df[col] = titanic_df[col].astype(int)

# Split features and target
X = titanic_df.drop('survived', axis=1).values
y = titanic_df['survived'].values

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



mlflow.set_tracking_uri("file:./mlruns")  # Make sure it matches UI
mlflow.set_experiment("Test_Experiment")

with mlflow.start_run():
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)

    mlflow.log_metric("accuracy", acc)

    signature = infer_signature(X_train_scaled, preds)

    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        input_example=X_train_scaled[:2],
        signature=signature
    )