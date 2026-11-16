"""Run the full pipeline: uv run python -m fraud_detection.pipeline"""

from fraud_detection.config import load_config
from fraud_detection.data import load_data
from fraud_detection.evaluate import evaluate
from fraud_detection.features import prepare_data
from fraud_detection.train import train_model


def main():
    cfg = load_config()

    print("Step 1/4: Loading data")
    df = load_data(cfg["data"]["raw_path"])

    print("Step 2/4: Preparing features")
    X_train, X_test, y_train, y_test = prepare_data(df, cfg)

    print("Step 3/4: Training model")
    model = train_model(X_train, y_train, cfg)

    print("Step 4/4: Evaluating")
    metrics = evaluate(model, X_test, y_test)
    print(metrics)


if __name__ == "__main__":
    main()
