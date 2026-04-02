"""Single-record and batch prediction CLI for Boston Housing prices."""

import argparse
import pathlib

import joblib
import pandas as pd


def load_model(path="models/best_model.joblib"):
    """Load a persisted sklearn pipeline."""
    model = joblib.load(path)
    print(f"Model loaded <- {path}")
    return model


def save_model(model, path="models/best_model.joblib"):
    """Persist a fitted pipeline to disk."""
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved -> {path}")


def predict_one(record: dict, model=None, model_path=None) -> dict:
    """Predict the median house value for a single record.

    Parameters
    ----------
    record : dict
        Feature values (raw, pre-transform).
    model : fitted pipeline, optional
    model_path : str, optional
        Loaded if *model* is None.

    Returns
    -------
    dict  with ``predicted_price``.
    """
    if model is None:
        model = load_model(model_path)
    df_input = pd.DataFrame([record])
    prediction = model.predict(df_input)[0]
    return {"predicted_price": round(float(prediction), 4)}


def predict_dataset(input_path, model=None, model_path=None, output_path=None):
    """Score every row in a CSV and optionally save results.

    Parameters
    ----------
    input_path : str
    model : fitted pipeline, optional
    model_path : str, optional
    output_path : str, optional

    Returns
    -------
    pd.DataFrame  with an extra ``predicted_price`` column.
    """
    if model is None:
        model = load_model(model_path)

    df = pd.read_csv(input_path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

    id_cols = ["id", "unnamed:_0", "index"]
    df.drop(columns=[c for c in id_cols if c in df.columns], inplace=True, errors="ignore")

    target = "medv"
    X = df.drop(columns=[target]) if target in df.columns else df

    df["predicted_price"] = model.predict(X)

    if output_path:
        pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Predictions saved -> {output_path}")
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Boston Housing Price Prediction")
    sub = parser.add_subparsers(dest="command")

    single = sub.add_parser("single", help="Predict for one record")
    single.add_argument("--crim", type=float, required=True)
    single.add_argument("--zn", type=float, required=True)
    single.add_argument("--indus", type=float, required=True)
    single.add_argument("--chas", type=int, required=True)
    single.add_argument("--nox", type=float, required=True)
    single.add_argument("--rm", type=float, required=True)
    single.add_argument("--age", type=float, required=True)
    single.add_argument("--dis", type=float, required=True)
    single.add_argument("--rad", type=int, required=True)
    single.add_argument("--tax", type=float, required=True)
    single.add_argument("--ptratio", type=float, required=True)
    single.add_argument("--b", type=float, required=True)
    single.add_argument("--lstat", type=float, required=True)

    batch = sub.add_parser("batch", help="Score a CSV file")
    batch.add_argument("--input", required=True)
    batch.add_argument("--output", required=True)

    args = parser.parse_args()
    model = load_model()

    if args.command == "single":
        record = {
            "crim": args.crim, "zn": args.zn, "indus": args.indus,
            "chas": args.chas, "nox": args.nox, "rm": args.rm,
            "age": args.age, "dis": args.dis, "rad": args.rad,
            "tax": args.tax, "ptratio": args.ptratio, "b": args.b,
            "lstat": args.lstat,
        }
        result = predict_one(record, model=model)
        print(f"\n  Predicted median value : ${result['predicted_price'] * 1000:,.0f}")
        print(f"  (raw MEDV units)       : {result['predicted_price']}")

    elif args.command == "batch":
        predict_dataset(args.input, model=model, output_path=args.output)


if __name__ == "__main__":
    main()
