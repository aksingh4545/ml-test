# Scaler: What It Does and Why It Matters

This project uses a saved `StandardScaler` (`models/scaler.pkl`) to normalize incoming patient data before prediction.

## What the scaler does
`StandardScaler` standardizes each feature by removing the training mean and dividing by the training standard deviation:

```
scaled = (value - mean) / std
```

This makes features comparable in scale and ensures the model sees inputs in the same format it was trained on.

## Example
Suppose the training data for `Age` had:

- mean = 50
- std = 10

For a new patient with `Age = 60`:

```
scaled_age = (60 - 50) / 10 = 1.0
```

The same logic is applied to every numeric feature before the model predicts.

## Where it is used
The API scales request data before calling the model prediction. This prevents mismatched input distributions and improves model reliability.
