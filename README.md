# Cat & Dog Classification · CNN Learning Experiment

A Python image-classification experiment using NumPy, TensorFlow/Keras and Matplotlib to train a small convolutional neural network from CSV data.

## Training flow

[main.py](main.py) loads CSV arrays, reshapes images to `100 × 100 × 3`, scales values by 255, trains for five epochs, evaluates the model and displays a randomly selected test image with a predicted label.

## Prepare a local environment

```bash
git clone https://github.com/omarsaidkamel/Cat-Dog-Detection.git
cd Cat-Dog-Detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib tensorflow
```

There is no version lockfile. The script imports private `tensorflow.python.keras` modules, so compatibility with the installed TensorFlow release must be checked before execution.

## Supply the dataset

The CSV files are **not included**. Edit the four paths in `main.py` to point to your own:

| Data | Expected shape after loading |
| --- | --- |
| Training images | `N × 30000` values, reshaped to `N × 100 × 100 × 3` |
| Training labels | One binary label per image |
| Test images | `M × 30000` values, reshaped to `M × 100 × 100 × 3` |
| Test labels | One binary label per image |

Check that your labels match the script's mapping (`0 → Dog`, `1 → Cat`). The repository does not include a dataset license, trained model or measured accuracy report.

Once paths, data and library compatibility are configured:

```bash
python main.py
```

This starts training and opens a Matplotlib window. The random sample uses an inclusive upper bound (`random.randint(0, len(x_test))`), which can select an invalid index; address that in a development change before relying on repeated runs.
