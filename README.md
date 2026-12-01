# Power Plant Output Predictor

**ENGR 1330 – Computational Thinking with Data Science | Final Project**

Predicting the net electrical power output of a combined-cycle power plant from four ambient readings, using a linear regression model in Python.

---

## Overview

A combined-cycle power plant uses a gas turbine and a steam turbine together. The waste heat from the gas turbine makes steam for the second turbine, so the plant gets more electricity from the same fuel. How much power it produces depends on the weather around it.

This project:

1. Explores the UCI Combined Cycle Power Plant dataset.
2. Trains a linear regression model that predicts power output (PE) from temperature, exhaust vacuum, pressure, and humidity.
3. Tests the model on data it has never seen (R² and RMSE).
4. Provides a `predict_power()` function that returns a predicted output with an uncertainty range of ± 2 × RMSE.

## Team

**Group:** Power Plant Output

| Member | Role |
|---|---|
| Zeiad Ebeid | Research |
| Zenas Okonkwo | Research |
| Samuel Machtolff | Documentation |
| James Downs | Exploratory data analysis |
| Francisco Pruneda | Model building (regression model and testing) |
| Aseruchi Weli | Model building (prediction function and results) |

## Dataset

[Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant), UCI Machine Learning Repository: 9,568 hourly averaged readings collected from 2006 to 2011 while the plant ran at full load. All columns are numeric and there are no missing values.

| Column | Description | Units | Range in data |
|---|---|---|---|
| `AT` | Ambient temperature | °C | 1.81 to 37.11 |
| `V` | Exhaust vacuum | cm Hg | 25.36 to 81.56 |
| `AP` | Ambient pressure | mbar | 992.89 to 1033.30 |
| `RH` | Relative humidity | % | 25.56 to 100.16 |
| `PE` | Net electrical power output (target) | MW | 420.26 to 495.76 |

## Repository Contents

| File | Description | Author |
|---|---|---|
| `ccpp.csv` | The dataset | UCI |
| `Exploratory Data Analysis.pdf` | Background on combined-cycle plants, data description, and summary statistics | James Downs |
| `francisco_model.ipynb` | Loads the data, splits it 80/20, fits the linear regression, tests it, and saves the model | Francisco Pruneda |
| `model.joblib` | The trained model and its test RMSE, saved by `francisco_model.ipynb` | Francisco Pruneda |
| `weli_predictions.ipynb` | `predict_power()` and the predictions for the 5 required cases | Aseruchi Weli |

## Results

### Model

Linear regression trained on 7,654 rows (80%) and tested on 1,914 rows (20%):

```
PE = 454.57 - 1.99·AT - 0.23·V + 0.06·AP - 0.16·RH
```

| Metric | Train | Test |
|---|---|---|
| R² | 0.928 | 0.930 |
| RMSE | 4.57 MW | 4.50 MW |

- The four inputs explain about **93%** of the variation in power output.
- A typical prediction is off by about **4.5 MW**, roughly 1% of the plant's average output (454 MW).
- Train and test scores are nearly identical, so the model is not overfitting.
- **96.4%** of test predictions fall within ± 2 × RMSE (± 9.0 MW) of the real value.
- Temperature has by far the largest effect: across the range in the data it changes the prediction by about 70 MW.

### Predictions for the 5 Required Cases

| Case | AT (°C) | V (cm Hg) | AP (mbar) | RH (%) | Predicted PE (MW) | Range (MW) |
|---|---|---|---|---|---|---|
| 1 | 23.25 | 71.29 | 1008.05 | 71.36 | **443.27** | 434.26 to 452.27 |
| 2 | 13.87 | 42.99 | 1007.45 | 81.52 | **466.82** | 457.82 to 475.83 |
| 3 | 16.91 | 43.96 | 1013.32 | 79.87 | **461.18** | 452.18 to 470.19 |
| 4 | 10.09 | 37.14 | 1012.99 | 72.59 | **477.44** | 468.44 to 486.45 |
| 5 | 12.72 | 40.60 | 1013.45 | 86.16 | **469.30** | 460.29 to 478.30 |

The coldest case (4) gives the highest output and the hottest case (1) gives the lowest, which matches temperature being the strongest factor.

## How to Run

**Requirements:** Python 3 with pandas, scikit-learn, matplotlib, joblib, and Jupyter.

```bash
pip install pandas scikit-learn matplotlib joblib jupyter
```

1. Clone the repository and open it in Jupyter:

   ```bash
   git clone https://github.com/fp-zzz/ENGR1330-Project.git
   cd ENGR1330-Project
   jupyter lab
   ```

2. Run `francisco_model.ipynb` to train and test the model. This also creates `model.joblib`.
3. Run `weli_predictions.ipynb` to load the model and predict the 5 cases.

`model.joblib` is already included, so step 3 works without step 2. It was saved with scikit-learn 1.9.0; loading it with a very different version may show a warning. If that happens, re-run step 2.

### Quick Use

```python
import joblib
import pandas as pd

saved = joblib.load("model.joblib")
model, rmse = saved["model"], saved["rmse"]

x = pd.DataFrame([[23.25, 71.29, 1008.05, 71.36]], columns=["AT", "V", "AP", "RH"])
pe = model.predict(x)[0]
print(f"{pe:.1f} MW (range {pe - 2*rmse:.1f} to {pe + 2*rmse:.1f})")
```

```
443.3 MW (range 434.3 to 452.3)
```

The input must be a DataFrame with the columns `AT`, `V`, `AP`, `RH` in that order.

## References

- Tüfekci, P. (2014). Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods. *International Journal of Electrical Power & Energy Systems*, 60, 126–140.
- UCI Machine Learning Repository: [Combined Cycle Power Plant dataset](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant)
- [Combined cycle power plant](https://en.wikipedia.org/wiki/Combined_cycle_power_plant), Wikipedia
