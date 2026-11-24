# Credit Score Prediction and Analytics System

A Streamlit web application that uses a **pre-trained Random Forest
classifier** to predict a credit-score category from submitted financial
information. It also provides dashboards, model insights, prediction
history, and a customer-level view of saved predictions.

> **Important:** This is an educational project, not an official
> credit-bureau scoring service. Do not use its predictions as the sole
> basis for lending or other consequential decisions.

## Features

-   Predict a credit-score category from a financial profile.
-   View prediction probabilities and download prediction reports.
-   Explore the cleaned dataset using summary metrics, filters, charts,
    and missing-value checks.
-   Review model feature importance and evaluation metrics when
    compatible data and artifacts are available.
-   Save prediction history to MongoDB Atlas when configured.
-   Use a local CSV history file as a backup/fallback.
-   Group predictions in **Customer Credit Profile** when the same
    Customer ID / Reference ID is saved with each prediction.

## Technology stack

-   Python
-   Streamlit
-   Pandas
-   scikit-learn
-   Joblib
-   MongoDB Atlas / PyMongo
-   python-dotenv
-   Plotly (optional charts)

## Project structure

The application expects the following files and folders to be in the
same project directory as `app.py`:

``` text
credit_score_app/
├── app.py
├── .env                         # Create this yourself; do not commit it
├── artifacts/
│   ├── credit_score_random_forest.pkl
│   ├── credit_score_preprocessor.pkl
│   └── credit_score_label_encoder.pkl
├── data/
│   ├── cleaned/
│   │   └── credit_score_cleaned.csv
│   └── prediction_history.csv   # Created/used for local history fallback
└── README.md
```

Do not rename, retrain, overwrite, or replace the three existing model
artifact files unless you intentionally want to change the trained model
pipeline. Keep the cleaned CSV at the path shown above, or update the
path in `app.py` if your folder layout differs.

## Requirements

-   Windows 10/11 (the commands below use PowerShell)
-   A compatible Python installation
-   The project files listed above
-   MongoDB Atlas account and a database user if you want cloud-backed
    prediction history

Use the Python version that was used to create the saved model artifacts
whenever possible. Loading scikit-learn/joblib artifacts created under a
different scikit-learn version can produce warnings or compatibility
errors.

## Installation and setup (Windows PowerShell)

### Step 1 --- Open the project folder

Open PowerShell and run:

``` powershell
cd "$env:USERPROFILE\OneDrive\Desktop\credit_score_app"
```

If your project is stored elsewhere, replace that path with your actual
project directory. Confirm that `app.py` exists:

``` powershell
Get-ChildItem
```

### Step 2 --- Create a virtual environment

Create an isolated Python environment inside the project:

``` powershell
py -m venv .venv
```

Activate it:

``` powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this command for the current
PowerShell session, then activate again:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

When activated, the command prompt usually starts with `(.venv)`.

If the `py` command is not recognized, install Python from the official
Python website and select the option to add Python to PATH, or use the
full path to your Python executable.

### Step 3 --- Upgrade pip

``` powershell
python -m pip install --upgrade pip
```

### Step 4 --- Install the required packages

Run:

``` powershell
python -m pip install streamlit pandas scikit-learn joblib pymongo dnspython python-dotenv plotly
```

If your project already has a tested `requirements.txt`, you can instead
install from it with:

``` powershell
python -m pip install -r requirements.txt
```

Do not install both blindly if you are trying to preserve a specific
tested environment; match the package versions used to create the model
artifacts where possible.

### Step 5 --- Check the project files

Make sure these model files exist:

``` text
artifacts/credit_score_random_forest.pkl
artifacts/credit_score_preprocessor.pkl
artifacts/credit_score_label_encoder.pkl
```

Make sure the cleaned dataset exists:

``` text
data/cleaned/credit_score_cleaned.csv
```

The app can start without optional analytics features only if its code
handles missing files; for the intended full experience, keep the
expected files in place.

### Step 6 --- Configure MongoDB Atlas (recommended)

The app reads the MongoDB connection string from a `.env` file in the
project root.

1.  Sign in to MongoDB Atlas and open your cluster.
2.  Create or select a database user.
3.  In **Network Access**, allow your current IP address. Avoid opening
    access to everyone unless you understand the security implications.
4.  Open **Connect** and copy the application/Python connection string.
5.  In the project root, create a file named `.env` (exactly `.env`, not
    `.env.txt`).
6.  Add your connection string in this format:

``` dotenv
MONGODB_URI=mongodb+srv://<username>:<password>@<cluster-host>/?retryWrites=true&w=majority
```

Replace the placeholders with your own Atlas values. URL-encode special
characters in the database password if required by the connection
string. Never share your actual URI or commit `.env` to a public
repository.

The current application uses the database named `credit_score_db`.
Prediction history is stored in the `prediction_history` collection.
Depending on the current app code, a `customers` collection may also be
used.

**Security:** Add `.env` to `.gitignore` so credentials are not
committed:

``` gitignore
.env
.venv/
__pycache__/
*.pyc
```

If a database password has ever been exposed, rotate it in Atlas before
continuing.

### Step 7 --- Run the application

From the project root, with the virtual environment activated:

``` powershell
python -m streamlit run app.py
```

Streamlit should print a local URL, normally:

``` text
http://localhost:8501
```

Open that URL in your browser. Keep the PowerShell window running while
you use the app. Press `Ctrl+C` in that window to stop it.

## How to use the application

1.  Open **Dashboard** to review high-level metrics and dataset
    summaries.
2.  Open **Predict Credit Score** and enter the requested financial
    information.
3.  If the form has a **Customer ID / Reference ID** field, enter a
    consistent non-identifying reference such as `CUST-001`.
4.  Generate the prediction and save it.
5.  Open **Prediction History** to view all saved prediction records.
6.  Open **Customer Credit Profile** to view records saved with the same
    reference ID.
7.  Open **Model Insights** to explore feature importance and evaluation
    information where supported.
8.  Open **About** for the app's overview and limitations.

### Prediction History vs Customer Credit Profile

-   **Prediction History** is the application-wide list of saved
    predictions.
-   **Customer Credit Profile** filters that history to predictions
    associated with a selected/saved customer reference.
-   Older records created before a reference was saved may remain
    unlinked. They are not automatically assigned to a customer.
-   A reference ID is used for record organization; it is not an input
    feature to the ML model and does not change the prediction.

## Data and model notes

-   The app loads existing model artifacts; it does not retrain them
    during normal use.
-   The cleaned CSV supports dashboard analytics and compatible
    model-insight calculations.
-   The original dataset may contain personal or sensitive fields. Keep
    the project files and database access restricted.
-   Prediction results are estimates from the saved model and depend on
    the submitted data and model training process.
-   Evaluation metrics are only meaningful when the evaluation data,
    target labels, preprocessing, and saved model are compatible.

## Troubleshooting

### `MONGODB_URI was not found`

-   Confirm `.env` is in the same folder as `app.py`.
-   Confirm the variable is written as `MONGODB_URI=...`.
-   Make sure the file is named `.env`, not `.env.txt`.
-   Restart Streamlit after changing `.env`.

### MongoDB connection or authentication fails

-   Verify the Atlas username, password, cluster hostname, and URI.
-   URL-encode special characters in the password if necessary.
-   Confirm your current IP address is allowed in Atlas Network Access.
-   Do not paste database credentials into public issues or chat
    messages.

### `ModuleNotFoundError`

Activate `.venv` and install the missing dependency:

``` powershell
python -m pip install streamlit pandas scikit-learn joblib pymongo dnspython python-dotenv plotly
```

Check which Python is running:

``` powershell
python --version
python -m pip --version
```

### Model artifact not found

Confirm all three `.pkl` files are inside `artifacts/` and their names
match exactly. Run Streamlit from the project root, and do not move
`app.py` away from the project folders.

### Dataset not found

Confirm the CSV exists at `data/cleaned/credit_score_cleaned.csv`. The
filename and folder names must match the paths in `app.py`.

### Scikit-learn/joblib version warning or loading error

The model artifacts may have been serialized with a different Python or
scikit-learn version. Use the original training environment/package
versions where possible. Do not overwrite the model artifacts as a
troubleshooting step.

### Port 8501 is already in use

Run the app on another port:

``` powershell
python -m streamlit run app.py --server.port 8502
```

Then open `http://localhost:8502`.

## Stopping and restarting

-   Stop: press `Ctrl+C` in the terminal running Streamlit.
-   Restart later: open PowerShell, go to the project directory,
    activate `.venv`, and run `python -m streamlit run app.py` again.

## License and responsible use

Add a license before distributing this project publicly. Do not include
private datasets, `.env`, customer records, or database credentials in a
public repository. This project is for learning and exploration, not an
official credit score or a substitute for professional financial
assessment.



python -m streamlit run app.py