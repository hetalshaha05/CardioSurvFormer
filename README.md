# CardioSurvFormer

An explainable hybrid **CatBoost + TabTransformer** survival model for early heart-failure survival prediction from clinical records,
with a Streamlit website. Built as a college mini project.

> These are statistical estimates, not a diagnosis, and they have not been clinically validated.
> Do not use them to make decisions about real patients.

## What works (and how it was checked)

| Part | Status |
|---|---|
| Data loading and checks (299 patients, 96 deaths, no missing values, follow-up time never used as an input) | Tested (`tests/test_pipeline.py`) |
| CatBoost (Cox) and TabTransformer (Cox) trained, hybrid built, nested cross-validation run | Actually run; results below |
| Survival curves (never rise, stay between 0 and 1), SHAP explanations (add up exactly to the model score) | Tested |
| Website pages, menu buttons, form validation, prediction, History save/delete | Tested by clicking through the real app (`tests/test_app.py`, 15 tests, and `tests/test_new_features.py`, 15 tests) and looked at in a real browser |
| SQLite history | Tested (save, read back, session separation, delete) |
| Deployment on Streamlit Community Cloud | **Not tested** (no access from where this was built). Steps are below. |
| Your original Emergent code | **Not available**, so this is a rebuild of the design from your screenshots, not a recovery of the old files. The old navigation bug's cause could not be inspected. |

## New in this version (changes asked by the project guide)

- **Download report (PDF)** button on the Prediction Results page. The report has the patient details, risk group, a pie chart,
  the main factors (SHAP), the values used, symptoms, any doctors found, and next steps. It has **no survival-days figures and no line graph**.
- **Pie chart** replaces the survival line graph on the Results page: chance of survival compared with chance of death over the follow-up
  period of the study the model was trained on (roughly the first eight months).
- **More details (optional)** in the Heart details step: weight, height (BMI is worked out), blood pressure, resting heart rate, symptoms and city.
  **These are not used by the prediction model.** It was trained on a dataset that only has the 11 clinical fields, so extra answers cannot make
  its estimate more accurate. They appear in the report, and chest pain, severe difficulty breathing or fainting show an urgent-care warning
  whatever the prediction says. The city is used to suggest doctors.
- **Doctor suggestions** on the Results page, using the free Geoapify API, which needs no credit card (see the next section). Only the city text is sent to Geoapify.
- The words "research prototype" were removed from the pages. A shorter, accurate disclaimer stays in the footer and in the report.

## Set up the doctor search (Geoapify key: free plan, no credit card)

Without a key the page still works: it shows a link that opens a Google Maps search for cardiologists. To list clinics inside the app and the PDF:

1. Register at https://myprojects.geoapify.com (the free plan needs no credit card) and create a project. An API key is created for it under **API Keys**.
2. On your computer: copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key between the quotes (`GEOAPIFY_API_KEY = "..."`).
3. On Streamlit Community Cloud: open your app, then **Manage app > Settings > Secrets**, paste the same line and save. The app restarts.

How it works: one search makes up to 3 Geoapify requests (find the city, list cardiology clinics, and if there are none, list the nearest hospitals).
Geoapify's pricing page listed a free allowance of 3,000 credits a day (a simple request costs 1 credit) when this was written; check the current terms yourself.
The free plan requires credit to Geoapify and OpenStreetMap, which the app shows under the doctor list.

**Be honest about the data:** it comes from OpenStreetMap. Doctors are listed less completely than on Google Maps, so many places will show few or no cardiology clinics.
Then the app shows the nearest hospitals instead and always offers a Google Maps link. Results are search results, not recommendations.

**Never put the key in the code or commit `secrets.toml`** (`.gitignore` already blocks it). If a key ever reaches GitHub, delete it in Geoapify and make a new one.
This was tested with fake Geoapify replies only, because no real key was available when it was built, so run one real search yourself after adding the key.

## Sign-in (email + password, or Google)

Nobody reaches the app without signing in. History records belong to the signed-in account.

- **Email + password** works out of the box. Only the email address and a salted scrypt hash of the password are stored
  (table `users` in `data/cardiosurv.db`). Five wrong attempts lock the account for five minutes. Passwords need 8+ characters
  with a letter and a number.
- **Google** needs a one-time setup. In Google Cloud Console open *APIs & Services > Credentials > Create credentials >
  OAuth client ID > Web application*. Add the authorised redirect URI `https://YOUR-APP-NAME.streamlit.app/oauth2callback`
  (and `http://localhost:8501/oauth2callback` for local runs). Copy the client ID and secret, then put them in Streamlit
  **Manage app > Settings > Secrets** using the `[auth]` and `[auth.google]` block from `.streamlit/secrets.toml.example`.
  Until this is done, the Google button only shows a message that it is not set up.
- **Limits, stated honestly:** there is no email verification and no password reset (both need an email service). On Streamlit
  Community Cloud the SQLite file is erased whenever the app restarts, so email accounts and their History are erased too.
  Google accounts survive restarts because Google holds the identity, but their History does not. For permanent accounts move
  `src/database.py` and `src/auth.py` to an external database (for example Supabase or Postgres).
- Email accounts and Google accounts use separate History namespaces, so registering someone else's email address never
  exposes their Google-linked records.

## API keys and secrets

| Secret | Used for | Where it goes |
|---|---|---|
| `GEOAPIFY_API_KEY` | Cardiologist search on the Results page | Streamlit Secrets (or `.streamlit/secrets.toml` locally) |
| `[auth]` + `[auth.google]` | Google sign-in | Streamlit Secrets (or `.streamlit/secrets.toml` locally) |

No key is in the code or in this zip. `src/doctors.py` and `src/auth.py` only read them from Secrets. If a key ever reaches GitHub,
delete it at the provider (Geoapify / Google Cloud) and make a new one, because old commits keep the text.

## Ages and the training data

The UCI data covers ages **40 to 95** (299 patients, 41 of them under 48). The form accepts every adult age (18 to 110), but a
model cannot be trusted outside the ages it learned from. So for an age outside the trained range the app (1) shows a clear notice
on the Results page, the Explainable AI page and the PDF, and (2) gives the models the nearest trained age instead of letting them
guess. Everything that does not depend on the model (health status, areas needing attention, symptom advice) still applies.

To make the estimate genuinely reliable for all ages you need training data that contains those ages, then:
1. Put the new CSV in `data/` (same 13 columns as the UCI file: `age, anaemia, creatinine_phosphokinase, diabetes,
   ejection_fraction, high_blood_pressure, platelets, serum_creatinine, serum_sodium, sex, smoking, time, DEATH_EVENT`).
2. Run `python -m src.train`, then commit the new files in `models/`.
3. The age range, risk cut-points, notices and metrics update automatically, and the notice disappears for the new range.
Check the new cross-validated results before trusting them.

## Update the deployed app

After changing files, run `git add .`, then `git commit -m "what you changed"`, then `git push`. Streamlit Cloud redeploys by itself in a minute or two.

## Folder guide

```
app.py                  Website entry point (menu + page switching)
src/config.py           Feature names, units, time horizons: change settings here
src/data.py             Loads and checks the dataset
src/models.py           CatBoost (Cox) and the TabTransformer
src/survival.py         Baseline hazard, survival curves, hybrid weights, C-index, Brier, calibration
src/train.py            Trains everything and writes the files in models/
src/predict.py          Loads models, checks form values, makes a prediction
src/explain.py          SHAP explanation for one patient
src/database.py         SQLite history
src/extras.py           Optional extra details (weight, blood pressure, symptoms, city)
src/doctors.py          Doctor search with the Geoapify API
src/report.py           The downloadable PDF report
src/views.py            All website pages
assets/                 style.css and heart.jpg
data/                   The UCI dataset (CSV)
models/                 Trained models + metrics.json (made by src/train.py)
tests/                  Automatic tests
```

## Run it on your computer (VS Code)

1. Install **Python 3.12** (the version this was tested with) and **VS Code**.
2. In VS Code choose **File > Open Folder** and open the `CardioSurvFormer` folder. Open a terminal with **Terminal > New Terminal**.
3. Create a virtual environment and install the libraries (Windows PowerShell shown):
   ```
   py -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   On Mac/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`. The install is large (PyTorch), so it takes a few minutes.
4. Start the website:
   ```
   streamlit run app.py
   ```
   It opens at http://localhost:8501.

## Train the models again (optional)

The trained files are already in `models/`. To retrain and re-evaluate (a few minutes on a normal laptop):
```
python -m src.train
```
This rewrites `models/` including `metrics.json`, which the About page reads. Results can change a little between machines and library versions.

## Run the tests

```
pip install -r requirements-dev.txt
python -m pytest -q
```

## How a prediction works

1. You fill the two-step form. Empty fields are never filled in for you; missing or impossible values are rejected with a message.
2. CatBoost (Cox objective) and the TabTransformer (Cox loss) each turn the 11 values into a **log-hazard score** (higher = higher risk).
3. The two scores are standardised and combined with weights learned by a Cox regression on out-of-fold scores (CatBoost 0.606, TabTransformer 0.250). Combining on the log-hazard scale keeps the result a valid survival model. Averaging survival probabilities directly was not used.
4. A Breslow baseline hazard turns each score into a survival curve S(t).
5. Risk group (Low / Moderate / High) = which third of the training cohort the score falls in. These are **not** clinical cut-offs. Observed 250-day mortality in the training groups: Low: 12% (n=100) · Moderate: 35% (n=99) · High: 78% (n=100).
6. SHAP shows how much each of the 11 values moved this patient's score, against 25 real training patients.

Glucose, name, mobile and address are **only recorded**. The model does not use them.

## Results we actually measured

Nested 5-fold cross-validation (inner 3-fold), 299 patients, run on 2026-12-01. C-index and IBS are mean ± SD over the 5 outer folds. Higher C-index is better; lower Brier / IBS / ECE is better.

| Model | C-index | Brier 30d | Brier 90d | Brier 180d | Brier 250d | IBS | ECE @180d |
|---|---|---|---|---|---|---|---|
| CatBoost (Cox) | 0.737 ± 0.080 | 0.096 | 0.162 | 0.189 | 0.180 | 0.157 ± 0.014 | 0.011 |
| TabTransformer (Cox) | 0.706 ± 0.078 | 0.101 | 0.176 | 0.212 | 0.165 | 0.169 ± 0.023 | 0.055 |
| Hybrid (Cox stacking) | 0.731 ± 0.080 | 0.095 | 0.160 | 0.188 | 0.177 | 0.156 ± 0.016 | 0.028 |

How to read this honestly: the folds vary a lot (SD about 0.08) with only 299 patients, so the three models are **not clearly different** from each other. These are cross-validated estimates on one small, single-source dataset with no external validation. Brier scores at 250 days rest on very few patients still at risk. The TabTransformer's training length (30 epochs) was chosen using inner validation folds of one training split; CatBoost settings were fixed in advance, not tuned.

## Database (History page)

SQLite file `data/cardiosurv.db`, table `records` (id, session_id, created_at, patient_name, mobile, address, glucose_test, glucose_value, inputs_json, result_json). A record is saved **only if the user ticks "Save this record to History"**.

Limits to know about:
- Records belong to the signed-in account (see *Sign-in* above). The `session_id` column now holds `pw:<email>` or `google:<email>`. This is a student project, not certified medical-record storage, and must not be described as such.
- On Streamlit Community Cloud the file is erased whenever the app restarts or redeploys.
- Name, mobile and address are personal data. Collect them only if you need them, and do not put real patient data in a public demo. No privacy-law compliance (e.g. HIPAA, GDPR, India's DPDP Act) has been assessed.

## Menu / navigation

Every menu button sets one value, `st.session_state.page`, using an `on_click` callback, and the page shown is looked up from that value. The form values are kept alive between pages. The tests click every menu button, in different orders, and check the right page opens, plus Start prediction, Read the methodology, New prediction, Edit inputs and Why this result.

## Put it on GitHub

1. Create an empty repository on github.com (for example `CardioSurvFormer`), without a README.
2. In the project folder terminal:
   ```
   git init
   git add .
   git commit -m "CardioSurvFormer first version"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/CardioSurvFormer.git
   git push -u origin main
   ```
   `.gitignore` already keeps the history database out of GitHub. The `models/` folder is small (under 300 KB) and **should** be committed so the website can run.

## Deploy on Streamlit Community Cloud (not tested yet)

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, pick your repository, branch `main`, main file `app.py`.
3. Under **Advanced settings** choose **Python 3.12**.
4. Click **Deploy**. The first build installs PyTorch and SHAP, so it can take several minutes.
5. If the build fails with a memory or size error, tell us the message; the most likely fix is a smaller PyTorch install.

Do not put secrets in the code. This app needs none.

## Things you still need to fill in

- **Abstract** on the About page: a short accurate one is written in `src/views.py` (search for "CardioSurvFormer estimates"). Replace it with your own if you prefer.
- **Team names**: fill the `TEAM` list at the top of `src/views.py`.
- **Heart photo** (`assets/heart.jpg`) was cropped from your screenshot and is slightly soft: replace it with the original file.
- **Logo**: the logo is a text heart; add your own image if you have one.
- Choose a **licence** for your own code before making the repository public.

## Pretrained models

None are used. We looked at SurvFM (github.com/kaylode/survival-fm): it is a framework (MIT licence) for adapting pretrained tabular foundation models such as TabPFN to survival tasks. It ships no pretrained heart-failure survival model, it needs backbone weights downloaded separately, and its examples assume a GPU, so it could not be verified or run here. TabPFN was not tested. A general pretrained model is not a pretrained heart-failure survival model, so both CatBoost and the TabTransformer are trained from scratch on the UCI data.

## Data and citation

Heart Failure Clinical Records, UCI Machine Learning Repository, DOI 10.24432/C5Z89R, licence CC BY 4.0.
Chicco D., Jurman G. (2020), "Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone", *BMC Medical Informatics and Decision Making* 20:16.
The CSV in `data/` was obtained from a public GitHub copy and checked against the published dataset facts (299 rows, 13 columns, 96 deaths, matching means and ranges). Please also compare it with the original download from UCI.
