# Run, publish and share

## Windows setup

Install 64-bit Python 3.12 and [Git](https://git-scm.com/downloads). Extract the ZIP. Open the folder containing app.py in File Explorer. Type powershell into the address bar and press Enter.

For a quick preview, double-click docs/index.html. The following commands install the full app, API, training and test dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r development.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Stop the server with Ctrl+C. To run again, repeat the last command. If the port is occupied append `--server.port 8502`. Use Python 3.12 if pip reports missing binary packages. Training instructions are in [README](README.md).

## Push the project to your GitHub account

1. On [GitHub](https://github.com/new), create an empty repository named **vehicle-risk-lab**. Leave the README, license and .gitignore options unselected. Choose visibility after checking the dataset terms for your intended use.
2. In the extracted project root, run the commands below. Replace YOUR_USERNAME with your actual account. If Git asks for a name and email, configure them using your own GitHub identity or no-reply address.
3. Inspect the staged list before committing. Include models, reports, docs, .github and .streamlit/config.toml. Exclude raw borrower CSVs, credentials and the virtual environment. The private RESUME.md notes are ignored by Git.
4. Complete the Git sign-in prompt and check the Actions tab after your push. The workflow runs tests and rebuilds reports from saved models. The workflow does not download competition records.

```powershell
git init -b main
git add .
git status --short
git commit -m "Build first EMI risk dashboard with model calibration and group audits"
git remote add origin https://github.com/YOUR_USERNAME/vehicle-risk-lab.git
git push -u origin main
```

These commands target a new empty repository. For an existing repository, clone it first and copy the extracted files onto a new branch. Avoid force pushing. If a secret was staged, remove it from the index before committing.

## Share the interactive preview with GitHub Pages

Open the repository's Settings → Pages. Select Deploy from a branch, choose main and /docs, then Save. After deployment, open the URL provided by GitHub. For a typical project site the link is https://YOUR_USERNAME.github.io/vehicle-risk-lab/. Confirm the period filter works. Add the verified URL to your repository's About section and résumé. This hosts the HTML preview with the portfolio and threshold simulator. Check the site's visibility before publishing.

[GitHub Pages documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## Host the complete Streamlit app

Sign into [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub. Choose Create app, select the repository and main branch, set the entry point to app.py and select Python 3.12 under advanced settings. Deploy and confirm the all-month portfolio shows 233,154 loans. Select Recent arrears with LightGBM and check approximately 39.14% risk. Open the live URL in a signed-out browser before including it on your résumé. No training data, secrets or separate API service are needed.

[Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Optional local API

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs). Try GET /health and POST /assess. Copy the inputs object from reports/scenarios.json as the request body. Model and threshold are query parameters. For a working PowerShell example, keep the API running and open a second terminal in this folder.

```powershell
$cases = Get-Content -Raw reports/scenarios.json | ConvertFrom-Json
$body = $cases.Established.inputs | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/assess?model=LightGBM&threshold=25' -ContentType 'application/json' -Body $body
```

The API has no authentication. Keep it local. Use fictional inputs only.

## Optional Docker run

```bash
docker build -t vehicle-risk-lab .
docker run --rm -p 127.0.0.1:8501:8501 vehicle-risk-lab
```

The container runs the Streamlit service. It excludes the training data. The Python workflow is sufficient for local demos.
