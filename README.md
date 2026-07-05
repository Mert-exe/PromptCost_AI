# PromptCost AI

PromptCost AI is a Streamlit tool to analyze prompts, token counts and cost estimates across text, image, PDF and API scenarios. It is intended for local use, prototyping and small-team demos.

**Quick Links**
- UI entrypoint: [app.py](app.py)
- Auth helpers: [auth.py](auth.py)
- Pricing/token helpers: [pricing.py](pricing.py)

**Highlights**
- Prompt optimization and compression
- Model-based token counting and cost estimation
- Image cost heuristics, RAG simulation and PDF summarization
- User accounts + history stored in SQLite (local)
- Tests included (`pytest`) and modular helpers for auth/pricing

**Minimum requirements**
- Python 3.10+ (3.11/3.12/3.13 tested locally)
- A virtual environment (recommended)

**Quickstart**
1. Clone repository.
2. Create a venv:
```bash
python -m venv .venv
```
3. Activate (Windows PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```
4. Install dependencies:
```bash
pip install -r requirements.txt
```
5. (Optional) Pre-download the summarization model to avoid first-run downloads:
```bash
python - <<'PY'
from transformers import pipeline
pipeline('summarization', model='sshleifer/distilbart-cnn-12-6')
PY
```
6. Run the app:
```bash
streamlit run app.py
```

**Running tests**
```bash
pytest -q
```

**Repository hygiene & pre-push checklist**
- **.gitignore**: Ensure the repo ignores local artifacts. Recommended entries:
  - `app.db`
  - `history.json`
  - `.venv/`
  - `__pycache__/`
  - `.env`
- **Remove local artifacts from index** (if already added):
```powershell
git rm --cached --ignore-unmatch app.db history.json
git commit -m "Remove local DB and history from index"
git push
```
- **Secrets**: Never commit API keys. Use environment variables and a `.env` file (excluded via `.gitignore`). If secrets were committed, purge them from history with `git filter-repo` or BFG — ask me and I will run the commands for you.

**Security & production notes (prioritized)**
- **Do not publish** until you confirm:
  - No secrets or local DB files exist in the Git history.
  - `.gitignore` contains local artifacts.
- **Authentication**: Passwords are hashed via `werkzeug.security` (good), but production must use a hardened session and secure storage (e.g., JWT or server-side sessions over HTTPS).
- **Rate limiting**: Current limiter is in-memory (process-local). In production use Redis or another shared store to prevent bypass across workers.
- **Database**: SQLite is fine for local/demo. For concurrent production use PostgreSQL or managed DB.
- **Transport**: Always serve over HTTPS and protect API keys via server-side secrets.
- **Model hosting**: HF models download on first use. For reliable deploys pre-cache models or use an internal model server.

**CI / Quality**
- Add a GitHub Actions workflow to run `pytest` on push/PR and enable Dependabot for dependency updates.
- Add `black` / `ruff` or `flake8` for linting to maintain code quality.

**Next steps (I can implement for you)**
- Add GitHub Actions CI and Dependabot config
- Pin `requirements.txt` versions and commit
- Add/expand `.gitignore` and purge any sensitive history

If you want, tell me which of the "Next steps" to perform now and I'll apply and push the changes.
