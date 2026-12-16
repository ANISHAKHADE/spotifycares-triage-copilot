# DEPLOY.md (v2): Hugging Face GRADIO Space, free CPU

Why this changed: Docker Spaces showed as "Paid" on a free account, and the old Space was stuck on ZeroGPU hardware (PRO only). The Gradio SDK on CPU basic is free. Same model, same index, new page layer.

1. Copy `make_deploy_bundle.py` and `preflight.py` into your `scripts\` folder (replace the old ones).
2. Rebuild the bundle: `.venv\Scripts\python scripts\make_deploy_bundle.py`
3. Optional check of the new page (2 min): `.venv\Scripts\python -m pip install gradio==5.49.1`, then `.venv\Scripts\python scripts\preflight.py`. Expect READY_FOR_DEPLOYMENT with only the two README WARNs. Skip the pip install if you prefer not to touch your venv: preflight then prints INFO for the UI check and everything else still runs.
4. **Delete the old Space:** open it -> Settings -> scroll to the bottom -> Delete this Space.
5. **Create a new Space** (huggingface.co/new-space): name `spotifycares-triage` -> SDK **Gradio** (not Static, not Docker) -> template Blank if asked -> Hardware **CPU basic - FREE** (NOT ZeroGPU) -> **Public** -> Create.
6. **Upload:** run `explorer deploy`, Ctrl+A, drag everything INSIDE it into Files -> Add file -> Upload files. You should see: `README.md`, `app.py`, `config.py`, `requirements.txt`, `src/...`, `data/...` (no Dockerfile, no `requirements-deploy.txt`, no `__pycache__`). Commit to main.
7. **Wait 5-10 min** on the App tab (Building -> Running). Watch the Logs tab if it stalls.
8. **Test the live URL** with: "my account got hacked and I cant log in" (red ESCALATE) | "spotify keeps skipping songs on my iphone" (green AUTO-HANDLE, draft says "Hey there", not a name) | gibberish | an empty box (should just prompt you).

| Problem | Fix |
|---|---|
| "No application file" | `app.py` must be at the top level of the Space, not inside a folder |
| Build fails on pip | Logs -> Build tab -> paste the last 25 lines |
| Header/sdk_version error | In the Space README remove the `sdk_version:` line and commit; it then uses the default |
| Python version error | Change `python_version: "3.11"` to `"3.11.9"` |
| "Configuration error: ZeroGPU..." | Settings -> Space hardware must say CPU basic. If it will not change, delete and recreate (step 4-5) |
| First message slow after idle | The free Space slept; wait about a minute |

Never upload: `.env`, `data/raw`, the full index, PDFs.
