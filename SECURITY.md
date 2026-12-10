# Security

## Reporting a vulnerability

Do not open a public issue. Report it privately through GitHub's
**Security → Report a vulnerability** on this repository, with steps to reproduce.

## Threat model

`docs/threat-model.md`: assets, trust boundaries, threats with their mitigations and the
risk that remains, and the changes that call for a new review.

## Branch protection

`main` is protected by the repository ruleset in `.github/rulesets/main.json`:
- no deletion or force-push
- pull requests only, with one approval; stale approvals are dismissed, and the last push
  must be approved by someone else
- review conversations resolved
- required checks: tests, pip-audit, bandit, gitleaks and CodeQL, on an up-to-date branch

Repository admins can bypass it for pull requests only, so a sole maintainer is never locked
out, and GitHub records every bypass. A test (`tests/test_supply_chain.py`) keeps the required
check names equal to the workflow job names, so renaming a job cannot block every merge.

Apply it once, as a repository admin (the CI token cannot change repository administration):

```bash
gh api -X POST repos/SEVT-Logistics-Private-Limited/tiny-llm-jetson/rulesets --input .github/rulesets/main.json
```

To change it later, edit the file, then run
`gh api -X PUT repos/SEVT-Logistics-Private-Limited/tiny-llm-jetson/rulesets/<id> --input .github/rulesets/main.json`
(find the id with `gh api repos/SEVT-Logistics-Private-Limited/tiny-llm-jetson/rulesets`).
Also enable **Settings → Code security → Private vulnerability reporting**, which the
reporting section above relies on.

## Supply-chain controls

| Control | Where | What it stops |
|---|---|---|
| Hash-locked Python dependencies | `voice-assistant/requirements.txt` (from `requirements.in`) | A tampered or swapped package (including transitive ones and a same-named package on the other index) failing silently into the image |
| Base image pinned by digest | `voice-assistant/Dockerfile` | A re-pointed `python:3.11-slim` tag changing the image under us |
| Actions pinned to commit SHAs | `.github/workflows/*` | A moved or hijacked action tag running in CI with deploy credentials |
| `persist-credentials: false` | every checkout | Later steps reading the job's GitHub token from `.git/config` |
| Immutable image tags | `deploy.yml` | Only `telugu-voice-ai:<commit sha>` is pushed; no overwritable `:latest` |
| Azure OIDC login | `deploy.yml` | No long-lived Azure secret stored in GitHub (see below) |
| Dependency audit (pip-audit) | `security.yml` | Shipping a dependency with a known vulnerability |
| Static analysis (bandit) | `security.yml` | Medium/high-severity insecure patterns in the deployed service |
| Secret scan (gitleaks) | `security.yml`, `.gitleaks.toml` | Committing API keys, tokens or passwords (the only exceptions are fake test values, listed one by one in `.gitleaks.toml`) |
| Image scan (Trivy) | `image-scan.yml` | Fixable HIGH/CRITICAL CVEs in the image's OS or Python packages |
| Dependabot | `.github/dependabot.yml` | Pins going stale: weekly update PRs for actions, Python packages and the base image |

`security.yml` and `image-scan.yml` also run weekly, so an advisory published after a merge
is still reported.

### Changing a Python dependency

1. Edit `voice-assistant/requirements.in` (never `requirements.txt` by hand).
2. Regenerate the lock (the exact command is at the top of `requirements.in`; needs `uv`).
3. Open a PR. Tests, the dependency audit and the image scan run against the new lock.

If Dependabot edits `requirements.txt` without regenerating the hashes, the hash-checked
install fails in CI. Regenerate the lock on that branch as above.

### Accepted vulnerability exceptions

`.github/pip-audit-ignore.txt` lists advisories that do not apply to this service, each with
a reason and a review date. Only add one when the vulnerable code path is provably unused,
and remove it as soon as a fixed version exists.

## Container runtime

| Control | Where | What it stops |
|---|---|---|
| Image runs as uid 10001 (`USER 10001:10001`) | `voice-assistant/Dockerfile` | A bug in the service, or in any of its dependencies, acting as root inside the container |
| No root start-up step; `start.py` refuses to run as root | `voice-assistant/start.py` | A runtime override (`--user 0`) silently restoring root |
| Share mounted for uid 10001, read-only modes | `deploy.yml`, `.github/scripts/aca_share_mount.py` | The service rewriting the shared knowledge base, or needing root to read it |
| Single writable path `/var/lib/yodha` (plus `/tmp`) | `Dockerfile` | Writes anywhere else in the image (code, model cache, HTML) |
| Hardened smoke test: `--read-only`, `--cap-drop ALL`, `no-new-privileges`, `--network none` | `image-scan.yml`, `.github/scripts/image_smoke_test.sh` | A change that needs root, a writable image, a capability or network at start-up; the image must serve and load a knowledge base under all four |
| Embedding model baked in, `HF_HUB_OFFLINE=1` | `Dockerfile` | The running service fetching code or weights from the Hugging Face Hub |

Azure Container Apps does not offer a read-only root filesystem or capability settings, so
production cannot enforce them; the smoke test holds the image to them so that any runtime
that can (Kubernetes, `docker run`) may turn them on without breaking the service.

The first deploy after this change sets the share's mount options (one extra revision, logged
as "Setting Azure Files mount options"); later deploys find them set and skip the step.

## Models and data

| Rule | Enforced by |
|---|---|
| `torch.load(..., weights_only=True)` everywhere: a full unpickle runs code from the file | `tests/test_ml_safety.py` (static scan of every `.py` file) |
| No `trust_remote_code=True`, no `pickle`/`joblib` loads, no `allow_pickle` | `tests/test_ml_safety.py` |
| Every Hugging Face Hub model and dataset load is pinned to a full commit hash (`revision=`) | `tests/test_ml_safety.py`, bandit B615 |
| The image and `api.py` load the same embedding-model commit | `tests/test_ml_safety.py` |

The compression scripts refuse a Hub repo they have no pin for: pass its commit hash with
`--base-revision`, `--teacher-revision`, `--text-revision` or `--dataset-revision`. Local
folders need none. To move a pin, read the repo's commit history on the Hub first, then
update the hash in the script (and for the embedding model, `EMBED_MODEL_REVISION` in the
Dockerfile, which the test keeps in step with `api.py`).

New checkpoints should be saved as safetensors where the format allows it. The existing
`.pt` checkpoints hold only tensors, dicts, numbers and strings, so `weights_only=True` loads
them (the compression test suites check resume and export/reload under it).

## Deploy credentials: Azure OIDC

`deploy.yml` logs in to Azure with OpenID Connect. No Azure password is stored in GitHub.
GitHub issues a token per run, Azure exchanges it for one that expires within the hour, and
Azure accepts it only for this repository's `main` branch.

- Azure side: app registration `github-deploy` has a federated credential named
  `github-tiny-llm-jetson-main`, with subject
  `repo:SEVT-Logistics-Private-Limited/tiny-llm-jetson:ref:refs/heads/main`. It has no client secret.
- GitHub side: secrets `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` (IDs, not
  credentials). The deploy job has `permissions: id-token: write`.

If the login fails with `AADSTS70021` (no matching federated identity), the subject no longer
matches. This happens if the repository or branch is renamed, the repository is transferred,
or the deploy job starts using a GitHub environment (the subject then becomes
`repo:<owner>/<repo>:environment:<name>`). Fix it by recreating the credential with the right subject:

```bash
az ad app federated-credential create --id <clientId> --parameters '{
  "name": "github-tiny-llm-jetson-main",
  "issuer": "https://token.actions.githubusercontent.com",
  "subject": "repo:SEVT-Logistics-Private-Limited/tiny-llm-jetson:ref:refs/heads/main",
  "audiences": ["api://AzureADTokenExchange"]
}'
```

Never add a client secret back to get unblocked; it would be a long-lived credential again.

Least privilege: the principal holds exactly these roles, each on a single resource and
none on the resource group or subscription:

| Role | Scope | Why |
|---|---|---|
| `Contributor` | the container app | update the app, its secrets and revisions |
| `Container Apps Environment Joiner` (custom) | the Container Apps environment | `Microsoft.App/managedEnvironments/join/action`, `managedEnvironments/read`, `managedEnvironments/storages/read`; an app update must re-link to its environment |
| `AcrPush` | the container registry | push the built image |
| `Container Registry Tasks Contributor` | the container registry | run `az acr build` |

The custom role is only assigned on the environment; it grants nothing elsewhere. If a deploy
fails with `AuthorizationFailed` or `LinkedAuthorizationFailed`, add the single action the
error names to the narrowest role above; do not grant resource-group `Contributor`. Check with
`az role assignment list --assignee <clientId> --all -o table` and remove anything broader.
