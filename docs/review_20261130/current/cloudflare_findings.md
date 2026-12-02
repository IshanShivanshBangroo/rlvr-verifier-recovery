# Cloudflare resource check

Checked 30 November 2026 through resource-inventory APIs. All requests were read-only. No inference, training, deployment, configuration change, or external feedback was sent.

## Result

No resource named for RLVR, verifier recovery, or AmendBench was present in the returned inventories. No current RLVR result, progress record, checkpoint, or backup was found in Cloudflare. The recorded study source and continuation instructions instead place the active training in Colab and committed backups in Google Drive.

| Resource | Current inventory | Relevance to this study |
|---|---|---|
| Workers | Three scripts | No RLVR resource |
| Pages | Ten projects | No RLVR resource |
| D1 | Five databases | No RLVR database |
| Workers KV | Zero namespaces | No KV backup |
| Workflows | Zero workflows | No research workflow |
| Workers AI finetunes | Zero finetunes | No uploaded study adapter |
| R2 | API reports R2 must be enabled in the dashboard | No accessible R2 store; service was not enabled during this review |

Only resource types, counts and study-specific findings are retained here. Unrelated resource names are omitted; no unrelated application content was inspected.

## Interpretation

Cloudflare cannot supply the missing evidence from this ongoing experiment. A hosted inference response would not substitute for the prescribed policy updates, full-state checkpoint restoration, or fixed-seed endpoint evaluations. Continue the existing Colab run or its compatible verified checkpoint, then audit the original response and training records. A public presentation site could be added after results are complete, but would not strengthen the experiment itself.

## Verification limits

The Pages list returned 10 projects and reported one total page. Workers returned three scripts; D1 reported five total databases. KV and Workflows reported zero totals. This check does not establish the condition of the independent Colab runtime or the contents of Google Drive.
