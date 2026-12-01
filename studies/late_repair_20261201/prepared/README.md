# Exact frozen preparation

`FREEZE.json` and the uncompressed source/configuration files retain their original bytes. The question file and excluded-pair inventory are stored with deterministic gzip compression to keep repository transfer manageable. Run `python studies/late_repair_20261201/restore_preparation.py` to recover their exact original bytes. The helper verifies the original SHA-256 identities and refuses to replace a conflicting existing file.

The freeze itself occurred at 15:17:36 UTC, and its complete identity was committed at `140fe20` before any new held-out response. These exact preparation files were retained in GitHub after launch. They do not constitute a new freeze or an amendment. The full prelaunch archive remains in the private evidence folder with its previously committed hash.
