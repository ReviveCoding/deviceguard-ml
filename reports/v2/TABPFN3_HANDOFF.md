# TabPFN-3 Handoff

Status: `BLOCKED_USER_ACTION`. The official package requires explicit model-weight
license acceptance. After accepting through the Prior Labs account interface,
set `TABPFN_TOKEN` in the shell without committing it, then run:

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
TABPFN_TOKEN=<TOKEN> /home/bjw-0/.local/share/deviceguard-ml-runtime/envs/deviceguard-ml/bin/python -m deviceguard.v2_tabpfn --freeze-and-run
```

The extension must record the installed version, TabPFN-3 checkpoint, documented
row-feature envelope, frozen sample/feature protocol, and non-commercial weight
license. No token or weight is stored in Git.
