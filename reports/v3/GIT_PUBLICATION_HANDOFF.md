# Git and GitHub Publication Handoff

`GIT_IDENTITY = PASS`  
`GITHUB_PUSH = BLOCKED_USER_ACTION`

The existing user identity `Jinwoo Bae <bjw-0907@hanmail.net>` is configured for
new v3 Git objects. The annotated `v2-advanced-locked` tag resolves to `dab2cfd`.
No remote exists, so no authentication check, repository creation, or push was
attempted.

After substituting the user's intended existing project URL:

```bash
cd /mnt/c/Users/bjw-0/Downloads/deviceguard-ml
git remote add origin <INTENDED_PROJECT_URL>
git remote -v
git push origin main v2-advanced-external v3-external-validation
git push origin v1-open-core-locked v2-advanced-locked v3-external-closure-partial
```

Before pushing, verify that `origin` belongs to the intended account/project and
that authentication succeeds. Do not force-push or move immutable tags. If an
intended `origin` is configured independently, omit `git remote add`.
