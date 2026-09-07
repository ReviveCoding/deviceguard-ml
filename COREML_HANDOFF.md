# Core ML Handoff

Linux conversion passed for:

- `artifacts/coreml/XGBoostBaseline.mlmodel`, SHA-256
  `bd63bec37936ea1e97a4226ab9ebfc58cf75018c4a548e8cbd6322dc9c94fa71`;
- `artifacts/coreml/CompactMLP.mlpackage`, tree hash
  `d753835d40bb9e569c9ea5ac8c49cf8a8276a50ac443250f1c5bc41250bb9539`.

The MLP input is a 1x14 EDGE vector normalized with the training mean/std stored
in the source checkpoint. The tree model consumes the ordered EDGE feature
names from `FEATURE_CONTRACT.md`. Validate feature order, source/Core ML score
parity, and policy membership on macOS before device work.

On a Mac with Xcode, open `apps/ios_demo`, add the model artifact to an Xcode
target, and execute:

```bash
xcodegen generate --spec apps/ios_demo/project.yml --project apps/ios_demo
xcodebuild -project apps/ios_demo/DeviceGuardDemo.xcodeproj \
  -scheme DeviceGuardDemo -configuration Release \
  -destination 'platform=iOS,name=<DEVICE_NAME>' test
```

Record Mac/device model, OS, compute units, compile/load time, cold/warm p50,
p95, p99, package size, memory, and source/Core ML parity. Until that command
runs on physical hardware, `COREML_RUNTIME` and
`APPLE_DEVICE_QUALIFICATION` remain `BLOCKED_EXTERNAL`.
