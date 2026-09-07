# Apple Runtime Report

`COREML_RUNTIME = BLOCKED_EXTERNAL`  
`APPLE_DEVICE = BLOCKED_EXTERNAL`

The current host is Linux and has no `xcodebuild` or reachable Apple device.
The frozen v2 XGBoost structural export remains unchanged at
`artifacts/v2/coreml/XGBoostV2.mlmodel`, SHA-256
`314a18578961b5299618ece7fecae4cb0cc258ab48c3b0811339a8c04a749e57`.
No Core ML execution, Neural Engine placement, load time, memory use, or
physical-device latency is inferred from conversion.

On a Mac, add the frozen v2 artifact to the existing application target and
run on a connected device:

```bash
cd /path/to/deviceguard-ml
xcodegen generate --spec apps/ios_demo/project.yml --project apps/ios_demo
xcodebuild -project apps/ios_demo/DeviceGuardDemo.xcodeproj \
  -scheme DeviceGuardDemo -configuration Release \
  -destination 'platform=iOS,name=<DEVICE_NAME>' test
```

Record the artifact hash, Mac/device model, OS, Xcode/Core ML versions, compute
configuration, compile/load time, cold latency, warm p50/p95/p99, memory where
available, and source/Core ML parity.
