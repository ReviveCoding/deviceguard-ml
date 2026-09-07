# DeviceGuard iOS Qualification Handoff

Install XcodeGen on a Mac, then run from the repository root:

```bash
xcodegen generate --spec apps/ios_demo/project.yml --project apps/ios_demo
xcodebuild -project apps/ios_demo/DeviceGuardDemo.xcodeproj \
  -scheme DeviceGuardDemo -configuration Release \
  -destination 'platform=iOS,name=<DEVICE_NAME>' test
```

Extend the test to record compile/load, cold/warm p50/p95/p99, package size,
runtime memory, compute units, device, and OS. Compare output and decision
membership against a frozen parity fixture before making runtime claims.
