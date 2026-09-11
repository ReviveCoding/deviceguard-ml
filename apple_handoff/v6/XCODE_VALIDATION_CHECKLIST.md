# Xcode Validation Checklist

- [ ] Verify package hash against manifest.
- [ ] Compile generated model interface.
- [ ] Confirm exact input order, Float32 shape `[1,14]`, and output name.
- [ ] Compare sigmoid(logit) with frozen source vectors across edge cases.
- [ ] Exercise `.cpuOnly`, `.cpuAndGPU`, and `.all` separately.
- [ ] Record OS, Xcode, hardware, compute units, and failures.
- [ ] Do not infer Neural Engine use from `.all`; verify with appropriate Apple tooling.
