# Roadmap

## PyTorch Baseline Reminder

Current runtime target:

```text
torch==2.10.0+cu130
```

When staying on this version, remember to rebuild ABI-sensitive wheels after major dependency updates:

- [ ] `flash-attn` / `flash-attn3`
- [ ] `onnxruntime-gpu`
- [ ] `sageattention`
- [ ] `decord`
- [ ] `comfy-aimdo` (only if you rely on `FORCE_LOCAL_COMFY_AIMDO=true`)
- [ ] Refresh `SelfBuiltWheels/` with rebuilt artifacts (happens automatically on container start)
- [ ] Optionally copy reused wheels into `DGX-Spark-WheelsBuilder/Wheels/` for faster image rebuilds
- [ ] Rebuild image: `docker compose build --no-cache`

## Quick Commands

```bash
# Rebuild/export flash-attn3 + onnxruntime wheels into DGX-Spark-WheelsBuilder/Wheels/
./DGX-Spark-WheelsBuilder/export_wheels.sh

# Rebuild full image (also refreshes image-built wheels like decord / comfy-aimdo / sageattention)
docker compose build --no-cache
```
