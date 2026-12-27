"""Download person 1's recordings, the photos, and the photo model (about 13 GB), then unpack."""
import http.client
import time

from core.things_data import FILES, download, unpack

for name in FILES:
    for attempt in range(10):
        try:
            download(name)
            break
        except (OSError, http.client.HTTPException) as error:
            print(f"{name} attempt {attempt + 1}: {error!r}", flush=True)
            time.sleep(30)
    else:
        raise SystemExit(f"{name} could not be downloaded")
    if name.endswith(".zip"):
        unpack(name)

from huggingface_hub import snapshot_download

snapshot_download("facebook/dinov2-large", allow_patterns=["*.json", "model.safetensors"])
print("all files ready", flush=True)
