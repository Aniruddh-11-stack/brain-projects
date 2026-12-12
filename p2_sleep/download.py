"""Download all 151 HMC nights (about 16 GB). Safe to stop and run again."""
import http.client
import sys
import time

from core.sleep_data import FOLDER, NIGHTS, download

missed = []
for night in NIGHTS:
    for attempt in range(10):
        try:
            download([night])
            break
        except (OSError, http.client.HTTPException) as error:
            print(f"{night} attempt {attempt + 1}: {error!r}", flush=True)
            time.sleep(min(30 * (attempt + 1), 300))
    else:
        missed.append(night)

print(f"{len(NIGHTS) - len(missed)} of {len(NIGHTS)} nights in {FOLDER}; missed: {missed}")
sys.exit(bool(missed))
