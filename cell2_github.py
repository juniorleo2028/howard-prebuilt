# Cell 2 (v5, GitHub) — run AFTER Cell 1 (pip installs).
# Downloads the Howard voice-clone engine (.so) from ကိုကို's own public
# repo juniorleo2028/howard-prebuilt — no Drive, no gdown, no file IDs.
# The .so replaces VoxCPM inside the Voice Clone bot (model only).
# Place: run this cell, then start the bot. The .so goes to
# /content/bot_core.abi3.so (same place as before).

import urllib.request
import os

SO_URL = ("https://raw.githubusercontent.com/juniorleo2028/howard-prebuilt"
          "/main/bot_core.abi3.so")
OUT = "/content/bot_core.abi3.so"

print("Downloading bot_core.abi3.so from GitHub...")
urllib.request.urlretrieve(SO_URL, OUT)
size = os.path.getsize(OUT)
print(f"Saved {OUT} ({size} bytes)")
assert size > 1_000_000, "download looks incomplete — re-run this cell"
print("OK — start the bot now.")
