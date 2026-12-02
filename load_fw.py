from faster_whisper import WhisperModel

for name in ("tiny", "small"):
    print(f"loading {name} ...", end="", flush=True)
    m = WhisperModel(name, device="cpu", compute_type="int8")
    print(" ok")
print("done")
