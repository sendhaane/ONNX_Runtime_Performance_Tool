import json
import glob

# Find the profiling JSON file
files = glob.glob("onnxruntime_profile__2026-08-17_17-58-53_322.json")

if not files:
    print("No profiling JSON file found.")
    exit()

profile_file = files[-1]

print("Reading:", profile_file)

with open(profile_file, "r") as f:
    data = json.load(f)

results = []

for event in data:
    if event.get("cat") == "Node":
        name = event.get("name", "Unknown")
        duration = event.get("dur", 0)

        results.append((name, duration))

# Sort by execution time
results.sort(key=lambda x: x[1], reverse=True)

print("\nOperator Performance")
print("--------------------")

for name, duration in results[:20]:
    print(f"{name:60} {duration / 1000:.3f} ms")