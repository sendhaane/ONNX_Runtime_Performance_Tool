import onnxruntime as ort
import numpy as np
import time

model_path = "model.onnx"

# Load model
session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

# Get input information
input_info = session.get_inputs()[0]

input_name = input_info.name
input_shape = input_info.shape

print("Input name:", input_name)
print("Input shape:", input_shape)

# Replace dynamic dimensions if present
shape = [
    1 if isinstance(x, str) or x is None else x
    for x in input_shape
]

# Create random input
input_data = np.random.random(shape).astype(np.float32)

# Warm-up
for _ in range(10):
    session.run(None, {input_name: input_data})

# Benchmark
num_runs = 100

start = time.perf_counter()

for _ in range(num_runs):
    session.run(None, {input_name: input_data})

end = time.perf_counter()

total_time = end - start
average_time = total_time / num_runs

print("\nResults")
print("-------")
print("Total time:", total_time, "seconds")
print("Average inference time:", average_time, "seconds")
print("Average inference time:", average_time * 1000, "ms")
print("Throughput:", 1 / average_time, "inferences/sec")