import onnxruntime as ort
import numpy as np

model_path = "model.onnx"

options = ort.SessionOptions()

# Enable profiling
options.enable_profiling = True

session = ort.InferenceSession(
    model_path,
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

# Get input information
input_info = session.get_inputs()[0]
input_name = input_info.name
input_shape = input_info.shape

# Replace dynamic dimensions
shape = [
    1 if isinstance(x, str) or x is None else x
    for x in input_shape
]

input_data = np.random.random(shape).astype(np.float32)

# Run several inferences
for _ in range(20):
    session.run(None, {input_name: input_data})

# Stop profiling and save profile
profile_file = session.end_profiling()

print("Profiling completed!")
print("Profile saved to:")
print(profile_file)