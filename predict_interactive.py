import importlib.util
import pandas as pd

# Load the MLP module
spec = importlib.util.spec_from_file_location("mlp", "02_task1_mlp.py")
mlp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mlp)

print("Fake News Detection (MLP Model)")
print("Type 'exit' to stop\n")

while True:
    text = input("Enter text: ")

    if text.lower() == "exit":
        break

    mlp.demo_predict([text])