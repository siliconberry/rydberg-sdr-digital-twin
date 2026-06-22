import onnx

# 1. Load the model that Python forcibly exported as IR 10
model_path = "mimo_hi_dpd_model.onnx"
model = onnx.load(model_path)

print(f"[BEFORE] Current Model IR Version: {model.ir_version}")

# 2. Forcefully downgrade the internal IR header value to match C++ (IR 9)
model.ir_version = 9

# 3. Save the patched version back to disk
onnx.save(model, model_path)
print(f"[AFTER] Successfully patched Model IR Version to: {model.ir_version}")
