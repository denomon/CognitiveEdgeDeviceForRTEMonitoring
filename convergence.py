import torch
import time
import cv2
import subprocess
import csv
import gc
from jtop import jtop, JtopException
from ultralytics import YOLO

# Define models to test
model_paths = {
    "YOLOv5n": "models/yolov5nano_small/yolov5n/weights/best.pt",
    "YOLOv5s": "models/yolov5nano_small/yolov5s/weights/best.pt",
    "YOLOv8n": "models/yolov8nano_and_small/Yolov8n/weights/best.pt",
    "YOLOv8s": "models/yolov8nano_and_small/Yolov8s/weights/best.pt",
}

def get_power_usage():
    """Extracts CPU & GPU power usage using jtop."""
    try:
        # Create an instance of jtop
        with jtop() as jetson:
            while jetson.ok():
            # Extract the power data from the dictionary
                power_data = jetson.power

            
            # Get CPU+GPU power (in mW) and SOC power (in mW)
                cpu_gpu_power_mw = power_data['rail']['VDD_CPU_GPU_CV']['power']
                soc_power_mw = power_data['rail']['VDD_SOC']['power']
                print(power_data)
            # Convert from mW to W (Watts)
                cpu_gpu_power = cpu_gpu_power_mw / 1000  # Convert to Watts
                soc_power = soc_power_mw / 1000  # Convert to Watts
            
                return cpu_gpu_power, soc_power
    
    except JtopException as e:
        print(f"Error reading power using jtop: {e}")
        return None, None



def run_yolo_inference(image_path, model, use_cpu):
    """Runs inference and measures power usage."""
    device = torch.device("cpu" if use_cpu or not torch.cuda.is_available() else "cuda")
    if (use_cpu):
          device = torch.device("cpu")
    else:
          device = torch.device("cuda")
    #print(f"Loading model {model_weights} on {device}...")

    #model = YOLO(model_weights).to(device)

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image from {image_path}")
        return None, None, None

    # Warm-up (Run 3 times to stabilize inference time)
    for _ in range(3):
       _ = model(image)

    # Measure power before inference
    cpu_power_before, soc_power_before = get_power_usage()

    # Measure inference time
    torch.cuda.synchronize() if device.type == "cuda" else None  # Ensure GPU sync
    start_time = time.time()
    results = model(image)  
    inference_time = time.time() - start_time

    torch.cuda.synchronize() if device.type == "cuda" else None  # Ensure GPU sync


    # Measure power after inference
    cpu_power_after, soc_power_after = get_power_usage()

    # Calculate average power consumption
    cpu_gpu_power = (cpu_power_before + cpu_power_after) / 2 if cpu_power_before and cpu_power_after else None
    soc_power = (soc_power_before + soc_power_after) / 2 if soc_power_before and soc_power_after else None


    # Cleanup memory
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return inference_time, cpu_gpu_power, soc_power

def save_results_to_csv(results_dict, filename="inference_results.csv"):
    """Saves inference time and power data to a CSV file for paper reporting."""
    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Device", "Inference Time (s)", "CPU+GPU Power (W)", "SOC Power (W)"])
        
        for model, result in results_dict.items():
            writer.writerow([
                model,
                "CPU" if "cpu" in result["device"] else "GPU",
                f"{result['inference_time']:.4f}",
                f"{result['cpu_gpu_power']:.2f}" if result['cpu_gpu_power'] else "N/A",
                f"{result['soc_power']:.2f}" if result['soc_power'] else "N/A"
            ])

    print(f"Results saved to {filename}")

# Image path
image_path = "val_batch2_pred.jpg"  # Replace with your test image

# Store results
results = {}

# Load image
image_path = "val_batch2_pred.jpg"
image = cv2.imread(image_path)

# Store results
results = {}

# Initialize models (outside the loop)
models = {name: YOLO(weights).to("cuda" if torch.cuda.is_available() else "cpu") for name, weights in model_paths.items()}

# Run inference on all models
for model_name, model in models.items():

#for model_name, model_weights in model_paths.items():
    print(f"Running {model_name} on CPU...")
    cpu_time, cpu_power, soc_power = run_yolo_inference(image_path, model, use_cpu=True)

    print(f"Running {model_name} on GPU...")
    gpu_time, gpu_power, soc_power = run_yolo_inference(image_path, model, use_cpu=False)

    # Calculate speedup
    speedup = cpu_time / gpu_time if cpu_time and gpu_time else None
    results[model_name] = {
        "device": "cpu",
        "inference_time": cpu_time,
        "cpu_gpu_power": cpu_power,
        "soc_power": soc_power
    }
    results[f"{model_name}_GPU"] = {
        "device": "gpu",
        "inference_time": gpu_time,
        "cpu_gpu_power": gpu_power,
        "soc_power": soc_power
    }

    print(f"{model_name}: CPU={cpu_time:.4f}s, GPU={gpu_time:.4f}s, Speedup={speedup:.2f}x")
    print(f"   CPU+GPU Power={cpu_power:.2f}W, SOC Power={soc_power:.2f}W")

# Save results to CSV
save_results_to_csv(results)
