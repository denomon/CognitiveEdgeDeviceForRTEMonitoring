import subprocess
import re
import time
import torch
import cv2
import csv
from ultralytics import YOLO
from jtop import jtop, JtopException

def get_power_usage():
    """Extracts CPU & GPU power usage using jtop."""
    try:
        # Create an instance of jtop
        with jtop() as jetson:
            # Extract the power data from the dictionary
            power_data = jetson.power

            
            # Get CPU+GPU power (in mW) and SOC power (in mW)
            cpu_gpu_power_mw = power_data['rail']['VDD_CPU_GPU_CV']['power']
            soc_power_mw = power_data['rail']['VDD_SOC']['power']
            vdd_power_mw = power_data['rail']['VDD_SOC']['power']
            
            # Convert from mW to W (Watts)
            cpu_gpu_power = cpu_gpu_power_mw / 1000  # Convert to Watts
            soc_power = soc_power_mw / 1000  # Convert to Watts
            vdd_power = vdd_power_mw / 1000  # Convert to Watts
            
            return cpu_gpu_power, soc_power,vdd_power
    
    except JtopException as e:
        print(f"Error reading power using jtop: {e}")
        return None, None




def run_yolo_inference(image_path, model_weights_list, use_cpu):
    
    # Store results
    run_results = []
    
    if (use_cpu):
        device = torch.device("cpu")
    else: 
        device = torch.device("cuda")
    
    print(f"Using device: {device}")

    models = {model_weights: YOLO(model_weights).to(device) for model_weights in model_weights_list}

    for model_weights, model in models.items():




        image = cv2.imread(image_path)
        if image is None:
            print(f"Failed to load image from path: {image_path}")
            continue
        image_resized = cv2.resize(image, (640, 640))
        
        cpu_power_before, soc_power_before, vdd_power_before = get_power_usage()
        start_time = time.time()
        results = model(image_resized, conf=0.1)
        inference_time = time.time() - start_time

        cpu_power_after, soc_power_after, vdd_power_after = get_power_usage()

        # Calculate average power during inference
        avg_cpu_power = (cpu_power_before + cpu_power_after) / 2 if cpu_power_before and cpu_power_after else None
        avg_soc_power = (soc_power_before + soc_power_after) / 2 if soc_power_before and soc_power_after else None
        avg_vdd_power = (vdd_power_before + vdd_power_after) / 2 if vdd_power_before and vdd_power_after else None

        print(f"{model_weights} on {device}: {inference_time:.4f}s | CPU+GPU Power: {avg_cpu_power:.2f}W | SOC Power: {avg_soc_power:.2f}W")
    	# Append results for both CPU and GPU
        run_results.append({
          "model_name": model_weights,
          "device": "CPU" if use_cpu else "GPU",
          "inference_time": inference_time,
          "cpu_gpu_power": avg_cpu_power,
          "soc_power": avg_soc_power,
          "vdd_power": avg_vdd_power
        })
    

    return run_results
    
    
    

def save_results_to_csv(results_dict, filename="cpu_gpu2_results.csv"):
    """Saves inference time and power data to a CSV file for paper reporting."""
    with open(filename, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Device", "Inference Time (s)", "CPU+GPU Power (W)", "SOC Power (W)", "VDD Power (W)"])
        
        for result in results_dict:

            writer.writerow([
                result["model_name"],
                result["device"],
                f"{result['inference_time']:.4f}",
                f"{result['cpu_gpu_power']:.2f}" if result['cpu_gpu_power'] else "N/A",
                f"{result['soc_power']:.2f}" if result['soc_power'] else "N/A"
                f"{result['vdd_power']:.2f}" if result['vdd_power'] else "N/A"
            ])

    print(f"Results saved to {filename}")
    
    
# Example usage:
image_path = "val_batch2_pred.jpg"
models = ["models/yolov5nano_small/yolov5n/weights/best.pt", "models/yolov5nano_small/yolov5s/weights/best.pt", "models/yolov8nano_and_small/Yolov8n/weights/best.pt","models/yolov8nano_and_small/Yolov8s/weights/best.pt"]
use_cpu = False  # Set to True to test CPU performance
run_results = run_yolo_inference(image_path, models, use_cpu)

save_results_to_csv(run_results)

#run with cpu

run_results2 = run_yolo_inference(image_path, models, use_cpu=True)

save_results_to_csv(run_results2)

