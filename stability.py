import torch
import time
import numpy as np
import cv2
import os
import csv
from ultralytics import YOLO  # Ensure YOLOv8 is correctly imported
from jtop import jtop  # For Jetson power measurement
import statistics
# Paths to your custom YOLO models
model_paths = {
    "YOLOv5n": "models/yolov5nano_small/yolov5n/weights/best.pt",
    "YOLOv5s": "models/yolov5nano_small/yolov5s/weights/best.pt",
    "YOLOv8n": "models/yolov8nano_and_small/Yolov8n/weights/best.pt",
    "YOLOv8s": "models/yolov8nano_and_small/Yolov8s/weights/best.pt",
}

# Load models onto GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
models = {name: YOLO(weights).to(device) for name, weights in model_paths.items()}

# Directory containing test images
input_path = "images/test/video_003_0249_png.rf.6c4a35d484f64d1af0605b825a6747eb.jpg"

# Function to get a list of image paths
def get_image_paths(directory):
    return [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith((".jpg", ".png", ".jpeg"))]

# Function to add synthetic noise
def add_noise(image, noise_type="gaussian"):
    if noise_type == "gaussian":
       
         # Generate noise with same shape as that of the image
        noise = np.random.normal(0, 25, image.shape) 

        # Add the noise to the image
        img_noised = image + noise

        # Clip the pixel values to be between 0 and 255.
        img_noised = np.clip(img_noised, 0, 255).astype(np.uint8)
      
        return cv2.add(image, img_noised)

    elif noise_type == "motion_blur":
        size = 7

        # generating the kernel
        kernel_motion_blur = np.zeros((size, size))
        kernel_motion_blur[int((size-1)/2), :] = np.ones(size)
        kernel_motion_blur = kernel_motion_blur / size

        # applying the kernel to the input image
        return cv2.filter2D(image, -1, kernel_motion_blur)
    return image
    
def run_yolo_warmup(image_path, model, use_cpu):
    # Power before
    #vdd_in_before, soc_before, cpu_gpu_before = get_power_usage_jtop()
    """Run YOLO model and measure inference time and power."""
    if (use_cpu):
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
   #device = torch.device("cpu" if use_cpu or not torch.cuda.is_available() else "cuda")
    image = cv2.imread(image_path)

    # Warm-up
    for _ in range(3):
        _ = model(image)
        
        
        
## Function to measure power consumption (optimized)
def get_power_usage(jetson):
    while jetson.ok():
        print(jetson.power)
        vdd_power = jetson.power["tot"]['power'] / 1000  # Convert mW to W
        soc_power = jetson.power["rail"]['VDD_SOC']['power'] / 1000  # Convert mW to W
        cpu_gpu_power= jetson.power["rail"]["VDD_CPU_GPU_CV"]["power"] / 1000  # Convert to W
        return cpu_gpu_power, soc_power, vdd_power


# Function to run inference and log results
def run_inference(model_name, model, image, noisy=False, runs=10, noise_type="gaussian"):
    inference_times = []
    power_readings = []
    confidences = []

    # Open jtop once
    with jtop() as jetson:
        image = cv2.imread(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB
        image = cv2.resize(image, (640, 640))  # Resize for YOLO
        if noisy:
            image = add_noise(image, noise_type=noise_type)  # Add synthetic noise
            print(f"Running with noise = {noise_type}")

        image = image.astype(np.float32) / 255.0  # Normalize (0-1)
        image = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0).to(device)  # Convert to tensor

        inference_times = []
        power_readings = []
        soc_power_readings = []
        vdd_power_readings = []
        confidences = []
        time.sleep(10)
        for _ in range(runs):

            gpu_power_before, soc_power_before , vdd_power_before = get_power_usage(jetson)
            start_time = time.time()
            print(f"Power before = {gpu_power_before}")
            if "YOLOv8" in model_name:
                results = model.predict(image, conf=0.4)
            else:
                results = model(image)

            inference_time = time.time() - start_time
            gpu_power_after, soc_power_after, vdd_power_after = get_power_usage(jetson)
            print(f"Power after = {gpu_power_after}")
            
            inference_times.append(inference_time)
            power_readings.append(gpu_power_after - gpu_power_before)
            soc_power_readings.append(soc_power_after - soc_power_before)
            vdd_power_readings.append(vdd_power_after - vdd_power_before)

            confidencesTest = results[0].boxes.conf
            


            if results  and results[0].boxes is not None:
                print("lenth: ", len(results[0].boxes.conf))
                confidences.append(confidencesTest.max().item())

        # Exclude 0.0 values from confidence stability calculation
        valid_confidences = [c for c in confidences if c > 0]

       # if len(valid_confidences) > 0:
         #   confidence_stability = statistics.stdev(confidences)
           # print(confidence_stability)
        #else:

            #confidence_stability = 10009.0

       # print(f"confidence_stability is {confidence_stability}")
        #time.sleep(1)

        return {
            "mean_inference_time": np.mean(inference_times),
            "std_inference_time": np.std(inference_times),
            "mean_power": np.mean(power_readings),
            "std_power": np.std(power_readings),
            "soc_mean_power": np.mean(soc_power_readings),
            "soc_std_power": np.std(soc_power_readings),
            "mean_confidence_stability": np.mean(confidences),
            "mean_vdd": np.mean(vdd_power_readings),
            #"std confidence_stability": np.std(confidences),

        }


# Run experiments for stability, robustness, and convergence
results = {}


for model_name, model in models.items():
    run_yolo_warmup(input_path, model, use_cpu=True)
    run_yolo_warmup(input_path, model, use_cpu=False)

for model_name, model in models.items():
    print(f"Running experiments for {model_name}")
    run_yolo_warmup(input_path, model, use_cpu=True)
    
    results[model_name] = {
        "stability": run_inference(model_name, model, input_path),
        "robustness (gaussian noise)": run_inference(model_name, model, input_path, noisy=True, noise_type="gaussian"),
        "robustness (motion blur)": run_inference(model_name, model, input_path, noisy=True, noise_type="motion_blur"),
        #"convergence": run_inference(model_name, model, input_path, noisy=False, runs=10),
    }

# Save results to CSV
csv_filename = "stability8_results.csv"
with open(csv_filename, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Model", "Test Type", "Mean Inference Time (s)", "Std Inference Time", "Mean Power (W)", "Std Power", "SOC_Mean Power (W)", "SOC_Std Power", "mean Confidence Stability","VDD Mean"])

    for model, metrics in results.items():
        for test, values in metrics.items():
            writer.writerow([
                model,
                test,
                values["mean_inference_time"],
                values["std_inference_time"],
                values["mean_power"],
                values["std_power"],
                values["soc_mean_power"],
                values["soc_std_power"],
                values["mean_confidence_stability"],
                values["mean_vdd"]
            ])

print(f"Results saved to {csv_filename}")
