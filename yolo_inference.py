
import torch
import sys
import ultralytics
print(ultralytics.__file__)

from pathlib import Path

#repo_path = Path(__file__).parent / "yolo"  # Adjust if necessary
from ultralytics import YOLO
import cv2
import time
import argparse
#from  hubconf import custom



def run_yolo_inference(image_path, model_weights_list, use_cpu):

    results_dict = {}

    # Select device (CUDA if available and not forced to CPU)
    device = torch.device("cpu" if use_cpu or not torch.cuda.is_available() else "cuda")

    print(f"Using device: {device}")

    for model_weights in model_weights_list:
       # model = custom(path_or_model=model_weights)  # custom example


        # Determine model type based on weights
        model_type = "YOLOv5" if "yolov5" in model_weights.lower() else "YOLOv8"
        print(model_type)
        print(model_weights)

#        repo_path = repo_path_v5 if model_type == "YOLOv5" else './yolov8'
        model = YOLO(model_weights)



        # Load custom model weights

#        model = torch.hub.load('./yolov5', 'custom', path=model_weights, source='local', force_reload=True).to(device)
#        model = YOLO('.', 'custom', path=model_weights, source='local').to(device)

        

        # Start timing inference

        start_time = time.time()

        

        # Run inference

        results = model("./images/crayfish2.jpg")

        

        # End timing inference

        inference_time = time.time() - start_time

        

        # Display results

#        results.show()
# Check if the results are a list (in case of multiple images) and handle appropriately
        if isinstance(results, list):
            for result in results:
                #result.show()  # Show each result individually
                #Access pandas() for each result
                detections = result.names
                print(detections)
        else:
#            results.show()  # If it's a single result, just show it directly
# Access pandas() for each result
            detections = result.names
            print(detections)

        

        # Store results

        results_dict[model_weights] = {

            "detections": str(results[0].boxes),

            "inference_time": inference_time

        }

    

    # Save results to a text file

    output_file = "yolo8n_results.txt"

    with open(output_file, "w") as f:

        for model_weights, result in results_dict.items():

            f.write(f"Model: {model_weights}\n")

            f.write(result["detections"] + "\n")

            f.write(f"Inference Time: {result['inference_time']:.4f} seconds\n\n")

    

    print(f"Results saved to {output_file}")



if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run YOLOv5 and YOLOv8 inference on an image with custom weights.")

    parser.add_argument("image_path", type=str, help="Path to the image file")

    parser.add_argument("--models", nargs='+', required=True, help="List of custom model weights to use for inference")

    parser.add_argument("--cpu", action='store_true', help="Force using CPU instead of GPU")

    args = parser.parse_args()

    

    run_yolo_inference(args.image_path, args.models, args.cpu)


