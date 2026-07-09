import sys
import argparse
import cv2  # Used for reliable live window rendering
import jetson_utils
from jetson_inference import poseNet
from jetson_utils import videoSource

# 1. Parse command line arguments
parser = argparse.ArgumentParser(description="Human Pose Estimation & Pixel Height Tracker on Jetson Orin", 
                                 formatter_class=argparse.RawTextHelpFormatter, 
                                 epilog=poseNet.Usage())

parser.add_argument("input", type=str, default="/dev/video0", nargs='?', help="URI of the input stream")
parser.add_argument("--network", type=str, default="resnet18-body", help="pre-trained model to load")
parser.add_argument("--overlay", type=str, default="links,keypoints", help="pose overlay flags")
parser.add_argument("--threshold", type=float, default=0.15, help="minimum detection threshold")

try:
    args, unknown = parser.parse_known_args()
except:
    parser.print_help()
    sys.exit(0)

# 2. Initialize PoseNet and Video Input
net = poseNet(args.network, sys.argv, args.threshold)
input_stream = videoSource(args.input, argv=sys.argv)

print("\n--- PoseNet Height Tracker Live Window Initialized ---\n")
print("-> Press 'q' inside the video window to safely exit.")

# 3. Main Processing Loop
while True:
    img = input_stream.Capture()
    if img is None:
        continue

    # Run inference (this automatically modifies the 'img' buffer with overlay links)
    poses = net.Process(img, overlay=args.overlay)

    # Process each detected person
    for index, pose in enumerate(poses):
        highest_y = float('inf')
        lowest_y = float('-inf')

        # Upper body joints (0=Nose, 1=Neck, 2=RShoulder, 5=LShoulder, 14=REye, 15=LEye, 16=REar, 17=LEar)
        upper_body_ids = [0, 1, 2, 5, 14, 15, 16, 17]
        for kp_id in upper_body_ids:
            idx = pose.FindKeypoint(kp_id)
            if idx >= 0: 
                kp = pose.Keypoints[idx]
                if kp.y < highest_y: 
                    highest_y = kp.y

        # Lower body joints (10=RKnee, 11=RAnkle, 13=LKnee, 14=LAnkle)
        lower_body_ids = [10, 11, 13, 14]
        for kp_id in lower_body_ids:
            idx = pose.FindKeypoint(kp_id)
            if idx >= 0:
                kp = pose.Keypoints[idx]
                if kp.y > lowest_y: 
                    lowest_y = kp.y

        if highest_y != float('inf') and lowest_y != float('-inf'):
            pixel_height = lowest_y - highest_y
            print(f"[Person ID {index}] Tracked Pixel Height: {pixel_height:.2f} px")
        else:
            box_height = pose.Bottom - pose.Top
            print(f"[Person ID {index}] Partial skeleton. Box Height: {box_height:.2f} px")



    

    # 4. Convert CUDA image to an OpenCV compatible format for a window display
    cv_img = jetson_utils.cudaToNumpy(img)
    cv_img = cv2.cvtColor(cv_img, cv2.COLOR_RGBA2BGR)

    # Add an FPS text counter on the frame using OpenCV
    cv2.putText(cv_img, f"Network FPS: {net.GetNetworkFPS():.1f}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display the window live
    cv2.imshow("Jetson Orin Live Tracker", cv_img)

    # Break loop safely if user presses 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
