Overview
# This AI utilizes pre-trained skeletal keypoint tracking to locate a person's head and feet [NVIDIA jetson-inference GitHub]. It measures the vertical pixel distance between these joints in real time. By running these pixels through a calibrated lens formula or 3D depth sensor, it scales the image. This process successfully converts raw camera coordinates into precise physical measurements like meters or inches.

Things that I imported

I imported 6 things and here what the are and what they do

# sys is a bulit in module that stands for system and it gives your script direct access to variables and functions that interact very closely with the host operating system

# argparse is a built-in library that lets you pass custom settings into your script directly from the terminal command line

# cv2 is the Python library module for OpenCV (Open Source Computer Vision Library)

# jetson_utils is a specialized open-source media library created by NVIDIA specifically for Jetson hardware (like your Orin Nano or NX).

# jetson_inference is an open-source deep learning library created by NVIDIA specifically for their Jetson hardware line, including your Orin.

# poseNet is a deep learning model designed for real-time human pose estimation.

# videoSource is a specialized Python class inside NVIDIA’s jetson_utils library that handles capturing and managing video input streams.


Project Planning Worksheet

To pass this course, you'll need to create a project that matches this criteria: 
"Based on your understanding of the material, you're required to build and submit an open-source project that uses NVIDIA Jetson and incorporates elements of AI (machine learning or deep learning) with GPU acceleration, along with a video demonstrating the project in action. For example, you could collect your own dataset and train a new DNN model for a specific application, add a new autonomous mode to JetBot, or create a smart home / IoT device using AI - these need not be limited only to topics covered in the course. For inspiration, see the Jetson Community Projects page - the possibilities are endless!"

To pass the certification, your project will be reviewed based on the following criteria:
AI - The project uses deep learning, machine learning, and/or computer vision in a meaningful way and demonstrates a fundamental understanding of creating applications with AI. Factors include the effectiveness, technical complexity, and performance of your AI solution on Jetson.
Impact / Originality - The concept of your project is novel and applies AI to solve or address challenges or issues faced by yourself or society. Also, our ideas and work are either original or derivative in a significant way.
Reproducibility- Any plans, code, and resources needed for someone else to build and use the project are included in the repository and are easy to follow.
Presentation and Documentation - The video effectively demonstrates and explains various aspects of the project, and there exists a clear, complete README in the repository that documents any steps needed to build/run the project, along with diagrams and images. 

Follow these steps to plan out your project
Part One: Brainstorming
Write down 3-5 ideas for problems that you see in the world around you that you could create an AI to help solve. You can use student example projects or community example projects for inspiration or look back on past lessons that you enjoyed. 

1.  Height Finder

2. Food Teller
 
3. Color Teller
 
4. Material Teller
 
5.  



Part Two: Details
Write down the answers to these questions for your two favorite ideas:

AI: How would the AI work? Technically speaking what kind of network is it and how does this network work? 


Idea 1: The AI would look at a food and tell you what food it is. 



Idea 2: Height Measurement would measure your height and tell you your height and things around you regardless of how far away you are.





Impact: What impact would this project have? Who does it impact and in what ways? 

It might help grocery stores be faster in the way that hopefully the AI can look at all the items at once




Idea 2: The height measurer would help by maybe helping doctors get more accurate height of their patients.



Part Three: Resources
Now that you have thought out the impact and technical aspects of how the AI will work, it is time to map out what resources are going to be needed to complete your project. 

Docs from jetson-inference: Add your documentation or tutorial link below
https://drive.google.com/file/d/1FeSPE-kO9w9JrozhGJldVIW8sTS0tNWa/view?usp=sharing 




Example code: Add your example code below
import sys
import argparse
import cv2  
import numpy as np
import jetson_utils
from jetson_inference import poseNet
from jetson_utils import videoSource

# 1. Parse command line arguments
parser = argparse.ArgumentParser(description="Human Pose Estimation & Streamer on Jetson Orin", 
                                 formatter_class=argparse.RawTextHelpFormatter, 
                                 epilog=poseNet.Usage())

parser.add_argument("input", type=str, default="v4l2:///dev/video0", nargs='?', help="URI of the input stream")
parser.add_argument("--network", type=str, default="resnet18-body", help="pre-trained model to load")
parser.add_argument("--overlay", type=str, default="links,keypoints", help="pose overlay flags")
parser.add_argument("--threshold", type=float, default=0.15, help="minimum detection threshold")

try:
    args, unknown = parser.parse_known_args()
except:
    parser.print_help()
    sys.exit(0)



Datasets: If applicable, add the dataset that you will be using below



Miscellaneous: Add any other resources you might need for your project below. 




Part Four: Documentation

Video: Write down any key points that you want to add into your video below

 The material tracker can help teach kids about the different materials

 

 

 

Documentation: Write down any key points that you want to make sure are in your readme doc. 

 

 

 

 

Reproducibility: How could your project be reproduced or run on another machine. Make sure to remember all steps that make your project work. 

1.  I think that after I got this one to work I would make it so it would work with other things like computers without webcams

2. 
 
3. 
 
4.  



