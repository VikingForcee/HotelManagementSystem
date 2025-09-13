#!/usr/bin/env python3
"""
Setup script for Hotel Visitor Tracking System
This script handles the complex installation of face_recognition and its dependencies
"""

import subprocess
import sys
import os
import importlib.util

def check_package_installed(package_name):
    """Check if a package is installed"""
    spec = importlib.util.find_spec(package_name)
    return spec is not None

def install_package(package):
    """Install a package using pip"""
    print(f"Installing {package}...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✓ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install {package}: {e}")
        return False

def install_from_git(git_url):
    """Install a package from git"""
    print(f"Installing from {git_url}...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", f"git+{git_url}"])
        print(f"✓ Successfully installed from {git_url}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install from {git_url}: {e}")
        return False

def main():
    print("="*60)
    print("Hotel Visitor Tracking System - Setup Script")
    print("="*60)
    
    # Check Python version
    if sys.version_info < (3, 7):
        print("Error: Python 3.7 or higher is required")
        sys.exit(1)
    
    print(f"Python version: {sys.version}")
    print()
    
    # List of packages to install in order
    packages = [
        "pip",  # Upgrade pip first
        "setuptools",
        "wheel",
        "cmake",
        "numpy",
        "Pillow",
    ]
    
    print("Installing basic dependencies...")
    for package in packages:
        if package == "pip":
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        else:
            install_package(package)
    
    print("\nInstalling dlib (this may take a while)...")
    
    # Try to install dlib
    dlib_installed = False
    
    # Try regular dlib first
    if install_package("dlib"):
        dlib_installed = True
    else:
        print("Regular dlib installation failed, trying dlib-binary...")
        if install_package("dlib-binary"):
            dlib_installed = True
    
    if not dlib_installed:
        print("Error: Could not install dlib")
        print("Please install Visual Studio Build Tools and try again")
        print("Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/")
        return False
    
    print("\nInstalling face_recognition...")
    
    # Install face_recognition
    if not install_package("face-recognition"):
        print("face-recognition installation failed")
        return False
    
    # Install face_recognition_models
    print("\nInstalling face_recognition_models...")
    
    if not install_from_git("https://github.com/ageitgey/face_recognition_models"):
        # Try alternative method
        print("Trying alternative installation method...")
        if not install_package("face-recognition-models"):
            print("Warning: face_recognition_models installation failed")
            print("You may need to install it manually")
    
    # Install OpenCV
    print("\nInstalling OpenCV...")
    install_package("opencv-python")
    
    print("\nTesting installation...")
    
    # Test imports
    try:
        import cv2
        print("✓ OpenCV imported successfully")
    except ImportError:
        print("✗ OpenCV import failed")
        return False
    
    try:
        import face_recognition
        print("✓ face_recognition imported successfully")
    except ImportError as e:
        print(f"✗ face_recognition import failed: {e}")
        return False
    
    try:
        import dlib
        print("✓ dlib imported successfully")
    except ImportError:
        print("✗ dlib import failed")
        return False
    
    print("\n" + "="*60)
    print("✓ SETUP COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("You can now run: python main.py")
    print()
    
    # Create necessary directories
    directories = ["staff_faces", "visitor_images"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")
    
    print("\nSetup Instructions:")
    print("1. Add staff photos to the 'staff_faces' folder")
    print("2. Name files with staff names (e.g., 'john_doe.jpg')")
    print("3. Run 'python main.py' to start the system")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\nSetup failed. Please check the error messages above.")
        input("Press Enter to exit...")
        sys.exit(1)
    else:
        input("\nPress Enter to exit...")