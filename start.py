#!/usr/bin/env python3
"""
Startup script for Image Caption Generator
"""

import os
import sys
import subprocess

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import torch
        import flask
        import PIL
        import pandas
        import numpy
        print("✅ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("💡 Run: pip install -r requirements.txt")
        return False

def check_model():
    """Check if the trained model exists"""
    if os.path.exists('best_model.pth'):
        print("✅ Trained model found")
        return True
    else:
        print("❌ Trained model not found")
        print("💡 Run: python model.py to train the model")
        return False

def main():
    """Main startup function"""
    print("🎨 Image Caption Generator - Startup")
    print("=" * 40)
    
    # Check dependencies
    if not check_dependencies():
        return False
    
    # Check model
    if not check_model():
        print("\n🚀 Training model...")
        try:
            result = subprocess.run([sys.executable, 'model.py'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print("✅ Model trained successfully")
            else:
                print(f"❌ Training failed: {result.stderr}")
                return False
        except Exception as e:
            print(f"❌ Error training model: {e}")
            return False
    
    # Start the application
    print("\n🚀 Starting web application...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("🛑 Press Ctrl+C to stop the application")
    print("=" * 40)
    
    try:
        subprocess.run([sys.executable, 'main.py'])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 