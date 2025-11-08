"""
Startup script for the Car Parking Detection System
"""

import os
import sys
import subprocess


def install_dependencies():
    """Install Python dependencies"""
    print("Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Failed to install dependencies: {e}")
        return False

def start_server():
    """Start the FastAPI server"""
    print("Starting Car Parking Detection System...")
    print("Press Ctrl+C to stop the server")
    print("-" * 50)

    try:
        # Run the main application
        subprocess.run([sys.executable, "main.py"])
    except KeyboardInterrupt:
        print("\nServer stopped by user")
    except Exception as e:
        print(f"Error starting server: {e}")

def main():
    """Main startup function"""
    print("Car Parking Detection System Startup")
    print("=" * 50)

    # Install dependencies
    if not install_dependencies():
        print("\nFailed to install dependencies.")
        sys.exit(1)

    print("\nSystem ready!")

    # Start the server
    start_server()

if __name__ == "__main__":
    main()
