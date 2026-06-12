Repository Contents
`blobsimv4.py`: Real-time 2D simulation with UI and tracking dashboard.
`multi_run_sim_v4.py`: Headless batch runner for multi-day simulations across selection pressures.
`plot_all_batches.py`: Visualization engine generating Matplotlib charts from batch data.

Setup and Installation
Requires Python 3.8+.


Set up and activate a virtual environment:

Bash:
python -m venv venv
# for Windows:
venv\Scripts\activate
# for macOS/Linux:
source venv/bin/activate
Install required libraries:

Bash:
pip install numpy scipy matplotlib pygame Pillow

Running the Code
1. Interactive Simulation

Bash:
python blobsimv4.py
#Adjust parameters in the menu, then click "START SIMULATION".

2. Generate Batch Data

Bash:
python multi_run_sim_v4.py
#Runs headless multiprocessing simulations. Outputs .json files. This may take some time depending on your CPU.


3. Data Visualization

Bash:
python plot_all_batches.py
#Generates high-resolution .png graphs in dedicated subfolders based on the JSON data.