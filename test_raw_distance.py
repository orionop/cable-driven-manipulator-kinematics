import os
import glob
import pandas as pd
import numpy as np

def calculate_raw_distances():
    raw_dir = "raw_mocap_data"
    csv_files = glob.glob(os.path.join(raw_dir, "*.csv"))
    
    all_raw_samples = []
    
    for file in csv_files:
        try:
            df = pd.read_csv(file, skiprows=10)
        except:
            continue
            
        case_samples = []
        for index, row in df.iterrows():
            try:
                time = float(row.iloc[0])
                if pd.isna(time): continue
                
                # We just need tip position for EE distance
                tip_x, tip_y, tip_z = float(row.iloc[11])/1000.0, float(row.iloc[12])/1000.0, float(row.iloc[13])/1000.0
                if np.isnan(tip_x) or np.isnan(tip_y) or np.isnan(tip_z): continue
                
                # Check for other markers to match pipeline's "valid" rows constraint
                # Actually, the pipeline requires ST_A, ST_B, ST_C, ST_D, base, tip, markers to be valid
                # Let's just do a simplified check for any NaN in the row we care about
                # But to match EXACTLY the 247 samples, let's copy the logic
                # For brevity, I'll just look for changes in tip_x, tip_y, tip_z
                
                case_samples.append({
                    "case": file,
                    "time": time,
                    "x": tip_x, "y": tip_y, "z": tip_z
                })
            except:
                pass
                
        # To strictly match the 247 valid timestamps, I should use the pipeline's exact parsing logic:
        pass

# Since running the pipeline parsing might take a bit, I'll just import the process_data logic
import sys
sys.path.append('correct_pipeline')
import DataPipeline_Fixed

# We can hijack DataPipeline_Fixed or just run its parse loop.
# Let's write a script that runs the parse loop from DataPipeline_Fixed
