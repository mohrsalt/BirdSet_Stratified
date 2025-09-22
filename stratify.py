from birdset.configs.datamodule_configs import DatasetConfig, LoadersConfig
from birdset.datamodule.components.transforms import BirdSetTransformsWrapper
from birdset.datamodule.birdset_datamodule import BirdSetDataModule
from datasets import load_from_disk
import numpy as np
# initiate the data module
dm = BirdSetDataModule(
    dataset= DatasetConfig(
        data_dir='/home/users/ntu/bhargavi/scratch/newbird', # specify your data directory!
        hf_path='DBD-research-group/BirdSet',
        hf_name='XCM',
        n_workers=3,
        
        task="multiclass",
#        classlimit=10, #limit of samples per class 
#        eventlimit=5, #limit of events that are extracted for each sample
        sample_rate=32000,
    ),
    loaders=LoadersConfig(), # only utilized in setup; default settings
    transforms=BirdSetTransformsWrapper() # set_transform in setup; default settings to spectrogram
)

# prepare the data
dm.prepare_data()

# manually load the complete prepared dataset (without any transforms). you have to cast the column with audio for decoding
ds = load_from_disk(dm.disk_save_path)
#print(ds["train"][0])

import pandas as pd
df = pd.DataFrame()
df[['labels', 'filepath','detected_events']] = np.nan
N=409
a = [0 for x in range(N)]
for idx,row in enumerate(ds["train"]):
	classidx=row["labels"]
	if a[classidx]>=600:
		continue

	new_row_data = {
    "labels": classidx,
    "filepath": row["filepath"],
    "detected_events": [float(x) for x in row["detected_events"]]  # force list of floats
}
	#df["labels"]=classidx
	#df["filepath"]=row["filepath"]
	#df["detected_events"]=row["detected_events"]
	df = pd.concat([df, pd.DataFrame([new_row_data])], ignore_index=True)
	a[classidx]=a[classidx]+(row["detected_events"][1]-row["detected_events"][0])
#print(a)
#print(type(df["detected_events"].iloc[0]))
for i in range(N):
	if (a[i]<300):
		print(f"Class {i}: {a[i]/60} minutes" )
		
df.to_csv("Ten_Minutes_Data.csv")				
