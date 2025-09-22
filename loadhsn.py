from birdset.configs.datamodule_configs import DatasetConfig, LoadersConfig
from birdset.datamodule.components.transforms import BirdSetTransformsWrapper
from birdset.datamodule.birdset_datamodule import BirdSetDataModule
from datasets import load_from_disk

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
print(ds["train"][0])
def has_overlap(intervals):
    # sort intervals by start
    intervals = sorted(intervals, key=lambda x: x[0])
    
    for i in range(1, len(intervals)):
        # check if current interval starts before previous one ends
        if intervals[i][0] <= intervals[i-1][1]:
            return True
    return False

import pandas as pd

df = pd.DataFrame(ds["train"])

# convert array to tuple (hashable)
#df["events_key"] = df["detected_events"].apply(lambda x: tuple(x))

#bad_idx = []
#for (fp, ev), rows in df.groupby(["filepath", "events_key"]):
#    if rows["labels"].nunique() > 1:
#        bad_idx.extend(rows.index.tolist())

#print("Total conflicting rows:", len(bad_idx))
#print("Indices:", bad_idx)

for fp,rows in df.groupby("filepath"):
	temp=[]
	for _,r in rows.iterrows():
		
		temp.append(r["detected_events"])
	res=has_overlap(temp)
	if res:
		print("Has overlap")
	else:
		print("No overlap")	







#print(ds["train"][1])
#import numpy as np

#labels = np.array(ds["train"]["labels"])   # shape: (num_examples,)
#counts = np.bincount(labels)

#for i, c in enumerate(counts):
#    print(f"Label {i}: {c} examples")

#from collections import defaultdict

#groups = defaultdict(list)

#for i, fp in enumerate(ds["train"]["filepath"]):
#    groups[fp].append(i)

#for fp, idxs in groups.items():
#    if len(idxs) > 1:
#        print(fp, idxs)

#import numpy as np

# pick the label index you want to count
#target_label = 1   # e.g. the second label

#indices = [i for i, lab in enumerate(ds["train"]["labels"]) if lab[target_label] == 1]
#print("Total:", len(indices))
#print("Indices:", indices)

#import numpy as np

#labels = np.array(ds["train"]["labels"])   # shape: (num_examples, num_classes)
#counts = labels.sum(axis=0)

#for i, c in enumerate(counts):
#    print(f"Label {i}: {c} examples")
#import numpy as np

#labels = np.array(ds["train"]["labels"])

# find indices where sum of one-hot vector > 1
#multi_indices = np.where(labels.sum(axis=1) > 1)[0]

#print("Total multi-label samples:", len(multi_indices))
#print("Indices:", multi_indices.tolist())

