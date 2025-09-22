from birdset.configs.datamodule_configs import DatasetConfig, LoadersConfig
from birdset.datamodule.components.transforms import BirdSetTransformsWrapper
from birdset.datamodule.birdset_datamodule import BirdSetDataModule
from datasets import load_from_disk
import numpy as np
import ast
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
def accumulate(rows):
        temp=[]
        for _,r in rows.iterrows():
            #print(type(r["detected_events"]))
            lst = ast.literal_eval(r["detected_events"])
            #print(type(lst))
#            r["detected_events"][0]=float(r["detected_events"][0])
#            r["detected_events"][1]=float(r["detected_events"][1])
#            print(r["detected_events"][0])
#            print(r["detected_events"])
            dettuple=tuple(lst)                
            temp.append(dettuple)
				   
	   
        temp = list(set(temp))
        temp = sorted(temp, key=lambda x: x[0])
        #print(temp)
        return temp

def accumulate2(rows):
        temp=[]
        for _,r in rows.iterrows():
            #print(type(r["detected_events"]))
            lst = r["detected_events"]
            #print(type(r["detected_events"]))
#            r["detected_events"][0]=float(r["detected_events"][0])
#            r["detected_events"][1]=float(r["detected_events"][1])
#            print(r["detected_events"][0])
#            print(r["detected_events"])
            dettuple=tuple(lst)                
            temp.append(dettuple)
                                   
           
        temp = list(set(temp))
        temp = sorted(temp, key=lambda x: x[0])
        #print(temp)
        return temp

def comp(a,b):
	last = b.index(a[-1])
	result = [x for x in b[:last] if x not in a]
	return result

import pandas as pd
df_ten=pd.read_csv("Ten_Minutes_Data.csv")				
df_base=pd.DataFrame(ds["train"])

df_ten_grouped=df_ten.groupby("filepath")
df_base_grouped=df_base.groupby("filepath")

for fp,rows in df_ten_grouped:
	temp_ten=accumulate(rows)
	temp_all=accumulate2(df_base_grouped.get_group(fp))
	print(comp(temp_ten,temp_all))

