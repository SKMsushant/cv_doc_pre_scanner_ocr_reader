import numpy as np
import cv2
from pydantic import BaseModel,Field
from typing import Optional

from config.settings import settings

### ERROR Level Analysis
class TamperingMetrics(BaseModel):
    ela_mean:float
    ela_std:float
    ela_discrepency_ratio:float
    #noise_inconsistency_score:float


class Tamperingresult(BaseModel):
    is_tampered:bool
    tampering_score:float
    anomalies:list[str]
    metrics:TamperingMetrics






def calculate_subscore(metric_value:float,value_clean,value_tampered)->float:
    subscore=np.clip((metric_value-value_clean)/(value_tampered-value_clean),0.0,1.0)
    return subscore


def compute_ela_image(image:np.ndarray,quality:int=92,scale:float=17.5)->np.ndarray:
    success,compressed_image=cv2.imencode('.jpg',image,[int(cv2.IMWRITE_JPEG_QUALITY),quality])
    decode_image=cv2.imdecode(compressed_image,cv2.IMREAD_COLOR)
    diff=cv2.absdiff(image,decode_image)
    ela_image=np.clip(diff.astype(np.float32)*scale,0,255).astype(np.uint8)

    return ela_image

def calculate_ela_discrepency(ela_image:np.ndarray,grid_rows:int=8,grid_cols:int=8)->tuple[float,float,float]:
    gray_image=cv2.cvtColor(ela_image,cv2.COLOR_RGB2GRAY)
    global_mean=np.mean(gray_image)
    global_std=np.std(gray_image)    
    blocks=[block for rows in np.array_split(gray_image,grid_rows,axis=0) for block in np.array_split(rows,grid_cols,axis=1)]
    active_blocks=[b for b in blocks if np.std(b)>3.0]
    if len(active_blocks)==0:
        active_blocks=blocks
    
    max_block_mean=max([np.mean(b) for b in active_blocks])
    discrepency_ratio=max_block_mean/(global_mean+(10**(-5)))   
    return (float(global_mean),float(global_std),float(discrepency_ratio))


### Noise Level Consistency

#def calculate_noise_inconsistency(image:np.ndarray,grid_rows:int=8,grid_cols:int=8)->float:
#    gray_image=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
#    median_blur_image=cv2.medianBlur(gray_image,ksize=3)
#    noise_residual_image=cv2.absdiff(gray_image,median_blur_image)
#    residual_blocks=[block for rows in np.array_split(noise_residual_image,grid_rows,axis=0) for block in np.array_split(rows,grid_cols,axis=1)]
#    active_blocks=[b for b in residual_blocks if np.std(b)>3.0]
#    if len(active_blocks)==0:
#        active_blocks=residual_blocks
#    block_stds=[np.std(b) for b in residual_blocks]
#    coefficient_of_variation=np.std(block_stds)/(np.mean(block_stds)+1e-05)
#    return coefficient_of_variation


### Orchestrator
def evaluate_tampering(image:np.ndarray,doc_type:str='aadhaar')->Tamperingresult:
    profile=settings.DOC_ELA_PROFILES.get(doc_type.lower(),settings.DOC_ELA_PROFILES['aadhaar'])
    ela_image=compute_ela_image(image)
    ela_discrepency=calculate_ela_discrepency(ela_image)
    ##noise_inconsistency=calculate_noise_inconsistency(image)

    metrics=TamperingMetrics(
        ela_mean=ela_discrepency[0],
        ela_std=ela_discrepency[1],
        ela_discrepency_ratio=ela_discrepency[2],
        #noise_inconsistency_score=noise_inconsistency
    )

    anomalies=[]

    if ela_discrepency[2]>settings.ELA_DISCREPANCY_THRESHOLD:
        anomalies.append(f"Localized compression anomaly detected: peak region has {ela_discrepency[2]}x higher error rate than document baseline (possible cut-and-paste tampering")
    #if noise_inconsistency>settings.NOISE_INCONSISTENCY_THRESHOLD:
    #    anomalies.append(f"Sensor noise variance is non-uniform across document surface (possible synthetic or foreign element inserted)")

    ela_subscore=calculate_subscore(ela_discrepency[2],profile['v_clean'],profile['v_tampered'])
    tampering_score=ela_subscore
    is_tampered=ela_discrepency[2]>profile['threshold']

    return Tamperingresult(
        is_tampered=is_tampered,
        tampering_score=tampering_score,
        anomalies=anomalies,
        metrics=metrics
    )