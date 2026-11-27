from pydantic import BaseModel,Field
from typing import Optional,List,Dict,Tuple
import tensorflow as tf
import tensorboard
from pathlib import Path
import numpy as np
import json
import cv2
from ai_edge_litert.interpreter import Interpreter


from config.settings import settings

base_models_dir=settings.BASEDIR/'models'

class Classificationresult(BaseModel):
    predicted_doc:str
    confidence_score:float
    is_confident:bool

class Doc_classifier:
    def __init__(self,model_path:Optional[Path]=None,labels_path:Optional[Path]=None):
        self.label_path=labels_path if  labels_path is not None else (base_models_dir/'labels'/'class_labels.json')
        self.model_path=model_path if model_path is not None else (base_models_dir/'tf_model'/'doc_classifier.tflite')
        if not self.label_path.exists():
            raise FileNotFoundError(f"Class labels not found at {self.label_path}"
                                    "Did you run models_training_testing/classifier_train.py first?")
        if not self.model_path.exists():
            raise FileNotFoundError(f"TFLite model not found at {self.model_path}"
                                    "Did you run models_training_testing/classifier_train.py first?")

        with open(self.label_path,'r') as f:
            raw_labels=json.load(f)
            self.class_labels:Dict[int,str]={int(k):v for k,v in raw_labels.items()}

        self.interpreter=Interpreter(model_path=str(self.model_path))
        self.interpreter.allocate_tensors()

        self.input_details=self.interpreter.get_input_details()
        self.output_details=self.interpreter.get_output_details()

        self.input_index=self.input_details[0]['index']
        self.output_index=self.output_details[0]['index']

        self.input_height=self.input_details[0]['shape'][1]
        self.input_width=self.input_details[0]['shape'][2]






    def preprocess_image(self,image:np.ndarray):

        if len(image.shape)==2:
            image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        elif image.shape[2]==4:
            image=cv2.cvtColor(image,cv2.COLOR_BGRA2BGR)

        rgb_image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

        resized_image=cv2.resize(rgb_image,(self.input_width,self.input_height),interpolation=cv2.INTER_AREA)

        input_tensor=np.expand_dims(resized_image.astype(np.float32),axis=0)
        return input_tensor

    def predict(self,image:np.ndarray):

        input_data=self.preprocess_image(image)
        
        self.interpreter.set_tensor(self.input_index,input_data)
        self.interpreter.invoke()

        raw_probs=self.interpreter.get_tensor(self.output_index)[0]

        prob_dict:Dict[str,float]={self.class_labels[i]:round(float(prob),4) for i,prob in enumerate(raw_probs)}

        best_class_idx=int(np.argmax(raw_probs))
        best_confidence=round(float(raw_probs[best_class_idx]),4)
        predicted_doc=self.class_labels.get(best_class_idx,'unknown')

        is_confident=bool(best_confidence>=settings.DOC_CONFIDENCE_THRESHOLD)

        return Classificationresult(
            predicted_doc=predicted_doc,
            confidence_score=best_confidence,
            is_confident=is_confident
        )