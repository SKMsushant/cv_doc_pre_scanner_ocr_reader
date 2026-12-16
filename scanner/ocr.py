import re
import numpy as np
import cv2
from pydantic import BaseModel,Field
from typing import List,Tuple,Dict,Optional
from rapidfuzz import fuzz
from rapidocr_onnxruntime import RapidOCR
import os
import sys

from config.settings import settings


class IDVerificationResult(BaseModel):
    extracted_lines:list[str]=Field(defualt_factory=list)
    is_id_matched: bool
    extracted_id: Optional[str] = None
    claimed_id: str
    doc_type: str
    failure_reasons: list[str] = Field(default_factory=list)



class DocumentOCREngine:
    def __init__(self):
        self.ocr=RapidOCR()
        self.pan_num_regex=re.compile(r'^[A-Z]{5}[0-9]{4}[A-Z]$')
        self.aadhar_num_regex=re.compile(r'\b\d{4}\s?\d{4}\s?\d{4}\b')
        self.voter_epic_num_regex=re.compile(r'^[A-Z]{3}[0-9]{7}$')


    def extract_text(self,image:np.ndarray)->Tuple[List[str],float]:
        try:
            result,elapse=self.ocr(image)
            if result is None:
                return ([],0.0)
            lines=[item[1] for item in result]
            avg_conf=float(np.mean([item[2] for item in result]))
        except Exception as e:
            print(f"Error : {e}")
        else:    
            return (lines,round(avg_conf,4))
        


    def extract_id_number(self,lines:List[str],doc_type:str)->Optional[str]:
            id_number=None
            try:
                full_text=" ".join(lines)
            except Exception as e:
                print(f"Error : {e}")
            try:
                if doc_type=='pancard':
                    to_letter = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B'}
                    to_digit = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8'}
        
                    candidates=re.findall(r'\b[A-Z0-9]{10}\b',full_text.upper())

                    for cand in candidates:
                        part1="".join(to_letter.get(c,c) for c in cand[0:5])
                        part2="".join(to_digit.get(c,c) for c in cand[5:9])
                        part3=to_letter.get(cand[9],cand[9])

                        found_pan_num=part1+part2+part3
                        if re.match(self.pan_num_regex,found_pan_num):
                            id_number=found_pan_num
            
            
                if doc_type=='aadhaar':
                    to_digit = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8'}

                    candidates=re.findall(r'\b[A-Z0-9]{4}\s?[A-Z0-9]{4}\s?[A-Z0-9]{4}\b',full_text.upper())
                    for cand in candidates:
                        stripped=cand.replace(" ","")
                        digits_fixed="".join(to_digit.get(c,c) for c in stripped)
                        if re.match(self.aadhar_num_regex,digits_fixed):
                            id_number=f"{digits_fixed[:4]} {digits_fixed[4:8]} {digits_fixed[8:]}"


            except Exception as e:
                print(f"Error : {e}")
            else:
                return id_number
            return None

    def verify_id_number(self,extracted_id:Optional[str],claimed_id:str)->bool:
        try:
            if not extracted_id or not claimed_id:
                return False
            
            clean_extracted=extracted_id.replace(" ","").upper()
            clean_claimed=claimed_id.replace(" ","").upper()
            
        except Exception as e:
            print(f"Error : {e}")
        else:
            return clean_extracted==clean_claimed




    def verify_document_id(self,image:np.ndarray,doc_type:str,claimed_id:str)->IDVerificationResult:
        try:
            lines,_=self.extract_text(image)
            extracted_id=self.extract_id_number(lines,doc_type)
            claimed_id=claimed_id.upper()
            is_matched=self.verify_id_number(extracted_id,claimed_id)

            failure_reasons=[]
            if not extracted_id:
                failure_reasons.append(f"Could not detect a valid {doc_type.upper()} ID number on the document.")
            elif not is_matched:
                failure_reasons.append(f"Extracted ID '{extracted_id}' does not match claimed ID '{claimed_id}'.")
        except Exception as e:
            print(f"Error : {e}")
        else:
            return IDVerificationResult(
                            extracted_lines=lines,
                            is_id_matched=is_matched,
                            extracted_id=extracted_id,
                            claimed_id=claimed_id,
                            doc_type=doc_type,
                            failure_reasons=failure_reasons
                        )