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


