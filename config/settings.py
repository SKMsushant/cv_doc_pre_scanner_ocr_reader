from pydantic_settings import BaseSettings,SettingsConfigDict
from pathlib import Path




class AppSettings(BaseSettings):

    model_config=SettingsConfigDict(env_file='.env',extra='ignore')

    BASEDIR:Path=Path(__file__).resolve().parent.parent
    DATADIR:Path=BASEDIR/'data'

    #Format & Resolution Gate
    MAX_FILE_SIZE_BYTES:int=5*1024*1024
    ALLOWED_EXTENSIONS:tuple[str,...]=('.jpg','.jpeg','.png')
    MIN_WIDTH_PX:int=600
    MIN_HEIGHT_PX:int=400

    #Quality & Classifier
    OCR_MAX_WIDTH_PX:int=1024
    CLASSIFIER_IMG_SIZE:tuple[int,...]=(224,224)
    BLUR_THRESHOLD:float=100.0
    GLARE_THRESHOLD:float=240.0
    DOC_CONFIDENCE_THRESHOLD:float=.80

    #OCR Matching
    FUZZY_MATCH_THRESHOLD:int= 80



settings=AppSettings()