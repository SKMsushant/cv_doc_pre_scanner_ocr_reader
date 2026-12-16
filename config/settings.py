from pydantic_settings import BaseSettings,SettingsConfigDict
from pathlib import Path




class AppSettings(BaseSettings):

    model_config=SettingsConfigDict(env_file=Path(__file__).resolve().parent.parent/'.env',env_file_encoding='utf-8',extra='ignore')

    BASEDIR:Path=Path(__file__).resolve().parent.parent
    DATADIR:Path=BASEDIR/'data'

    #Format & Resolution Gate
    MAX_FILE_SIZE_BYTES:int=5*1024*1024
    ALLOWED_EXTENSIONS:tuple[str,...]=('.jpg','.jpeg','.png')
    MIN_DIM_PX:int=350
    MAX_DIM_PX:int=500

    #Quality & Classifier
    OCR_MAX_WIDTH_PX:int=1024
    CLASSIFIER_IMG_SIZE:tuple[int,...]=(224,224)
    BLUR_THRESHOLD:float=100.0
    GLARE_THRESHOLD:float=0.08
    DOC_CONFIDENCE_THRESHOLD:float=.80
    BRIGHTNESS_MIN: float = 45.0          
    BRIGHTNESS_MAX: float = 240.0

    #OCR Matching
    FUZZY_MATCH_THRESHOLD:int= 80

    #Tampering thresholds
    ELA_JPEG_QUALITY: int = 92
    ELA_SCALE: float = 17.5
    #ELA_DISCREPANCY_THRESHOLD: float = 6.2 #(calibrated: clean scans hover around 1.5–3.0, while crude pasted patches spike above 4.5)
    #NOISE_INCONSISTENCY_THRESHOLD: float = 0.65
    #ELA_V_CLEAN:float=4.5
    #ELA_V_TAMPERED:float=7.2
    #NOISE_INC_V_CLEAN:float=0.35
    #NOISE_INC_V_TAMPERED:float=0.65
    # In config/settings.py
    DOC_ELA_PROFILES: dict[str, dict[str, float]] = {
        "aadhaar": {
            "v_clean": 4.5,
            "v_tampered": 7.5,
            "threshold": 6.2,     # Clean is 4.9, Forged was 8.1 - 10.5
        },
        "voter_id": {
            "v_clean": 2.8,
            "v_tampered": 4.8,
            "threshold": 3.8,     # Clean was 3.0, Forged was 4.58
        },
        "pancard": {
            "v_clean": 6.5,
            "v_tampered": 9.5,
            "threshold": 8.0,     # Clean is 7.0 due to hologram/QR
        }
    }
    #User Image Verification thresholds
    FACE_MATCH_THRESHOLD:float=0.70
    FACE_DETECTION_THRESHOLD:float=0.85
    ADDRESS_MATCH_THRESHOLD:float=78

    
    #DB settings
    DB_HOSTNAME:str
    DB_USERNAME:str
    DB_PASSWORD:str
    DB_PORT:str
    DB_NAME:str
    SECRET_KEY:str
    ALGORITHM:str
    ACCESS_TOKEN_EXPIRE_MINUTES:int
    TEMP_TOKEN_EXPIRE_MINUTES:int

    #verification_system Mode
    KYC_MODE:str='mock'

    #URLS
    DIGILOCKER_BASE_URL:str
    DIGILOCKER_SESSION_PAYLOAD_ENTITY:str
    REDIS_URL:str
    REDIRECT_URL:str
    PAN_REQUEST_ENTITY:str

    #SANDBOX
    API_KEY:str
    API_SECRET_KEY:str


settings=AppSettings()