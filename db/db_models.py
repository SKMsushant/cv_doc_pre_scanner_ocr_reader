from pydantic import BaseModel
from typing import List
from sqlalchemy import Column,Integer,String,Boolean,Float,Identity,ForeignKey
from sqlalchemy.sql.sqltypes import TIMESTAMP,DateTime,Date
from sqlalchemy import text
from sqlalchemy.orm import relationship,Mapped,mapped_column

from db.database import Base

class KYCVerificationLogs(Base):

    __tablename__='kyc_verification_logs'
    id:Mapped[int]=mapped_column(Identity(start=1,increment=1),primary_key=True)
    created_at=Column(DateTime(timezone=True),server_default=text('now()'),nullable=False)

    verification_id:Mapped[str]=mapped_column(String(36),unique=True,index=True,nullable=False)
    user_local_consent=Column(String(10),nullable=False)
    aadhaar_consent_id=Column(String(100))
    masked_aadhaar_number=Column(String(25))
    quality_passed=Column(Boolean)
    ela_tampered=Column(Boolean)
    liveness_passed=Column(Boolean)
    liveness_score=Column(Float)
    active_liveness_passed=Column(Boolean)
    frame_continuity_score=Column(Float)
    head_yaw_delta=Column(Float)
    face_match_passed=Column(Boolean)
    face_similarity_score=Column(Float)
    claimed_doc_type=Column(String(10),nullable=False)
    scanned_doc_type=Column(String(10))
    claimed_id_number=Column(String(25),nullable=False)
    scanned_id_number=Column(String(25))
    claimed_name=Column(String(100),nullable=False)
    fetched_name=Column(String(100))
    claimed_address=Column(String,nullable=False)
    fetched_address=Column(String)
    claimed_dob=Column(Date,nullable=False)
    fetched_dob=Column(Date)
    claimed_gender=Column(String(10),nullable=False)
    fetched_gender=Column(String(10))
    cci_identity_confirmed=Column(Boolean)
    cci_registered_name_match=Column(Boolean)
    cci_registered_dob_match=Column(Boolean)
    cci_registry_id_status=Column(String(20))
    
    final_status=Column(String(10))
    failure_reasons=Column(String)