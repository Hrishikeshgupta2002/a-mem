from datetime import datetime, date, time
from typing import Optional, List
from pydantic import BaseModel, Field, validator
import uuid


class BirthDetails(BaseModel):
    """Schema for user's birth information"""
    date_of_birth: date = Field(description="Date of birth (YYYY-MM-DD)")
    time_of_birth: Optional[time] = Field(description="Time of birth (HH:MM)", default=None)
    place_of_birth: str = Field(description="Place of birth (city, country)")
    
    # Additional derived fields
    is_time_known: bool = Field(default=True, description="Whether birth time is known")
    timezone: Optional[str] = Field(default=None, description="Timezone of birth place")
    
    @validator('time_of_birth')
    def validate_time(cls, v, values):
        if v is None:
            values['is_time_known'] = False
        return v
    
    def to_readable_string(self) -> str:
        """Convert to human-readable format for storage"""
        time_str = f" at {self.time_of_birth.strftime('%H:%M')}" if self.time_of_birth else " (time unknown)"
        return f"Born on {self.date_of_birth.strftime('%B %d, %Y')}{time_str} in {self.place_of_birth}"


class UserProfile(BaseModel):
    """Complete user profile for the astrology agent"""
    user_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(description="User's full name")
    birth_details: BirthDetails = Field(description="Complete birth information")
    
    # Profile metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    profile_complete: bool = Field(default=True)
    
    def get_profile_summary(self) -> str:
        """Get a summary string for the user profile"""
        return f"Name: {self.name}, {self.birth_details.to_readable_string()}"


class UserQuestion(BaseModel):
    """Schema for user questions to the astrology agent"""
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = Field(description="ID of the user asking the question")
    content: str = Field(description="The actual question content")
    
    # Question metadata
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    question_type: Optional[str] = Field(default=None, description="Detected question type")
    topics: List[str] = Field(default_factory=list, description="Detected topics in question")
    
    # Context flags
    refers_to_birth_chart: bool = Field(default=False)
    asks_about_timing: bool = Field(default=False)
    seeks_remedies: bool = Field(default=False)
    
    @validator('content')
    def validate_content(cls, v):
        if not v or len(v.strip()) < 3:
            raise ValueError("Question content must be at least 3 characters")
        return v.strip()


class AgentState(BaseModel):
    """State tracking for the astrology agent conversation"""
    user_id: str
    current_session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    
    # Collection state
    has_user_profile: bool = Field(default=False)
    awaiting_birth_details: bool = Field(default=True)
    
    # Conversation tracking
    questions_asked: int = Field(default=0)
    last_interaction: datetime = Field(default_factory=datetime.utcnow)
    
    # Memory state
    total_notes: int = Field(default=0)
    last_note_id: Optional[str] = Field(default=None) 