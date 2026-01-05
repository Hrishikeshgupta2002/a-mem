from datetime import datetime
from typing import Optional, List, Dict
from pydantic import BaseModel, Field, field_validator
import uuid


class UserProfile(BaseModel):
    """Generic user profile for the memory agent"""
    user_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(description="User's full name")
    
    # Profile metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    profile_complete: bool = Field(default=True)
    
    def get_profile_summary(self) -> str:
        """Get a summary string for the user profile"""
        return f"Name: {self.name}"


class UserQuestion(BaseModel):
    """Schema for user questions to the agent"""
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = Field(description="ID of the user asking the question")
    content: str = Field(description="The actual question content")
    
    # Question metadata
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    question_type: Optional[str] = Field(default=None, description="Detected question type")
    
    @field_validator('content')
    @classmethod
    def validate_content(cls, v):
        if not v or len(v.strip()) < 3:
            raise ValueError("Question content must be at least 3 characters")
        return v.strip()


class AgentState(BaseModel):
    """State tracking for the agent conversation"""
    user_id: str
    current_session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    
    # Collection state
    has_user_profile: bool = Field(default=False)
    
    # Conversation tracking
    questions_asked: int = Field(default=0)
    last_interaction: datetime = Field(default_factory=datetime.utcnow)
    
    # Memory state
    total_notes: int = Field(default=0)
    last_note_id: Optional[str] = Field(default=None) 