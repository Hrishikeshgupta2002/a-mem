"""
User State Register for Hybrid Memory System.

This module provides an explicit, always-on User State Register that persists
critical facts (constraints, preferences, identifiers, profile_facts) across sessions.

Key properties:
- Deterministic (no embeddings)
- Bounded size
- Serializable (JSON)
- Persists across sessions
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, Set, List, Any, Optional

from langchain_ollama import ChatOllama
from config import Config

logger = logging.getLogger(__name__)

# Directory for persisting user states
USER_STATE_DIR = os.path.join(os.path.dirname(__file__), "..", "user_states")


@dataclass
class UserState:
    """
    Explicit, bounded User State Register.
    
    - constraints: Hard rules the user has set (e.g., "vegan", "no alcohol")
    - preferences: Soft preferences (e.g., "space-themed", "dark mode")
    - identifiers: Named entities (e.g., {"project_name": "Falcon", "nickname": "Ace"})
    - profile_facts: Key facts about the user (e.g., {"location": "Chicago", "allergy": "peanuts"})
    """
    user_id: str
    constraints: Set[str] = field(default_factory=set)
    preferences: Set[str] = field(default_factory=set)
    identifiers: Dict[str, str] = field(default_factory=dict)
    profile_facts: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return {
            "user_id": self.user_id,
            "constraints": list(self.constraints),
            "preferences": list(self.preferences),
            "identifiers": self.identifiers,
            "profile_facts": self.profile_facts,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserState":
        """Deserialize from dict."""
        return cls(
            user_id=data["user_id"],
            constraints=set(data.get("constraints", [])),
            preferences=set(data.get("preferences", [])),
            identifiers=data.get("identifiers", {}),
            profile_facts=data.get("profile_facts", {}),
        )
    
    def to_context_string(self) -> str:
        """Format UserState for LLM context injection."""
        parts = ["USER STATE (ALWAYS ACTIVE):"]
        
        if self.constraints:
            parts.append(f"  Constraints: {', '.join(sorted(self.constraints))}")
        if self.preferences:
            parts.append(f"  Preferences: {', '.join(sorted(self.preferences))}")
        if self.identifiers:
            id_str = ", ".join(f"{k}={v}" for k, v in self.identifiers.items())
            parts.append(f"  Identifiers: {id_str}")
        if self.profile_facts:
            facts_str = ", ".join(f"{k}={v}" for k, v in self.profile_facts.items())
            parts.append(f"  Profile: {facts_str}")
        
        if len(parts) == 1:
            parts.append("  (No explicit state set yet)")
        
        return "\n".join(parts)
    
    def is_empty(self) -> bool:
        """Check if state has any data."""
        return (
            not self.constraints and
            not self.preferences and
            not self.identifiers and
            not self.profile_facts
        )


class UserStateManager:
    """
    Manages persistence and retrieval of UserState objects.
    """
    
    def __init__(self, persist_dir: Optional[str] = None):
        self.persist_dir = persist_dir or USER_STATE_DIR
        os.makedirs(self.persist_dir, exist_ok=True)
        self._cache: Dict[str, UserState] = {}
        logger.info(f"UserStateManager initialized with persist_dir: {self.persist_dir}")
    
    def _get_state_path(self, user_id: str) -> str:
        """Get file path for a user's state."""
        safe_id = re.sub(r'[^\w\-]', '_', user_id)
        return os.path.join(self.persist_dir, f"{safe_id}.json")
    
    def get_state(self, user_id: str) -> UserState:
        """Get or create UserState for a user."""
        if user_id in self._cache:
            return self._cache[user_id]
        
        state_path = self._get_state_path(user_id)
        if os.path.exists(state_path):
            try:
                with open(state_path, "r") as f:
                    data = json.load(f)
                state = UserState.from_dict(data)
                logger.info(f"Loaded UserState for {user_id}")
            except Exception as e:
                logger.error(f"Failed to load UserState for {user_id}: {e}")
                state = UserState(user_id=user_id)
        else:
            state = UserState(user_id=user_id)
        
        self._cache[user_id] = state
        return state
    
    def save_state(self, state: UserState) -> None:
        """Persist UserState to disk."""
        state_path = self._get_state_path(state.user_id)
        try:
            with open(state_path, "w") as f:
                json.dump(state.to_dict(), f, indent=2)
            logger.info(f"Saved UserState for {state.user_id}")
        except Exception as e:
            logger.error(f"Failed to save UserState for {state.user_id}: {e}")
    
    def update_state(
        self,
        user_id: str,
        constraints: Optional[Set[str]] = None,
        preferences: Optional[Set[str]] = None,
        identifiers: Optional[Dict[str, str]] = None,
        profile_facts: Optional[Dict[str, str]] = None,
    ) -> UserState:
        """Update UserState with new values (additive)."""
        state = self.get_state(user_id)
        
        if constraints:
            state.constraints.update(constraints)
        if preferences:
            state.preferences.update(preferences)
        if identifiers:
            state.identifiers.update(identifiers)
        if profile_facts:
            state.profile_facts.update(profile_facts)
        
        self.save_state(state)
        return state


@dataclass
class StateUpdate:
    """Represents a single update to UserState."""
    category: str  # "constraint", "preference", "identifier", "profile_fact"
    key: Optional[str]  # For identifiers and profile_facts
    value: str
    
    def __repr__(self) -> str:
        if self.key:
            return f"{self.category}: {self.key}={self.value}"
        return f"{self.category}: {self.value}"


class UserStateExtractor:
    """
    Extracts explicit state updates from user input.
    Uses LLM-assisted extraction with strict schema.
    """
    
    def __init__(self):
        self.llm = ChatOllama(
            model=Config.GEMINI_MODEL,
            temperature=0.0  # Deterministic
        )
        logger.info("UserStateExtractor initialized")
    
    def extract_updates(self, user_input: str) -> List[StateUpdate]:
        """
        Extract explicit state updates from user input.
        Only extracts when the user makes an explicit statement.
        """
        prompt = f"""
You are a strict fact extractor. Analyze the user's message and extract ONLY explicit statements about:
1. Constraints (hard rules like dietary restrictions, allergies, budgets)
2. Preferences (soft preferences like themes, styles)
3. Identifiers (names, codenames, project names)
4. Profile facts (location, occupation, personal details)

User message: "{user_input}"

Return a JSON array of updates. Each update has:
- "category": one of "constraint", "preference", "identifier", "profile_fact"
- "key": only for identifiers and profile_facts (e.g., "location", "project_name")
- "value": the extracted value

RULES:
- ONLY extract explicit statements, not implications
- Do NOT infer or hallucinate
- If nothing explicit, return empty array []
- Keep values concise (1-3 words)

Examples:
- "I am vegan" → [{{"category": "constraint", "key": null, "value": "vegan"}}]
- "I live in Chicago" → [{{"category": "profile_fact", "key": "location", "value": "Chicago"}}]
- "Call me Falcon" → [{{"category": "identifier", "key": "nickname", "value": "Falcon"}}]
- "I prefer dark themes" → [{{"category": "preference", "key": null, "value": "dark themes"}}]
- "What's the weather?" → []

Return ONLY the JSON array, no other text.
"""
        try:
            response = self.llm.invoke(prompt)
            response_text = response.content.strip()
            
            # Extract JSON from response
            json_match = re.search(r'\[.*\]', response_text, re.DOTALL)
            if not json_match:
                return []
            
            updates_data = json.loads(json_match.group())
            updates = []
            
            for item in updates_data:
                update = StateUpdate(
                    category=item.get("category", ""),
                    key=item.get("key"),
                    value=item.get("value", ""),
                )
                if update.category and update.value:
                    updates.append(update)
            
            if updates:
                logger.info(f"Extracted state updates: {updates}")
            
            return updates
            
        except Exception as e:
            logger.error(f"Failed to extract state updates: {e}")
            return []
    
    def apply_updates(self, state_manager: UserStateManager, user_id: str, updates: List[StateUpdate]) -> UserState:
        """Apply extracted updates to UserState."""
        if not updates:
            return state_manager.get_state(user_id)
        
        constraints = set()
        preferences = set()
        identifiers = {}
        profile_facts = {}
        
        for update in updates:
            if update.category == "constraint":
                constraints.add(update.value.lower())
            elif update.category == "preference":
                preferences.add(update.value.lower())
            elif update.category == "identifier" and update.key:
                identifiers[update.key] = update.value
            elif update.category == "profile_fact" and update.key:
                profile_facts[update.key] = update.value
        
        return state_manager.update_state(
            user_id=user_id,
            constraints=constraints or None,
            preferences=preferences or None,
            identifiers=identifiers or None,
            profile_facts=profile_facts or None,
        )


def detect_conflicts(user_input: str, state: UserState) -> List[str]:
    """
    Deterministic conflict detection.
    Checks user input against UserState constraints.
    
    Returns list of detected conflicts.
    """
    conflicts = []
    input_lower = user_input.lower()
    
    # Define conflict rules
    CONFLICT_RULES = {
        "vegan": ["steak", "beef", "pork", "chicken", "fish", "meat", "bacon", "sausage", "lamb"],
        "vegetarian": ["steak", "beef", "pork", "chicken", "fish", "meat", "bacon", "sausage", "lamb"],
        "no alcohol": ["wine", "beer", "vodka", "whiskey", "cocktail", "alcohol"],
        "peanut allergy": ["peanut", "peanuts", "groundnut"],
        "nut allergy": ["peanut", "almond", "walnut", "cashew", "hazelnut", "nut"],
        "gluten free": ["bread", "pasta", "wheat", "flour", "gluten"],
    }
    
    for constraint in state.constraints:
        constraint_lower = constraint.lower()
        
        # Check direct conflict rules
        if constraint_lower in CONFLICT_RULES:
            for trigger in CONFLICT_RULES[constraint_lower]:
                if trigger in input_lower:
                    conflict = f"CONFLICT: '{trigger}' violates constraint '{constraint}'"
                    conflicts.append(conflict)
                    logger.warning(conflict)
        
        # Check profile facts for allergy conflicts
        for key, value in state.profile_facts.items():
            if "allergy" in key.lower():
                allergen = value.lower()
                if allergen in input_lower:
                    conflict = f"CONFLICT: '{allergen}' mentioned but user has {key}={value}"
                    conflicts.append(conflict)
                    logger.warning(conflict)
    
    return conflicts
