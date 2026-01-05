import logging
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass

from memory import MemoryManager, MemorySearchResult
# Note: knowledge module not available - making optional
try:
    from knowledge import VedicKnowledgeBase, KnowledgeSearchResult
except ImportError:
    VedicKnowledgeBase = None
    KnowledgeSearchResult = None
from config import Config

logger = logging.getLogger(__name__)


@dataclass
class DualSearchResult:
    """Combined result from both knowledge base and memory search"""
    knowledge_results: List[Any]  # List[KnowledgeSearchResult] if knowledge module available
    memory_results: List[MemorySearchResult]
    combined_context: str
    search_strategy: str


class DualRetrieval:
    """
    Dual retrieval system that searches both textbook knowledge and user memory.
    Combines results intelligently based on query type and available context.
    """
    
    def __init__(
        self,
        memory_manager: MemoryManager,
        knowledge_base: Optional[Any] = None  # VedicKnowledgeBase if available
    ):
        self.memory_manager = memory_manager
        self.knowledge_base = knowledge_base
        
        logger.info("DualRetrieval system initialized" + (" (memory-only)" if knowledge_base is None else ""))
    
    def search(
        self,
        query: str,
        user_id: str,
        knowledge_limit: Optional[int] = None,
        memory_limit: Optional[int] = None,
        search_strategy: str = "balanced"
    ) -> DualSearchResult:
        """
        Search both knowledge base and memory with intelligent strategy selection.
        
        Args:
            query: User query
            user_id: User identifier for memory search
            knowledge_limit: Max knowledge results
            memory_limit: Max memory results
            search_strategy: "knowledge_heavy", "memory_heavy", "balanced", "adaptive"
            
        Returns:
            DualSearchResult with combined results and context
        """
        try:
            # Determine search parameters based on strategy
            k_limit, m_limit, strategy_used = self._determine_limits(
                query, search_strategy, knowledge_limit, memory_limit
            )
            
            logger.info(f"Using {strategy_used} strategy: knowledge={k_limit}, memory={m_limit}")
            
            # Search knowledge base
            knowledge_results = []
            if k_limit > 0 and self.knowledge_base.is_initialized():
                knowledge_results = self.knowledge_base.search_knowledge(
                    query=query,
                    limit=k_limit,
                    topic_filter=self._extract_topic_filter(query)
                )
            
            # Search user memory
            memory_results = []
            if m_limit > 0:
                memory_results = self.memory_manager.retrieve_memories(
                    query=query,
                    user_id=user_id,
                    limit=m_limit
                )
            
            # Combine results into context
            combined_context = self._create_combined_context(
                knowledge_results, memory_results, query
            )
            
            result = DualSearchResult(
                knowledge_results=knowledge_results,
                memory_results=memory_results,
                combined_context=combined_context,
                search_strategy=strategy_used
            )
            
            logger.info(f"Dual search completed: {len(knowledge_results)} knowledge + {len(memory_results)} memory results")
            
            return result
            
        except Exception as e:
            logger.error(f"Error in dual search: {e}")
            return DualSearchResult(
                knowledge_results=[],
                memory_results=[],
                combined_context="",
                search_strategy="error"
            )
    
    def _determine_limits(
        self,
        query: str,
        strategy: str,
        knowledge_limit: Optional[int],
        memory_limit: Optional[int]
    ) -> Tuple[int, int, str]:
        """Determine search limits based on strategy and query analysis"""
        
        # Default limits
        default_k = knowledge_limit or Config.MAX_KNOWLEDGE_RETRIEVAL
        default_m = memory_limit or Config.MAX_MEMORY_RETRIEVAL
        
        query_lower = query.lower()
        
        if strategy == "adaptive":
            # Analyze query to determine best strategy
            if any(term in query_lower for term in [
                "what is", "explain", "definition", "meaning", "concept",
                "how does", "theory", "principle", "rule", "traditional"
            ]):
                # Knowledge-heavy for conceptual questions
                return default_k, max(1, default_m // 2), "adaptive_knowledge_heavy"
            
            elif any(term in query_lower for term in [
                "my", "i am", "i have", "previously", "remember", "last time",
                "we discussed", "you mentioned", "continue", "follow up"
            ]):
                # Memory-heavy for personal questions
                return max(2, default_k // 2), default_m, "adaptive_memory_heavy"
            
            else:
                # Balanced for general questions
                return default_k, default_m, "adaptive_balanced"
        
        elif strategy == "knowledge_heavy":
            return default_k, max(1, default_m // 3), "knowledge_heavy"
        
        elif strategy == "memory_heavy":
            return max(2, default_k // 3), default_m, "memory_heavy"
        
        else:  # balanced
            return default_k, default_m, "balanced"
    
    def _extract_topic_filter(self, query: str) -> Optional[List[str]]:
        """Extract topic filters from query for knowledge base search"""
        query_lower = query.lower()
        
        # Map query terms to knowledge base topics
        topic_mapping = {
            "houses": ["house", "bhava", "1st house", "2nd house", "ascendant"],
            "planets": ["sun", "moon", "mars", "mercury", "jupiter", "venus", "saturn", "rahu", "ketu"],
            "signs": ["aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpio", "sagittarius", "capricorn", "aquarius", "pisces"],
            "nakshatras": ["nakshatra", "constellation", "star"],
            "yogas": ["yoga", "raja yoga", "dhana yoga"],
            "dashas": ["dasha", "mahadasha", "period"],
            "transits": ["transit", "gochar", "current"],
            "remedies": ["remedy", "mantra", "gemstone", "donation"],
            "timing": ["muhurta", "timing", "when", "best time"]
        }
        
        detected_topics = []
        for topic, keywords in topic_mapping.items():
            if any(keyword in query_lower for keyword in keywords):
                detected_topics.append(topic)
        
        return detected_topics if detected_topics else None
    
    def _create_combined_context(
        self,
        knowledge_results: List[KnowledgeSearchResult],
        memory_results: List[MemorySearchResult],
        query: str
    ) -> str:
        """Create combined context from both knowledge and memory results"""
        
        context_parts = []
        
        # Add knowledge base context
        if knowledge_results:
            context_parts.append("VEDIC ASTROLOGY KNOWLEDGE:")
            for i, result in enumerate(knowledge_results, 1):
                chunk = result.chunk
                source_info = f"(Page {chunk.metadata.page_number})" if chunk.metadata.page_number else ""
                topics_info = f"Topics: {', '.join(chunk.metadata.topics[:3])}" if chunk.metadata.topics else ""
                
                context_parts.append(
                    f"\n{i}. {chunk.content[:500]}..." + 
                    (f" {source_info}" if source_info else "") +
                    (f" [{topics_info}]" if topics_info else "")
                )
        
        # Add memory context
        if memory_results:
            context_parts.append("\n\nUSER'S PREVIOUS CONTEXT:")
            for i, result in enumerate(memory_results, 1):
                memory = result.memory
                context_parts.append(
                    f"\n{i}. Previous interaction: {memory.content}\n"
                    f"   Context: {memory.metadata.contextual_summary}\n"
                    f"   Date: {memory.timestamp.strftime('%Y-%m-%d')}"
                )
        
        # Add search summary
        if knowledge_results or memory_results:
            context_parts.append(f"\n\nSEARCH SUMMARY:")
            context_parts.append(f"Found {len(knowledge_results)} textbook references and {len(memory_results)} previous interactions relevant to: '{query}'")
        
        return "\n".join(context_parts)
    
    def get_search_statistics(self) -> Dict[str, Any]:
        """Get statistics about the dual retrieval system"""
        try:
            knowledge_stats = self.knowledge_base.get_knowledge_stats()
            
            # Get memory statistics (this would need to be added to MemoryManager)
            memory_stats = {
                "status": "available",
                "collections": ["user_memories"]
            }
            
            return {
                "knowledge_base": knowledge_stats,
                "memory_system": memory_stats,
                "search_capabilities": {
                    "strategies": ["balanced", "knowledge_heavy", "memory_heavy", "adaptive"],
                    "max_knowledge_retrieval": Config.MAX_KNOWLEDGE_RETRIEVAL,
                    "max_memory_retrieval": Config.MAX_MEMORY_RETRIEVAL
                }
            }
            
        except Exception as e:
            logger.error(f"Error getting search statistics: {e}")
            return {"error": str(e)} 