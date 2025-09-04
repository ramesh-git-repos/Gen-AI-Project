import os
import json
import logging
from datetime import datetime
from typing import List, Dict, Optional

class ConversationMemory:
    """
    Manages conversation history for QnA sessions using JSON file storage
    Maintains exactly 2 conversation turns for context continuity
    """
    
    def __init__(self, memory_folder: str = "memory", memory_file: str = "conversation_history.json", max_conversations: int = 2):
        """
        Initialize conversation memory
        
        Args:
            memory_folder: Folder name to store memory files
            memory_file: JSON file name for conversation history
            max_conversations: Maximum number of conversations to keep (default: 2)
        """
        self.logger = logging.getLogger("com.genai.conversationMemory")
        self.memory_folder = memory_folder
        self.memory_file = memory_file
        self.max_conversations = max_conversations
        self.max_file_size_mb = 1  # Maximum file size before cleanup
        
        # Build full path to memory file
        self.memory_file_path = os.path.join(self.memory_folder, self.memory_file)
        
        # Initialize memory folder and file
        self._initialize_memory_storage()
        
        self.logger.info(f"ConversationMemory initialized - File: {self.memory_file_path}, Max conversations: {max_conversations}")
    
    def _initialize_memory_storage(self):
        """
        Initialize memory folder and JSON file if they don't exist
        """
        try:
            # Create memory folder if it doesn't exist
            if not os.path.exists(self.memory_folder):
                os.makedirs(self.memory_folder)
                self.logger.info(f"Created memory folder: {self.memory_folder}")
            
            # Create empty JSON file if it doesn't exist
            if not os.path.exists(self.memory_file_path):
                self._create_empty_conversation_file()
                self.logger.info(f"Created new conversation history file: {self.memory_file_path}")
                
        except Exception as e:
            self.logger.error(f"Error initializing memory storage: {str(e)}")
    
    def _create_empty_conversation_file(self):
        """
        Create an empty conversation history JSON file
        """
        try:
            empty_data = {"conversations": []}
            with open(self.memory_file_path, 'w', encoding='utf-8') as f:
                json.dump(empty_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self.logger.error(f"Error creating empty conversation file: {str(e)}")
            raise
    
    def _check_file_size(self):
        """
        Check if memory file exceeds size limit and cleanup if needed
        """
        try:
            if os.path.exists(self.memory_file_path):
                file_size_mb = os.path.getsize(self.memory_file_path) / (1024 * 1024)
                if file_size_mb > self.max_file_size_mb:
                    self.logger.warning(f"Memory file size ({file_size_mb:.2f}MB) exceeds limit ({self.max_file_size_mb}MB). Performing cleanup.")
                    # Load conversations and keep only the last max_conversations
                    conversations = self._load_conversations_from_file()
                    conversations = conversations[-self.max_conversations:] if len(conversations) > self.max_conversations else conversations
                    self._save_conversations_to_file(conversations)
                    self.logger.info("Memory file cleanup completed")
        except Exception as e:
            self.logger.error(f"Error checking file size: {str(e)}")
    
    def _load_conversations_from_file(self) -> List[Dict]:
        """
        Load conversations from JSON file
        
        Returns:
            List of conversation dictionaries
        """
        try:
            if not os.path.exists(self.memory_file_path):
                self.logger.info("Conversation history file does not exist. Returning empty history.")
                return []
            
            with open(self.memory_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                conversations = data.get("conversations", [])
                self.logger.info(f"Loaded {len(conversations)} conversations from memory file")
                return conversations
                
        except json.JSONDecodeError as e:
            self.logger.error(f"JSON decode error in conversation file. Creating new file: {str(e)}")
            self._create_empty_conversation_file()
            return []
        except Exception as e:
            self.logger.error(f"Error loading conversations from file: {str(e)}")
            return []
    
    def _save_conversations_to_file(self, conversations: List[Dict]):
        """
        Save conversations to JSON file
        
        Args:
            conversations: List of conversation dictionaries to save
        """
        try:
            # Ensure we only keep the maximum allowed conversations
            if len(conversations) > self.max_conversations:
                conversations = conversations[-self.max_conversations:]
            
            data = {"conversations": conversations}
            
            with open(self.memory_file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
            self.logger.info(f"Saved {len(conversations)} conversations to memory file")
            
        except Exception as e:
            self.logger.error(f"Error saving conversations to file: {str(e)}")
            raise
    
    def load_conversation_history(self) -> List[Dict]:
        """
        Load conversation history for prompt generation
        
        Returns:
            List of conversations with 'user_prompt' and 'assistant_response' keys
        """
        try:
            # Check file size before loading
            self._check_file_size()
            
            conversations = self._load_conversations_from_file()
            
            if not conversations:
                self.logger.info("No conversation history found")
                return []
            
            # Return conversations in chronological order (oldest first)
            return conversations
            
        except Exception as e:
            self.logger.error(f"Error loading conversation history: {str(e)}")
            return []
    
    def save_conversation_turn(self, user_prompt: str, assistant_response: str):
        """
        Save a new conversation turn and maintain only the last max_conversations
        
        Args:
            user_prompt: User's question/prompt
            assistant_response: Assistant's response
        """
        try:
            # Load existing conversations
            conversations = self._load_conversations_from_file()
            
            # Create new conversation entry
            new_conversation = {
                "timestamp": datetime.utcnow().isoformat(),
                "user_prompt": user_prompt,
                "assistant_response": assistant_response
            }
            
            # Add new conversation
            conversations.append(new_conversation)
            
            # Keep only the last max_conversations
            if len(conversations) > self.max_conversations:
                conversations = conversations[-self.max_conversations:]
                self.logger.info(f"Trimmed conversation history to last {self.max_conversations} conversations")
            
            # Save back to file
            self._save_conversations_to_file(conversations)
            
            self.logger.info(f"Added new conversation turn. Total conversations: {len(conversations)}")
            
        except Exception as e:
            self.logger.error(f"Error saving conversation turn: {str(e)}")
            # Don't raise exception to avoid breaking the main flow
    
    def clear_conversation_history(self):
        """
        Clear all conversation history
        """
        try:
            self._create_empty_conversation_file()
            self.logger.info("Cleared all conversation history")
        except Exception as e:
            self.logger.error(f"Error clearing conversation history: {str(e)}")
    
    def get_conversation_stats(self) -> Dict:
        """
        Get statistics about current conversation memory
        
        Returns:
            Dictionary with memory statistics
        """
        try:
            conversations = self._load_conversations_from_file()
            file_size = 0
            
            if os.path.exists(self.memory_file_path):
                file_size = os.path.getsize(self.memory_file_path)
            
            return {
                "total_conversations": len(conversations),
                "max_conversations": self.max_conversations,
                "file_size_bytes": file_size,
                "file_path": self.memory_file_path,
                "last_conversation_time": conversations[-1]["timestamp"] if conversations else None
            }
            
        except Exception as e:
            self.logger.error(f"Error getting conversation stats: {str(e)}")
            return {"error": str(e)}
    
    def format_history_for_prompt(self) -> List[Dict]:
        """
        Format conversation history for inclusion in chat prompt
        
        Returns:
            List of message dictionaries formatted for chat API
        """
        try:
            conversations = self.load_conversation_history()
            
            if not conversations:
                return []
            
            # Convert conversations to message format
            messages = []
            for conversation in conversations:
                # Add user message
                messages.append({
                    "role": "user",
                    "content": conversation["user_prompt"]
                })
                # Add assistant message
                messages.append({
                    "role": "assistant", 
                    "content": conversation["assistant_response"]
                })
            
            self.logger.info(f"Formatted {len(conversations)} conversations into {len(messages)} messages for prompt")
            return messages
            
        except Exception as e:
            self.logger.error(f"Error formatting history for prompt: {str(e)}")
            return []
